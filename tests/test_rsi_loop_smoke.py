from collections import Counter, deque
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from random import Random

import pytest
import torch

from rsi_loop import (
    ExperimentConfig,
    ModelConfig,
    OPS,
    StatePlanTokenizer,
    apply_op_int,
    build_benchmark_datasets,
    get_transition_table,
    run_arm,
    train_seed_model,
    verify_episode_proxy_parity,
)
from rsi_loop import engine


ARMS = (
    "seed_only_sft", "unverified_self_train", "uniform_star",
    "rsi_zpd_grpo", "noisy_verifier_rsi",
)
GATE_METRICS = {
    "rsi_zpd_grpo": "macro_exact_L1_6",
    "noisy_verifier_rsi": "macro_proxy_L1_6",
}
AGGREGATE_METRICS = {
    "macro_exact_L1_6", "hard_exact_L3_6", "seed_exact_L1_2", "ood_exact_L7_8",
    "macro_proxy_L1_6", "macro_trace_exact_L1_6", "macro_step_acc_L1_6",
    "macro_spurious_L1_6", "mean_entropy_L1_6", "distinct_2gram_L1_6",
    "format_valid_L1_6", "unique_trace_ratio_L1_6", "mean_steps_L1_6",
}


@pytest.fixture(scope="module")
def seed_run(tmp_path_factory):
    cfg = ExperimentConfig(
        seed=42, output_dir=str(tmp_path_factory.mktemp("rsi")), generations=2,
        seed_steps=2, grad_steps_per_gen=2, batch_size=4, rollout_batch_size=12,
        eval_batch_size=12, problems_per_gen=6, group_size=2,
        probe_size=4, archive_per_rem_cap=64,
        model_config=ModelConfig(d_model=24, n_heads=3, n_layers=1, d_ff=32),
    )
    tokenizer = StatePlanTokenizer()
    datasets = build_benchmark_datasets(cfg.seed, seed_d1=4, seed_d2=4,
                                        val_per_dist=2, test_per_dist=2)
    device = torch.device("cpu")
    base = train_seed_model(cfg, tokenizer, datasets, device).state_dict()
    return cfg, base, tokenizer, datasets, device


def read_results(cfg, arm):
    directory = Path(cfg.output_dir)
    prefix = f"{arm}_seed{cfg.seed}"
    rows = [json.loads(line) for line in
            (directory / f"{prefix}.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((directory / f"{prefix}_summary.json").read_text(encoding="utf-8"))
    return rows, summary


def assert_metrics(report, max_length):
    assert AGGREGATE_METRICS <= report.keys()
    assert set(report["per_length"]) == {str(length) for length in range(1, max_length + 1)}
    for key in AGGREGATE_METRICS:
        if key == "ood_exact_L7_8" and max_length == 6:
            assert report[key] is None
        else:
            upper = {"mean_entropy_L1_6": math.log(17) + 1e-6, "mean_steps_L1_6": 8}.get(key, 1)
            assert 0 <= report[key] <= upper, key
    for metrics in report["per_length"].values():
        assert metrics["count"] == 2
        assert metrics["exact_correct"] <= metrics["proxy_correct"]


def test_two_real_generations_match_update_budgets_across_all_arms(seed_run, monkeypatch):
    cfg, base, tokenizer, datasets, device = seed_run
    original_base = {key: value.clone() for key, value in base.items()}
    actual_step = engine._step
    updates = []

    def count_step(model, optimizer, loss, config):
        if not updates:
            for key, value in model.state_dict().items():
                assert torch.equal(value, original_base[key])
        actual_step(model, optimizer, loss, config)
        updates.append(loss.item())

    monkeypatch.setattr(engine, "_step", count_step)
    totals = {}
    initial_reports = []
    for arm in ARMS:
        updates.clear()
        result = run_arm(arm, cfg, base, tokenizer, datasets, device)
        rows, summary = read_results(cfg, arm)
        assert summary == json.loads(json.dumps(result))
        assert summary["arm"] == arm and summary["seed"] == cfg.seed
        assert summary["generations"] == len(rows) == 2
        assert summary["config"]["grad_steps_per_gen"] == cfg.grad_steps_per_gen
        assert summary["accepted_generations"] == sum(row["accepted"] for row in rows)
        assert summary["final_val"] == rows[-1]["accepted_val"]
        assert summary["heldout_test"] == rows[-1]["accepted_test"]
        assert_metrics(summary["initial_val"], 6)
        assert_metrics(summary["initial_test"], 8)
        initial_reports.append((summary["initial_val"], summary["initial_test"]))
        totals[arm] = summary["total_grad_steps"]
        assert totals[arm] == len(updates) == sum(row["grad_steps"] for row in rows)

        for generation, row in enumerate(rows, start=1):
            assert (row["arm"], row["seed"], row["generation"]) == (arm, cfg.seed, generation)
            assert row["grad_steps"] == cfg.grad_steps_per_gen
            assert row["total_grad_steps"] == generation * cfg.grad_steps_per_gen
            assert isinstance(row["accepted"], bool)
            assert_metrics(row["candidate_val"], 6)
            assert_metrics(row["accepted_val"], 6)
            assert_metrics(row["accepted_test"], 8)
            assert math.isfinite(row["loss"])
            for key in ("seed_probe_kl", "candidate_probe_kl", "sft_loss"):
                assert math.isfinite(row[key]) and row[key] >= 0, key

            if arm == "seed_only_sft":
                assert row["rollouts"] == 0 and row["length_counts"] == {}
            else:
                assert sum(row["length_counts"].values()) == cfg.problems_per_gen
                assert row["rollouts"] == cfg.problems_per_gen * cfg.group_size
            archive = row["archive_by_rem"]
            if arm in GATE_METRICS:
                assert row["gate_metric"] == GATE_METRICS[arm]
                assert isinstance(archive, dict)
                assert set(archive) <= set(map(str, range(1, 7 + cfg.extra_steps)))
                assert all(type(count) is int and 1 <= count <= cfg.archive_per_rem_cap
                           for count in archive.values())
                assert row["replay_size"] == sum(archive.values())
                assert math.isfinite(row["policy_loss"]) and math.isfinite(row["k3"])
                assert row["curriculum"]["lengths"] == list(range(1, 7))
            else:
                assert row["accepted"]
                assert row["candidate_val"] == row["accepted_val"]
                assert archive is None
                assert row["policy_loss"] is None and row["k3"] is None
            if arm in ("seed_only_sft", "unverified_self_train"):
                assert row["verified"] is None
            else:
                assert 0 <= row["verified"] <= row["rollouts"]
            if arm == "uniform_star":
                seed_examples = sum(len(row["step_examples"]) for row in datasets["seed_train"])
                assert row["replay_size"] >= seed_examples
            elif arm not in GATE_METRICS:
                assert row["replay_size"] == 0

    assert set(totals.values()) == {4}
    assert all(report == initial_reports[0] for report in initial_reports)
    for key, value in base.items():
        assert torch.equal(value, original_base[key])


def test_replay_prioritizes_frontier_strata_with_seed_rehearsal(seed_run):
    cfg, *_ = seed_run
    cfg = replace(cfg, batch_size=64)
    seed = ([1], [2])
    short = ([1, 4], [2])
    medium = ([1, 7, 4], [2])
    long = ([1, 7, 8, 4], [2])
    rng = Random(2026)
    replay = {1: [short], 3: [medium] * 100, 6: [long]}
    counts = Counter()
    for _ in range(64):
        batch = engine._replay_examples(replay, [seed], cfg, rng)
        assert len(batch) == cfg.batch_size
        assert batch.count(seed) == round(cfg.frontier_seed_fraction * cfg.batch_size)
        counts.update(tuple(prompt) for prompt, _ in batch if prompt != seed[0])
    # sqrt-smoothed stratification gives weight 10 vs 1 (~0.909 vs ~0.091) so tiny buckets aren't overfit
    assert 0.85 < counts[tuple(medium[0])] / counts.total() < 0.96
    assert counts[tuple(long[0])] > 0
    assert set(counts) == {tuple(medium[0]), tuple(long[0])}
    assert engine._replay_examples({1: [short]}, [seed], cfg, rng).count(short) == (
        cfg.batch_size - round(cfg.frontier_seed_fraction * cfg.batch_size)
    )
    assert engine._replay_examples({}, [seed], cfg, rng) == [seed] * cfg.batch_size


def shortest_path(start, goal):
    table = get_transition_table()
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        current, path = queue.popleft()
        if current == goal:
            return path
        for op, following in zip(OPS, table[current], strict=True):
            if following not in seen:
                seen.add(following)
                queue.append((following, (*path, op)))
    raise AssertionError(f"unreachable goal {goal} from {start}")


def assert_bitwise_equal(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_bitwise_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected, strict=True):
            assert_bitwise_equal(value, reference)
    else:
        assert actual == expected


@pytest.mark.parametrize("arm", GATE_METRICS)
def test_gated_arms_preserve_archive_and_restore_weights_and_adam_state(seed_run, tmp_path, monkeypatch, arm):
    cfg, base, tokenizer, datasets, device = seed_run
    cfg = replace(cfg, output_dir=str(tmp_path))
    gate_metric = GATE_METRICS[arm]
    floor_metric = "proxy_correct" if arm == "noisy_verifier_rsi" else "exact_correct"

    def val_report(score, seed_score):
        return {
            "macro_exact_L1_6": 0.0, "macro_proxy_L1_6": 0.0, gate_metric: score,
            "per_length": {length: {floor_metric: seed_score} for length in (1, 2)},
        }

    initial_val = val_report(0.50, 0.60)
    accepted_val = val_report(0.50 - cfg.gate_tolerance / 2, 0.60)
    rejected_val = (val_report(0.45, 0.60) if arm == "rsi_zpd_grpo" else val_report(0.65, 0.45))
    seed_test, accepted_test = {"test_marker": "seed"}, {"test_marker": "accepted"}
    vals, tests = iter((initial_val, accepted_val, rejected_val)), iter((seed_test, accepted_test))
    eval_calls = []

    def controlled_evaluation(model, tokenizer, groups, *args):
        eval_calls.append("val" if groups is datasets["val_gate"] else "test")
        return next(vals) if groups is datasets["val_gate"] else next(tests)

    def controlled_episodes(model, tokenizer, problems, *args):
        episodes = []
        for index, problem in enumerate(problems):
            success = index % cfg.group_size == 0
            actions = shortest_path(problem.s0, problem.sg) if success else (
                ("INC0",) if verify_episode_proxy_parity(problem.s0, problem.sg) else ()
            )
            current = problem.s0
            trajectory = []
            for op in actions:
                prompt = tokenizer.encode(tokenizer.format_prompt(current, problem.sg))
                current = apply_op_int(current, op)
                trajectory.append((prompt, tokenizer.encode(tokenizer.format_step(op, current))))
            if not actions:
                prompt = tokenizer.encode(tokenizer.format_prompt(current, problem.sg))
                trajectory.append((prompt, [tokenizer.eos_id]))
            episodes.append({
                "traj": trajectory, "clean_traj": trajectory if success else [],
                "mean_entropy": 1.0, "action_seq": actions, "steps": len(trajectory),
                "exact": float(current == problem.sg),
                "proxy": verify_episode_proxy_parity(current, problem.sg),
            })
        return episodes

    original_train = engine._train_generation
    generation_ends = []
    archives = []
    archive_type = engine._Archive

    def capture_archive(cap):
        archive = archive_type(cap)
        archives.append(archive)
        return archive

    def track_training(arm_name, model, ref, optimizer, samples, replay, *args):
        if generation_ends:
            _, _, weights, optimizer_state, _ = generation_ends[-1]
            assert_bitwise_equal(model.state_dict(), weights)
            assert_bitwise_equal(optimizer.state_dict(), optimizer_state)
        result = original_train(arm_name, model, ref, optimizer, samples, replay, *args)
        generation_ends.append((model, optimizer, deepcopy(model.state_dict()),
                                deepcopy(optimizer.state_dict()), deepcopy(replay)))
        return result

    monkeypatch.setattr(engine, "evaluate_model_on_splits", controlled_evaluation)
    monkeypatch.setattr(engine, "rollout_episodes", controlled_episodes)
    monkeypatch.setattr(engine, "_Archive", capture_archive)
    monkeypatch.setattr(engine, "_train_generation", track_training)
    run_arm(arm, cfg, base, tokenizer, datasets, device)

    (accepted, rejected), summary = read_results(cfg, arm)
    assert eval_calls == ["val", "test", "val", "test", "val"]
    assert accepted["accepted"] and not rejected["accepted"]
    assert summary["accepted_generations"] == 1
    assert accepted["previous_gate_score"] == 0.50
    assert rejected["previous_gate_score"] == accepted_val[gate_metric]
    assert rejected["candidate_val"] != rejected["accepted_val"] == accepted["accepted_val"] == summary["final_val"]
    assert accepted["accepted_test"] == rejected["accepted_test"] == summary["heldout_test"] == accepted_test
    assert summary["initial_test"] == seed_test
    assert rejected["candidate_probe_kl"] > 0
    assert accepted["seed_probe_kl"] > 0
    assert rejected["seed_probe_kl"] == accepted["seed_probe_kl"]
    assert rejected["next_temperature"] == pytest.approx(cfg.temperature * cfg.exploration_factor)
    assert rejected["next_learning_rate"] == pytest.approx(cfg.lr * cfg.rollback_lr_factor)

    (_, _, accepted_weights, accepted_optimizer, first_replay), (
        model, optimizer, candidate_weights, candidate_optimizer, second_replay,
    ) = generation_ends
    assert any(not torch.equal(accepted_weights[key], value) for key, value in candidate_weights.items())
    assert accepted_optimizer["state"].keys() == candidate_optimizer["state"].keys()
    assert accepted_optimizer["state"]
    for slot, state in accepted_optimizer["state"].items():
        assert state["step"].item() == cfg.grad_steps_per_gen
        assert candidate_optimizer["state"][slot]["step"].item() == 2 * cfg.grad_steps_per_gen
    assert_bitwise_equal(model.state_dict(), accepted_weights)
    assert_bitwise_equal(optimizer.state_dict(), accepted_optimizer)

    for row, replay in ((accepted, first_replay), (rejected, second_replay)):
        assert row["verified"] == cfg.problems_per_gen
        assert row["informative_rollouts"] == row["rollouts"]
        assert row["archive_by_rem"] == {str(rem): len(pool) for rem, pool in replay.items()}
    assert first_replay and rejected["replay_size"] > accepted["replay_size"] > 0
    assert all(example in second_replay[rem] for rem, pool in first_replay.items() for example in pool)
    assert archives[0].strata() == second_replay
