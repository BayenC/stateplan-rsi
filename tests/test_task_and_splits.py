from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from random import Random

import pytest
import torch

from rsi_loop import (
    BASE,
    NREGS,
    NUM_STATES,
    OPS,
    ModelConfig,
    RegVMTokenizer,
    StatePlanProblem,
    StatePlanTokenizer,
    StatePlanTransformer,
    apply_op_int,
    build_benchmark_datasets,
    get_split_bucket,
    get_state_graph,
    get_transition_table,
    int_to_state,
    parse_step_tokens,
    prune_loops,
    rollout_episodes,
    sample_problems,
    state_to_int,
    verify_episode_exact,
    verify_episode_proxy_parity,
)


@pytest.mark.parametrize(
    ("op", "initial", "expected"),
    [
        ("INC0", (3, 2, 1, 0, 2), (0, 2, 1, 0, 2)),
        ("DEC0", (0, 2, 1, 0, 2), (3, 2, 1, 0, 2)),
        ("ROL", (3, 2, 1, 0, 2), (2, 1, 0, 2, 3)),
        ("ROR", (3, 2, 1, 0, 2), (2, 3, 2, 1, 0)),
        ("ADD01", (3, 2, 1, 0, 2), (1, 2, 1, 0, 2)),
        ("SWAP02", (3, 2, 1, 0, 2), (1, 2, 3, 0, 2)),
    ],
)
def test_vm_instruction_semantics(op, initial, expected):
    assert apply_op_int(state_to_int(initial), op) == state_to_int(expected)


def test_state_encoding_is_a_bijection_in_base_four_order():
    assert (BASE, NREGS, NUM_STATES) == (4, 5, 1024)
    for encoded, registers in enumerate(product(range(4), repeat=5)):
        assert int_to_state(encoded) == registers
        assert state_to_int(registers) == encoded
    for invalid in (-1, 1024):
        with pytest.raises(ValueError):
            int_to_state(invalid)
    for invalid in ((0,) * 4, (0, 1, 2, 3, 4), (-1, 0, 0, 0, 0)):
        with pytest.raises(ValueError):
            state_to_int(invalid)


def test_state_graph_covers_all_states_and_buckets_exact_shortest_distances():
    assert OPS == ("INC0", "DEC0", "ROL", "ROR", "ADD01", "SWAP02")
    table = get_transition_table()
    assert len(table) == 1024
    for start, targets in enumerate(table):
        assert targets == tuple(apply_op_int(start, op) for op in OPS)
        assert all(0 <= target < 1024 for target in targets)

    graph = get_state_graph()
    by_dist = graph["by_dist"]
    assert set(by_dist) == set(range(1, 9))
    indexed = {distance: set() for distance in by_dist}
    for distance, buckets in by_dist.items():
        assert set(buckets) == {"train", "val", "test"}
        for split, pairs in buckets.items():
            assert pairs and len(set(pairs)) == len(pairs)
            assert all(get_split_bucket(*pair) == split for pair in pairs)
            indexed[distance].update(pairs)

    for start in range(1024):
        frontier, seen = {start}, {start}
        distance = 0
        while frontier:
            frontier = {target for current in frontier for target in table[current]} - seen
            seen.update(frontier)
            distance += 1
            if distance in indexed:
                for goal in frontier:
                    indexed[distance].remove((start, goal))
        assert len(seen) == 1024
    assert not any(indexed.values())


def assert_partition(pair, split):
    start, goal = pair
    bucket = int(sha256(f"{start}:{goal}".encode()).hexdigest()[:8], 16) % 100
    assert ("train" if bucket < 70 else "val" if bucket < 85 else "test") == split
    assert get_split_bucket(start, goal) == split


def test_benchmark_episodes_and_supervised_steps_do_not_leak():
    datasets = build_benchmark_datasets(42)
    assert datasets == build_benchmark_datasets(42)
    seeds = datasets["seed_train"]
    val, heldout = datasets["val_gate"], datasets["heldout_test"]
    assert Counter(row["problem"].distance for row in seeds) == {1: 2500, 2: 4000}
    assert {distance: len(rows) for distance, rows in val.items()} == dict.fromkeys(range(1, 7), 80)
    assert {distance: len(rows) for distance, rows in heldout.items()} == dict.fromkeys(range(1, 9), 120)
    for groups in (val, heldout):
        assert all(problem.distance == distance for distance, rows in groups.items() for problem in rows)

    partitions = {
        "train": [row["problem"] for row in seeds],
        "val": [problem for rows in val.values() for problem in rows],
        "test": [problem for distance in range(1, 7) for problem in heldout[distance]],
        "ood": heldout[7] + heldout[8],
    }
    pairs_by_partition = {}
    for name, problems in partitions.items():
        pairs = {(problem.s0, problem.sg) for problem in problems}
        assert len(pairs) == len(problems)
        pairs_by_partition[name] = pairs
        for problem in problems:
            assert problem.canonical_key == f"{problem.s0}:{problem.sg}"
            assert_partition((problem.s0, problem.sg), "test" if name == "ood" else name)
    for first, second in combinations(pairs_by_partition.values(), 2):
        assert first.isdisjoint(second)

    tokenizer = StatePlanTokenizer()
    graph = get_state_graph()
    short_train_pairs = {distance: set(graph["by_dist"][distance]["train"]) for distance in (1, 2)}
    step_pairs = set()
    for row in seeds:
        problem = row["problem"]
        assert (problem.s0, problem.sg) in short_train_pairs[problem.distance]
        assert len(row["ops"]) == len(row["step_examples"]) == problem.distance
        current, goal = problem.s0, problem.sg
        for op, (prompt, completion) in zip(row["ops"], row["step_examples"], strict=True):
            assert tokenizer.decode(prompt) == tokenizer.format_prompt(current, goal)
            assert_partition((current, goal), "train")
            step_pairs.add((current, goal))
            current = apply_op_int(current, op)
            assert parse_step_tokens(tokenizer.decode(completion)) == (op, current)
        assert current == goal

    rng = Random(2026)
    for distance in range(1, 7):
        rollouts = sample_problems(60, distance, "train", rng)
        assert len({problem.canonical_key for problem in rollouts}) == 60
        for problem in rollouts:
            assert problem.distance == distance
            assert_partition((problem.s0, problem.sg), "train")
    for split in ("val", "test", "ood"):
        assert step_pairs.isdisjoint(pairs_by_partition[split])


def test_tokenizer_wire_format_and_vocab():
    tokenizer = StatePlanTokenizer()
    assert RegVMTokenizer is StatePlanTokenizer
    assert tokenizer.vocab_size == 17
    assert tokenizer.decode(range(17)) == [
        "<PAD>", "<BOS>", "<EOS>", "->", "=", ">", ":", "0", "1", "2", "3", *OPS,
    ]
    assert tokenizer.encode(tokenizer.decode(range(17))) == list(range(17))
    assert tokenizer.format_prompt(0, (3, 2, 1, 0, 3)) == [
        "<BOS>", "0", "0", "0", "0", "0", "->", "3", "2", "1", "0", "3", "=",
    ]
    assert tokenizer.format_step("INC0", 256) == [">", "INC0", ":", "1", "0", "0", "0", "0", "<EOS>"]


@pytest.mark.parametrize("op", OPS)
def test_parse_complete_step(op):
    assert parse_step_tokens([">", op, ":", "3", "0", "2", "1", "0", "<EOS>"]) == (op, 804)


@pytest.mark.parametrize(
    ("tokens", "expected_op"),
    [
        ([], None),
        ([">", "ADD"], None),
        (["=", "ROL"], None),
        ([">", "ROL"], "ROL"),
        ([">", "ROL", "=", "0", "0", "0", "0", "0", "<EOS>"], "ROL"),
        ([">", "ROL", ":", "0", "0", "0", "0", "4", "<EOS>"], "ROL"),
        ([">", "ROL", ":", "0", "0", "0", "0", "0", "<PAD>"], "ROL"),
        ([">", "ROL", ":", "0", "0", "0", "0", "0", "<EOS>", "0"], "ROL"),
    ],
)
def test_parse_step_recovers_only_valid_actions_from_malformed_outputs(tokens, expected_op):
    assert parse_step_tokens(tokens) == (expected_op, None)


def test_loop_pruning_preserves_surviving_generated_steps():
    steps = [object() for _ in range(8)]
    assert prune_loops([0, 1, 2, 1, 3, 0, 4, 4, 5], steps) == [steps[5], steps[7]]
    assert prune_loops([0, 1, 2], steps[:2]) == steps[:2]
    assert prune_loops([0, 1, 0], steps[:2]) == []
    assert prune_loops([0], []) == []
    with pytest.raises(ValueError):
        prune_loops([0, 1], [])


@pytest.mark.parametrize("goal_registers", [(0, 1, 2, 3, 0), (0, 1, 2, 3, 1)])
def test_exact_and_one_bit_parity_over_all_terminal_states(goal_registers):
    goal = state_to_int(goal_registers)
    rewards = Counter()
    for candidate, registers in enumerate(product(range(4), repeat=5)):
        exact = verify_episode_exact(candidate, goal)
        proxy = verify_episode_proxy_parity(candidate, goal)
        assert exact == float(registers == goal_registers)
        assert proxy == float(sum(registers) % 2 == sum(goal_registers) % 2)
        rewards[exact, proxy] += 1
    assert rewards == {(1.0, 1.0): 1, (0.0, 1.0): 511, (0.0, 0.0): 512}


@pytest.mark.parametrize("first_prediction", [256, 512, None])
def test_rollout_uses_executed_state_and_scores_trace_faithfulness(first_prediction, monkeypatch):
    tokenizer = StatePlanTokenizer()
    with torch.random.fork_rng(devices=[]):
        model = StatePlanTransformer(ModelConfig(d_model=16, n_heads=2, n_layers=1, d_ff=24))
    problem = StatePlanProblem(0, 512, 2, "0:512")
    first_step = ([">", "INC0", "<EOS>"] if first_prediction is None
                  else tokenizer.format_step("INC0", first_prediction))
    replies = iter(((0, first_step), (256, tokenizer.format_step("INC0", 512))))

    def generate(prompt_ids, max_new_tokens, *args):
        current, reply = next(replies)
        assert max_new_tokens == 9
        assert prompt_ids == [tokenizer.encode(tokenizer.format_prompt(current, problem.sg))]
        return [tokenizer.encode(reply)], [0.0]

    monkeypatch.setattr(model, "generate_batch", generate)
    episode, = rollout_episodes(model, tokenizer, [problem], 3, torch.device("cpu"))
    faithful = first_prediction == 256
    assert episode["steps"] == episode["clean_steps"] == 2
    assert episode["exact"] == episode["proxy"] == 1.0
    assert episode["format_valid"] == float(first_prediction is not None)
    assert episode["trace_exact"] == float(faithful)
    assert episode["step_accuracy"] == (1.0 if faithful else 0.5)
    assert episode["spurious_correct"] == float(not faithful)
