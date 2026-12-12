"""Training and evaluation for the five matched-update StatePlan experiments."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import logging
import math
from pathlib import Path
import random
from statistics import fmean
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from .curriculum import ZPDCurriculumController
from .metrics import (compute_distinct_ngrams, compute_policy_kl_on_probe,
                      compute_unique_trace_ratio, evaluate_model_on_splits, rollout_episodes)
from .model import ModelConfig, RegVMTransformer
from .task import _seed_steps, get_split_bucket, sample_problems

_LOG = logging.getLogger(__name__)
_ARMS = ("seed_only_sft", "unverified_self_train", "uniform_star",
         "rsi_zpd_grpo", "noisy_verifier_rsi")
_LENGTHS = range(1, 7)
_GATED = ("rsi_zpd_grpo", "noisy_verifier_rsi")
Example = tuple[list[int], list[int]]


@dataclass
class ExperimentConfig:
    seed: int = 42
    output_dir: str = "results"
    model_config: ModelConfig = field(default_factory=ModelConfig)
    generations: int = 18
    seed_steps: int = 1400
    grad_steps_per_gen: int = 65
    batch_size: int = 128
    rollout_batch_size: int = 512
    eval_batch_size: int = 512
    problems_per_gen: int = 420
    group_size: int = 8
    extra_steps: int = 2
    seed_lr: float = 1.2e-3
    lr: float = 4.5e-4
    temperature: float = 1.0
    top_p: float = 0.95
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    grpo_weight: float = 0.20
    replay_weight: float = 1.0
    archive_per_rem_cap: int = 6000
    frontier_seed_fraction: float = 0.20
    max_grad_norm: float = 1.0
    ema_decay: float = 0.5
    lp_weight: float = 1.5
    frontier_bonus: float = 0.5
    unlock_threshold: float = 0.55
    floor_weight: float = 0.05
    gate_tolerance: float = 0.015
    gate_max_seed_regression: float = 0.08
    exploration_factor: float = 1.12
    rollback_lr_factor: float = 0.75
    probe_size: int = 32
    log_test_every_gen: bool = True

    def __post_init__(self):
        if min(self.grad_steps_per_gen, self.batch_size, self.rollout_batch_size,
               self.eval_batch_size, self.problems_per_gen,
               self.probe_size, self.archive_per_rem_cap) < 1:
            raise ValueError("batch sizes, generation budget, and buffer sizes must be positive")
        if min(self.generations, self.seed_steps, self.extra_steps) < 0 or self.group_size < 2:
            raise ValueError("expected nonnegative training durations and group_size >= 2")
        if not (0 < self.top_p <= 1 and 0 < self.clip_eps < 1 and
                0 <= self.frontier_seed_fraction <= 1 and 0 < self.rollback_lr_factor <= 1):
            raise ValueError("invalid sampling, clipping, or replay fraction")
        if min(self.temperature, self.lr, self.seed_lr, self.max_grad_norm) <= 0:
            raise ValueError("temperature, learning rates, and gradient limit must be positive")
        if min(self.gate_tolerance, self.kl_beta, self.replay_weight, self.grpo_weight) < 0 or self.exploration_factor < 1:
            raise ValueError("invalid gate, loss weights, or exploration schedule")


def select_device(device_str):
    if device_str == "auto":
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def set_global_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def _seed_examples(datasets, tokenizer):
    examples = []
    for row in datasets["seed_train"]:
        expected = _seed_steps(row["problem"], row["ops"], tokenizer)
        if expected != row["step_examples"]:
            raise ValueError("seed examples do not match the validated train path")
        examples.extend(expected)
    if not examples:
        raise ValueError("seed_train is empty")
    return examples


def _evaluation_set(datasets, name, split, max_length):
    groups = datasets[name]
    if set(groups) != set(range(1, max_length + 1)) or not all(groups.values()):
        raise ValueError(f"{name} requires nonempty lengths 1 through {max_length}")
    for length, problems in groups.items():
        if any(p.distance != length or get_split_bucket(p.s0, p.sg) != split for p in problems):
            raise ValueError(f"unexpected distance or partition in {name}")
    return groups


def _batch(examples, pad_id, device):
    """Lengths define validity, since sampled PAD tokens are real policy actions."""
    width = max(len(p) + len(c) for p, c in examples)
    rows, masks, completions = [], [], []
    for prompt, completion in examples:
        n, k = len(prompt), len(completion)
        padding = width - n - k
        rows.append(prompt + completion + [pad_id] * padding)
        masks.append([True] * (n + k) + [False] * padding)
        completions.append([False] * n + [True] * k + [False] * padding)
    return tuple(torch.tensor(values, device=device) for values in (rows, masks, completions))


def _sft_loss(model, examples, pad_id, device):
    ids, mask, completion = _batch(examples, pad_id, device)
    # Only the prefix preceding each target is needed, including at the context limit.
    logits, _ = model(ids[:, :-1], mask[:, :-1])
    targets = ids[:, 1:].masked_fill(~completion[:, 1:], -100)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def _step(model, optimizer, loss, cfg):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()


def train_seed_model(cfg, tokenizer, datasets, device):
    """Train the common initialization and return its model in evaluation mode."""
    set_global_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    seeds = _seed_examples(datasets, tokenizer)
    model = RegVMTransformer(cfg.model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.seed_lr, weight_decay=0.01)
    for step in range(1, cfg.seed_steps + 1):
        loss = _sft_loss(model, rng.choices(seeds, k=cfg.batch_size), tokenizer.pad_id, device)
        _step(model, optimizer, loss, cfg)
        if step % 50 == 0 or step == cfg.seed_steps:
            _LOG.info("seed=%d SFT step=%d/%d loss=%.5f", cfg.seed, step, cfg.seed_steps, loss.item())
    return model.eval()


@dataclass
class _Rollouts:
    examples: list[Example] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)
    verified_paths: list[list[Example]] = field(default_factory=list)
    solve_rates: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    informative_episodes: int = 0
    mean_entropy: float = 0.0
    temperature: float = 1.0


def _rollout(model, tokenizer, cfg, counts, arm, temperature, rng, generator, device):
    result = _Rollouts(temperature=temperature)
    entropies = []
    gated = arm in _GATED
    score_key = "proxy" if arm == "noisy_verifier_rsi" else "exact"
    for distance, count in counts.items():
        if not count:
            continue
        problems = sample_problems(count, distance, "train", rng)
        repeated = [p for p in problems for _ in range(cfg.group_size)]
        episodes = rollout_episodes(model, tokenizer, repeated, distance + cfg.extra_steps, device,
                                    temperature, cfg.top_p, generator, cfg.rollout_batch_size)
        scores = []
        for ep in episodes:
            result.examples.extend(ep["traj"])
            entropies.append(ep["mean_entropy"])
            result.actions.append(ep["action_seq"])
            if arm != "unverified_self_train":
                score = ep[score_key]
                scores.append(score)
                if score and not gated:
                    result.verified_paths.append(ep["traj"])
        if scores:
            result.solve_rates[distance] = fmean(scores)
        if gated:
            for start in range(0, len(episodes), cfg.group_size):
                group = episodes[start:start + cfg.group_size]
                # Keep only the shortest loop-pruned verified path per problem to avoid detour noise.
                best_path = None
                for ep in group:
                    if ep[score_key]:
                        cand = ep["clean_traj"]
                        if cand and (best_path is None or len(cand) < len(best_path)):
                            best_path = cand
                if best_path is not None:
                    result.verified_paths.append(best_path)
                # Prefer efficient successes using only observed rollout length.
                rewards = [ep[score_key] * (1 + 0.1 / max(1, ep["steps"])) for ep in group]
                mean = fmean(rewards)
                std = math.sqrt(fmean((r - mean) ** 2 for r in rewards))
                for ep, reward in zip(group, rewards):
                    adv = (reward - mean) / std if std > 1e-8 else 0.0
                    result.advantages.extend([adv] * ep["steps"])
                    result.informative_episodes += abs(adv) > 1e-8
    result.mean_entropy = fmean(entropies)
    return result


class _Archive:
    """FIFO eviction within each remaining-distance stratum, keyed by prompt for clean shortest actions."""
    def __init__(self, cap):
        self.cap = cap
        self.buckets = {}

    def add(self, path):
        for t, example in enumerate(path):
            bucket = self.buckets.setdefault(len(path) - t, {})
            prompt, _ = example
            key = tuple(prompt)
            if key in bucket:
                bucket[key] = example
                continue
            if len(bucket) >= self.cap:
                del bucket[next(iter(bucket))]
            bucket[key] = example

    def strata(self):
        # Materialize once per generation for O(1) uniform draws within a stratum.
        return {rem: list(bucket.values()) for rem, bucket in self.buckets.items()}


def _replay_examples(strata, seeds, cfg, rng):
    frontier = [pool for rem, pool in strata.items() if rem >= 3]
    pools = frontier or list(strata.values())
    if not pools:
        return rng.choices(seeds, k=cfg.batch_size)
    seed_count = round(cfg.frontier_seed_fraction * cfg.batch_size)
    if cfg.batch_size == 1:
        seed_count = int(rng.random() < cfg.frontier_seed_fraction)
    weights = [math.sqrt(len(pool)) for pool in pools]
    chosen_pools = rng.choices(pools, weights=weights, k=cfg.batch_size - seed_count)
    return rng.choices(seeds, k=seed_count) + [rng.choice(pool) for pool in chosen_pools]


def _grpo_loss(model, ref, samples, cfg, rng, pad_id, device):
    informative = [i for i, a in enumerate(samples.advantages) if abs(a) > 1e-8]
    if informative:
        n_info = max(1, round(cfg.batch_size * 0.75))
        n_rest = cfg.batch_size - n_info
        indices = rng.choices(informative, k=n_info)
        if n_rest > 0:
            indices += rng.choices(range(len(samples.examples)), k=n_rest)
    else:
        indices = rng.choices(range(len(samples.examples)), k=cfg.batch_size)
    examples = [samples.examples[i] for i in indices]
    adv = torch.tensor([samples.advantages[i] for i in indices], device=device)[:, None]
    ids, mask, completion = _batch(examples, pad_id, device)
    valid = completion[:, 1:]
    with torch.no_grad():
        old_logits, _ = ref(ids[:, :-1], mask[:, :-1])
    logits, _ = model(ids[:, :-1], mask[:, :-1])
    logp = F.log_softmax(logits.float(), -1)
    logq = F.log_softmax(old_logits.float(), -1)

    # Integrate Schulman's k3 over all 17 tokens of the current policy. This
    # keeps the KL anchor independent of temperature and nucleus truncation.
    delta = logp - logq
    # p * (q/p - 1) in a form whose exponential argument is always <= 0.
    correction = torch.where(delta >= 0, logp.exp() * torch.expm1(-delta.clamp_min(0)),
                             -logq.exp() * torch.expm1(delta.clamp_max(0)))
    token_kl = (correction + logp.exp() * delta).sum(-1)

    # Compare policies at the exploration temperature on the rollout nucleus.
    # Freezing that support for this update keeps the likelihood ratio defined.
    old_scaled = old_logits.float() / samples.temperature
    scaled = logits.float() / samples.temperature
    if cfg.top_p < 1:
        probs, order = old_scaled.softmax(-1).sort(descending=True)
        retained = (probs.cumsum(-1) - probs) < cfg.top_p
        support = torch.zeros_like(retained).scatter_(-1, order, retained)
        # Include the observed token even on unused padding/prompt positions
        # or in case of a rounding tie between cached and full-prefix inference.
        support.scatter_(-1, ids[:, 1:, None], True)
        old_scaled = old_scaled.masked_fill(~support, -torch.inf)
        scaled = scaled.masked_fill(~support, -torch.inf)
    targets = ids[:, 1:, None]
    sampled = F.log_softmax(scaled, -1).gather(-1, targets).squeeze(-1)
    old_sampled = F.log_softmax(old_scaled, -1).gather(-1, targets).squeeze(-1)
    log_ratio = (sampled - old_sampled).clamp(-30, 30)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
    surrogate = torch.minimum(ratio * adv, clipped * adv)
    denom = valid.sum()
    policy = -(surrogate * valid).sum() / denom
    k3 = (token_kl * valid).sum().clamp_min(0) / denom
    return policy, k3


def _train_generation(arm_name, model, ref, optimizer, samples, replay, seeds, cfg, rng,
                      pad_id, device):
    pool = seeds
    if arm_name == "unverified_self_train":
        pool = samples.examples
    elif arm_name == "uniform_star":
        pool = replay
    model.train()
    losses, policy_losses, penalties, sft_losses = [], [], [], []
    for _ in range(cfg.grad_steps_per_gen):
        if arm_name in _GATED:
            policy_loss, penalty = _grpo_loss(model, ref, samples, cfg, rng,
                                              pad_id, device)
            examples = _replay_examples(replay, seeds, cfg, rng)
            sft = _sft_loss(model, examples, pad_id, device)
            loss = cfg.grpo_weight * policy_loss + cfg.kl_beta * penalty + cfg.replay_weight * sft
            policy_losses.append(policy_loss.detach())
            penalties.append(penalty.detach())
        else:
            examples = rng.choices(pool, k=cfg.batch_size)
            sft = loss = _sft_loss(model, examples, pad_id, device)
        _step(model, optimizer, loss, cfg)
        losses.append(loss.detach())
        sft_losses.append(sft.detach())
    model.eval()
    return {
        "grad_steps": len(losses), "loss": torch.stack(losses).mean().item(),
        "sft_loss": torch.stack(sft_losses).mean().item(),
        "policy_loss": torch.stack(policy_losses).mean().item() if policy_losses else None,
        "k3": torch.stack(penalties).mean().item() if penalties else None,
    }


def _write_summary(path, summary):
    contents = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    f = NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    tmp = Path(f.name)
    try:
        with f:
            f.write(contents)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_arm(arm_name, cfg, base_state_dict, tokenizer, datasets, device):
    """Run one arm from the common seed checkpoint and log accepted-policy diagnostics."""
    if arm_name not in _ARMS:
        raise ValueError(f"unknown arm {arm_name!r}")
    set_global_seed(cfg.seed)
    train_rng = random.Random(cfg.seed)
    task_rng = random.Random(cfg.seed)
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
    seeds = _seed_examples(datasets, tokenizer)
    val = _evaluation_set(datasets, "val_gate", "val", 6)
    test = _evaluation_set(datasets, "heldout_test", "test", 8)
    probe = _batch(random.Random(cfg.seed).sample(seeds, min(cfg.probe_size, len(seeds))),
                   tokenizer.pad_id, device)
    model = RegVMTransformer(cfg.model_config).to(device)
    model.load_state_dict(base_state_dict)
    model.eval()
    seed_ref = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    gated = arm_name in _GATED
    proxy = arm_name == "noisy_verifier_rsi"
    gate_metric = "macro_proxy_L1_6" if proxy else "macro_exact_L1_6"
    controller = ZPDCurriculumController(_LENGTHS, cfg.ema_decay, cfg.lp_weight,
                                         cfg.frontier_bonus, cfg.unlock_threshold, cfg.floor_weight)
    archive = _Archive(cfg.archive_per_rem_cap)
    fifo = deque(seeds, maxlen=20000) if arm_name == "uniform_star" else None

    def evaluate(groups):
        return evaluate_model_on_splits(model, tokenizer, groups, device, cfg.eval_batch_size,
                                        cfg.extra_steps)

    def _seed_floor_score(eval_dict):
        key = "proxy_correct" if proxy else "exact_correct"
        return fmean(eval_dict["per_length"][l][key] for l in (1, 2))

    accepted_val = evaluate(val)
    initial_val = accepted_val
    initial_seed_floor = _seed_floor_score(initial_val)
    initial_test = evaluate(test)
    accepted_test = initial_test
    temperature, lr = cfg.temperature, cfg.lr
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f"{arm_name}_seed{cfg.seed}"
    accepted_generations = 0
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    with prefix.with_suffix(".jsonl").open("w", encoding="utf-8") as log:
        summary_path.unlink(missing_ok=True)
        for generation in range(1, cfg.generations + 1):
            ref = deepcopy(model).requires_grad_(False).eval()
            previous_optimizer = deepcopy(optimizer.state_dict()) if gated else None
            for group in optimizer.param_groups:
                group["lr"] = lr
            counts, samples = {}, _Rollouts()
            if arm_name != "seed_only_sft":
                if gated:
                    counts = controller.allocate_counts(cfg.problems_per_gen)
                else:
                    quotient, remainder = divmod(cfg.problems_per_gen, len(_LENGTHS))
                    extra = task_rng.sample(list(_LENGTHS), remainder)
                    counts = {l: quotient + int(l in extra) for l in _LENGTHS}
                samples = _rollout(ref, tokenizer, cfg, counts, arm_name, temperature, task_rng, generator, device)
            replay = None
            if gated:
                controller.update(samples.solve_rates)
                for path in samples.verified_paths:
                    archive.add(path)
                replay = archive.strata()
            elif fifo is not None:
                for path in samples.verified_paths:
                    fifo.extend(path)
                replay = list(fifo)
            training = _train_generation(arm_name, model, ref, optimizer, samples, replay,
                                         seeds, cfg, train_rng, tokenizer.pad_id, device)
            candidate_val = evaluate(val)
            probe_kl = compute_policy_kl_on_probe(model, ref, probe, device)
            previous_score = accepted_val[gate_metric]
            no_catastrophic_forget = _seed_floor_score(candidate_val) >= initial_seed_floor - cfg.gate_max_seed_regression
            accepted = not gated or (
                candidate_val[gate_metric] + cfg.gate_tolerance >= previous_score
                and no_catastrophic_forget
            )
            used_temp, used_lr = temperature, lr
            if accepted:
                accepted_val = candidate_val
                accepted_generations += 1
                if gated:
                    temperature = max(cfg.temperature, temperature / cfg.exploration_factor)
                    lr = min(cfg.lr, lr / cfg.rollback_lr_factor)
                if cfg.log_test_every_gen:
                    accepted_test = evaluate(test)
            else:
                model.load_state_dict(ref.state_dict())
                optimizer.load_state_dict(previous_optimizer)
                temperature = min(2 * cfg.temperature, temperature * cfg.exploration_factor)
                lr = max(0.05 * cfg.lr, lr * cfg.rollback_lr_factor)
            seed_probe_kl = compute_policy_kl_on_probe(model, seed_ref, probe, device)
            archive_by_rem = {rem: len(pool) for rem, pool in archive.buckets.items()}

            record = {
                "arm": arm_name, "seed": cfg.seed, "generation": generation,
                **training, "total_grad_steps": generation * training["grad_steps"],
                "learning_rate": used_lr, "next_learning_rate": lr,
                "temperature": used_temp if counts else None,
                "next_temperature": temperature if counts else None, "length_counts": counts,
                "rollouts": len(samples.actions),
                "informative_rollouts": samples.informative_episodes if gated else None,
                "verified": len(samples.verified_paths) if gated or fifo is not None else None,
                "solve_rates": samples.solve_rates,
                "archive_by_rem": archive_by_rem if gated else None,
                "replay_size": len(fifo) if fifo is not None else sum(archive_by_rem.values()),
                "rollout_entropy": samples.mean_entropy if counts else None,
                "rollout_distinct_2gram": compute_distinct_ngrams(samples.actions) if counts else None,
                "rollout_unique_trace_ratio": compute_unique_trace_ratio(samples.actions) if counts else None,
                "curriculum": controller.state_dict() if gated else None,
                "candidate_probe_kl": probe_kl, "seed_probe_kl": seed_probe_kl,
                "gate_metric": gate_metric if gated else None,
                "previous_gate_score": previous_score if gated else None, "accepted": accepted,
                "candidate_val": candidate_val, "accepted_val": accepted_val,
                "accepted_test": accepted_test if cfg.log_test_every_gen else None,
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            _LOG.info("%s seed=%d generation=%d/%d steps=%d loss=%.5f %s=%.4f accepted=%s",
                      arm_name, cfg.seed, generation, cfg.generations, training["grad_steps"], record["loss"],
                      gate_metric, candidate_val[gate_metric], accepted)
    final_test = accepted_test if (cfg.log_test_every_gen and accepted_test is not None) else evaluate(test)
    summary = {"arm": arm_name, "seed": cfg.seed, "config": {**asdict(cfg), "output_dir": str(output_dir)},
               "generations": cfg.generations, "total_grad_steps": cfg.generations * cfg.grad_steps_per_gen,
               "accepted_generations": accepted_generations, "initial_val": initial_val,
               "final_val": accepted_val, "initial_test": initial_test, "heldout_test": final_test}
    _write_summary(summary_path, summary)
    return summary
