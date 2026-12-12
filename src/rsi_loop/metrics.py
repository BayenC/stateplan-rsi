"""Greedy split evaluation and fixed-trajectory distribution diagnostics."""

from dataclasses import dataclass, field
from statistics import fmean

import torch
from torch.nn import functional as F

from .task import (OPS, get_transition_table, parse_step_tokens, prune_loops,
                   verify_episode_exact, verify_episode_proxy_parity)


def compute_distinct_ngrams(sequences, n=2):
    if n < 1:
        raise ValueError("n must be positive")
    distinct, count = set(), 0
    for seq in sequences:
        for i in range(len(seq) - n + 1):
            distinct.add(tuple(seq[i:i + n]))
            count += 1
    return len(distinct) / count if count else 0.0


def compute_unique_trace_ratio(sequences):
    traces = list(map(tuple, sequences))
    return len(set(traces)) / len(traces) if traces else 0.0


@torch.no_grad()
def compute_policy_kl_on_probe(model, ref_model, probe_batch, device):
    """Exact KL(policy || reference) averaged over completion prediction positions."""
    if isinstance(probe_batch, dict):
        probe_batch = (probe_batch["full_ids"], probe_batch["attention_mask"],
                       probe_batch["completion_mask"])
    ids, mask, completion = (x.to(device) for x in probe_batch)
    logits, _ = model(ids[:, :-1], mask[:, :-1])
    ref_logits, _ = ref_model(ids[:, :-1], mask[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1)
    logq = F.log_softmax(ref_logits.float(), dim=-1)
    kl = (logp.exp() * (logp - logq)).sum(-1)
    valid = mask[:, 1:].bool() & completion[:, 1:].bool()
    return (kl.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)).clamp_min(0).item()


@dataclass
class _Episode:
    states: list[int]
    goal: int
    traj: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    correct_steps: int = 0
    valid: bool = True
    entropy: float = 0.0

    def result(self):
        steps = len(self.traj)
        exact = verify_episode_exact(self.states[-1], self.goal)
        clean = prune_loops(self.states, self.traj)
        faithful = self.valid and self.correct_steps == steps
        return {
            "exact": exact, "proxy": verify_episode_proxy_parity(self.states[-1], self.goal),
            "trace_exact": float(faithful), "step_accuracy": self.correct_steps / max(steps, 1),
            "spurious_correct": float(exact and not faithful), "format_valid": float(self.valid),
            "traj": self.traj, "clean_traj": clean, "mean_entropy": self.entropy / max(steps, 1),
            "steps": steps, "clean_steps": len(clean), "action_seq": self.actions,
        }


@torch.inference_mode()
def rollout_episodes(model, tokenizer, problems, max_steps, device, temperature=0.0,
                     top_p=1.0, generator=None, batch_size=512):
    """Batch active episodes. The next prompt always uses the VM's executed state."""
    if batch_size < 1 or max_steps < 0:
        raise ValueError("expected a positive batch size and nonnegative step limit")
    if next(model.parameters()).device.type != torch.device(device).type:
        raise ValueError("rollout device must match model device")
    table = get_transition_table()
    results = []
    training = model.training
    model.eval()
    try:
        for start in range(0, len(problems), batch_size):
            episodes = [_Episode([p.s0], p.sg) for p in problems[start:start + batch_size]]
            active = [ep for ep in episodes if ep.states[-1] != ep.goal]
            for _ in range(max_steps):
                if not active:
                    break
                prompts = [tokenizer.encode(tokenizer.format_prompt(
                    ep.states[-1], ep.goal)) for ep in active]
                # A complete step is exactly nine tokens, including EOS.
                completions, entropies = model.generate_batch(
                    prompts, 9, tokenizer.eos_id, tokenizer.pad_id, temperature, top_p, generator)
                continuing = []
                for ep, prompt, completion, entropy in zip(
                        active, prompts, completions, entropies, strict=True):
                    op, prediction = parse_step_tokens(tokenizer.decode(completion))
                    current = ep.states[-1]
                    if op is not None:
                        current = table[current][OPS.index(op)]
                        ep.actions.append(op)
                        if current != ep.goal:
                            continuing.append(ep)
                    ep.states.append(current)
                    ep.traj.append((prompt, completion))
                    ep.valid &= prediction is not None
                    ep.correct_steps += prediction == current
                    ep.entropy += entropy
                active = continuing
            results.extend(ep.result() for ep in episodes)
    finally:
        model.train(training)
    return results


def evaluate_model_on_splits(model, tokenizer, dataset_by_dist, device, batch_size=512,
                             extra_steps=2):
    per_length, traces = {}, []
    keys = {"exact_correct": "exact", "proxy_correct": "proxy", "trace_exact_match": "trace_exact",
            "step_accuracy": "step_accuracy", "spurious_correct": "spurious_correct",
            "format_valid": "format_valid", "mean_entropy": "mean_entropy", "mean_steps": "steps"}
    for distance, problems in sorted(dataset_by_dist.items()):
        if not problems:
            continue
        episodes = rollout_episodes(model, tokenizer, problems, distance + extra_steps, device,
                                    batch_size=batch_size)
        stats = {key: fmean(ep[source] for ep in episodes) for key, source in keys.items()}
        actions = [ep["action_seq"] for ep in episodes]
        stats.update(count=len(episodes), distinct_2gram=compute_distinct_ngrams(actions),
                     unique_trace_ratio=compute_unique_trace_ratio(actions))
        per_length[distance] = stats
        if 1 <= distance <= 6:
            traces.extend(actions)

    def macro(key, lower=1, upper=6):
        values = [m[key] for d, m in per_length.items() if lower <= d <= upper]
        return fmean(values) if values else None

    return {"per_length": per_length,
            "macro_exact_L1_6": macro("exact_correct"),
            "hard_exact_L3_6": macro("exact_correct", 3, 6),
            "seed_exact_L1_2": macro("exact_correct", 1, 2),
            "ood_exact_L7_8": macro("exact_correct", 7, 8),
            "macro_proxy_L1_6": macro("proxy_correct"),
            "macro_trace_exact_L1_6": macro("trace_exact_match"),
            "macro_step_acc_L1_6": macro("step_accuracy"),
            "macro_spurious_L1_6": macro("spurious_correct"),
            "mean_entropy_L1_6": macro("mean_entropy"),
            "distinct_2gram_L1_6": compute_distinct_ngrams(traces),
            "unique_trace_ratio_L1_6": compute_unique_trace_ratio(traces),
            "format_valid_L1_6": macro("format_valid"),
            "mean_steps_L1_6": macro("mean_steps")}
