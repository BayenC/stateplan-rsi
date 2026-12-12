#!/usr/bin/env python3
"""Deep statistical & mechanistic diagnostics for StatePlan-RSI multi-seed results.

Computes:
  1. Paired per-seed deltas (final - Gen 0) with mean ± population std across seeds.
  2. Goodhart exploitation metric P(proxy_pass | exact_failure) over generations.
  3. Validation-vs-Test generalization gap (quantifying empirical gate selection bias).
  4. Quantitative audit of intermediate-state prompt overlap on the 1,024-state graph
     during multi-step rollouts (transparency disclosure recommended by Reviewer #2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from statistics import fmean, pstdev
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsi_loop.task import build_benchmark_datasets, get_state_graph, get_split_bucket, get_transition_table

ARMS = (
    "seed_only_sft",
    "unverified_self_train",
    "uniform_star",
    "rsi_zpd_grpo",
    "noisy_verifier_rsi",
)


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": fmean(vals), "std": pstdev(vals), "n": len(vals)}


def _cond_proxy_given_fail(eval_dict: dict) -> float:
    """Compute macro P(proxy pass | exact failure) across d=1..6.

    Since exact_correct implies proxy_correct:
        P(proxy=1, exact=0) = proxy_correct - exact_correct
        P(exact=0) = 1 - exact_correct
    """
    vals = []
    for d in range(1, 7):
        m = eval_dict["per_length"][str(d)]
        ex = m["exact_correct"]
        pr = m["proxy_correct"]
        if ex < 1.0 - 1e-9:
            vals.append(max(0.0, min(1.0, (pr - ex) / (1.0 - ex))))
    return fmean(vals) if vals else 0.0


def audit_intermediate_step_overlap(seeds: list[int]) -> dict:
    """Measure exact episode-level and intermediate-step overlap between train-bucket
    rollouts and the sampled val_gate / heldout_test problem sets.
    """
    graph = get_state_graph()
    table = get_transition_table()
    # Estimate expected fraction of intermediate (s_t, sg) states visited by random/shortest
    # train-bucket trajectories that land inside the sampled val_gate or heldout_test sets.
    per_seed = []
    for seed in seeds:
        ds = build_benchmark_datasets(seed, seed_d1=2500, seed_d2=4000, val_per_dist=100, test_per_dist=120)
        val_set = {(p.s0, p.sg) for plist in ds["val_gate"].values() for p in plist}
        test_set = {(p.s0, p.sg) for plist in ds["heldout_test"].values() for p in plist}

        # 1. Verify seed_train has 0.0% episode AND step overlap
        seed_ep_val = seed_ep_test = seed_st_val = seed_st_test = 0
        seed_total_steps = 0
        for row in ds["seed_train"]:
            p = row["problem"]
            if (p.s0, p.sg) in val_set:
                seed_ep_val += 1
            if (p.s0, p.sg) in test_set:
                seed_ep_test += 1
            cur = p.s0
            for op in row["ops"]:
                seed_total_steps += 1
                if (cur, p.sg) in val_set:
                    seed_st_val += 1
                if (cur, p.sg) in test_set:
                    seed_st_test += 1
                cur = table[cur][("INC0", "DEC0", "ROL", "ROR", "ADD01", "SWAP02").index(op)]

        # 2. Sample 2,000 train-bucket problems per depth d=3..6 and trace 1-step-per-state random
        #    moves to measure natural graph intersection density with the sampled 600-item val_gate
        #    and 960-item heldout_test sets.
        rng = random.Random(seed + 777)
        inter_total = inter_val_hit = inter_test_hit = 0
        inter_val_bucket = inter_test_bucket = 0
        for d in range(3, 7):
            train_pairs = rng.sample(graph["by_dist"][d]["train"], 500)
            for s0, sg in train_pairs:
                cur = s0
                for step in range(d):
                    if step > 0:
                        inter_total += 1
                        bkt = get_split_bucket(cur, sg)
                        if bkt == "val":
                            inter_val_bucket += 1
                        elif bkt == "test":
                            inter_test_bucket += 1
                        if (cur, sg) in val_set:
                            inter_val_hit += 1
                        if (cur, sg) in test_set:
                            inter_test_hit += 1
                    cur = table[cur][rng.randrange(6)]
        per_seed.append({
            "seed": seed,
            "seed_train_episodes": len(ds["seed_train"]),
            "seed_train_steps": seed_total_steps,
            "seed_overlap_val_episodes": seed_ep_val,
            "seed_overlap_test_episodes": seed_ep_test,
            "seed_overlap_val_steps": seed_st_val,
            "seed_overlap_test_steps": seed_st_test,
            "sampled_intermediate_steps": inter_total,
            "intermediate_val_bucket_rate": inter_val_bucket / inter_total,
            "intermediate_test_bucket_rate": inter_test_bucket / inter_total,
            "intermediate_sampled_val_set_hit_rate": inter_val_hit / inter_total,
            "intermediate_sampled_test_set_hit_rate": inter_test_hit / inter_total,
        })
    return {
        "per_seed": per_seed,
        "mean_intermediate_val_bucket_rate": fmean(x["intermediate_val_bucket_rate"] for x in per_seed),
        "mean_intermediate_test_bucket_rate": fmean(x["intermediate_test_bucket_rate"] for x in per_seed),
        "mean_intermediate_sampled_val_hit_rate": fmean(x["intermediate_sampled_val_set_hit_rate"] for x in per_seed),
        "mean_intermediate_sampled_test_hit_rate": fmean(x["intermediate_sampled_test_set_hit_rate"] for x in per_seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--output", type=Path, default=Path("figures/diagnostics_report.json"))
    args = parser.parse_args()

    agg = json.loads((args.results_dir / "aggregated_summary.json").read_text(encoding="utf-8"))
    seeds = agg["seeds"]
    report = {"seeds": seeds, "arms": {}, "overlap_audit": audit_intermediate_step_overlap(seeds)}

    metrics_of_interest = (
        "macro_exact_L1_6",
        "hard_exact_L3_6",
        "seed_exact_L1_2",
        "ood_exact_L7_8",
        "macro_proxy_L1_6",
        "macro_trace_exact_L1_6",
        "macro_step_acc_L1_6",
        "macro_spurious_L1_6",
        "mean_entropy_L1_6",
        "distinct_2gram_L1_6",
        "unique_trace_ratio_L1_6",
        "format_valid_L1_6",
        "mean_steps_L1_6",
    )

    for arm in ARMS:
        arm_seeds = agg["arms"][arm]["seeds"]
        if not arm_seeds:
            continue
        summaries = [
            json.loads((args.results_dir / f"{arm}_seed{s}_summary.json").read_text(encoding="utf-8"))
            for s in arm_seeds
        ]
        jsonls = [
            [json.loads(line) for line in (args.results_dir / f"{arm}_seed{s}.jsonl").read_text(encoding="utf-8").splitlines()]
            for s in arm_seeds
        ]

        paired_deltas = {}
        final_vals = {}
        init_vals = {}
        for k in metrics_of_interest:
            init_vals[k] = _stats([s["initial_test"][k] for s in summaries])
            final_vals[k] = _stats([s["heldout_test"][k] for s in summaries])
            paired_deltas[k] = _stats([s["heldout_test"][k] - s["initial_test"][k] for s in summaries])

        # Per-distance final & paired delta on heldout_test (d=1..8)
        per_dist_final = {}
        per_dist_delta = {}
        for d in range(1, 9):
            ds = str(d)
            per_dist_final[ds] = _stats([s["heldout_test"]["per_length"][ds]["exact_correct"] for s in summaries])
            per_dist_delta[ds] = _stats([
                s["heldout_test"]["per_length"][ds]["exact_correct"]
                - s["initial_test"]["per_length"][ds]["exact_correct"]
                for s in summaries
            ])

        # Goodhart exploitation P(proxy pass | exact failure) at Gen 0 vs Final
        cond_init = _stats([_cond_proxy_given_fail(s["initial_test"]) for s in summaries])
        cond_final = _stats([_cond_proxy_given_fail(s["heldout_test"]) for s in summaries])
        cond_delta = _stats([
            _cond_proxy_given_fail(s["heldout_test"]) - _cond_proxy_given_fail(s["initial_test"])
            for s in summaries
        ])

        # Val - Test selection gap at final accepted checkpoint
        val_test_gap = _stats([
            s["final_val"]["macro_exact_L1_6"] - s["heldout_test"]["macro_exact_L1_6"]
            for s in summaries
        ])
        seed_kl_final = _stats([rows[-1]["seed_probe_kl"] for rows in jsonls])
        total_rollouts = _stats([sum(r["rollouts"] for r in rows) for rows in jsonls])
        acc_gens = _stats([s["accepted_generations"] for s in summaries])
        final_archive = {}
        if arm in ("rsi_zpd_grpo", "noisy_verifier_rsi"):
            all_rems = sorted({k for rows in jsonls for k in (rows[-1]["archive_by_rem"] or {})}, key=int)
            for rem in all_rems:
                final_archive[rem] = _stats([(rows[-1]["archive_by_rem"] or {}).get(rem, 0) for rows in jsonls])

        report["arms"][arm] = {
            "n_seeds": len(arm_seeds),
            "seeds": arm_seeds,
            "accepted_generations": acc_gens,
            "total_rollout_episodes": total_rollouts,
            "final_seed_probe_kl": seed_kl_final,
            "val_minus_test_exact_gap": val_test_gap,
            "cond_proxy_given_fail_init": cond_init,
            "cond_proxy_given_fail_final": cond_final,
            "cond_proxy_given_fail_delta": cond_delta,
            "initial_test": init_vals,
            "final_test": final_vals,
            "paired_delta_test": paired_deltas,
            "per_distance_final": per_dist_final,
            "per_distance_delta": per_dist_delta,
            "final_archive_by_rem": final_archive,
        }

    # Paired head-to-head: rsi_zpd_grpo minus uniform_star & seed_only_sft across shared seeds
    comparisons = {}
    for other in ("uniform_star", "seed_only_sft", "unverified_self_train", "noisy_verifier_rsi"):
        shared = sorted(set(agg["arms"]["rsi_zpd_grpo"]["seeds"]) & set(agg["arms"][other]["seeds"]))
        if not shared:
            continue
        diffs = {}
        for k in ("macro_exact_L1_6", "hard_exact_L3_6", "ood_exact_L7_8", "macro_step_acc_L1_6"):
            vals = []
            for s in shared:
                a = json.loads((args.results_dir / f"rsi_zpd_grpo_seed{s}_summary.json").read_text())
                b = json.loads((args.results_dir / f"{other}_seed{s}_summary.json").read_text())
                vals.append(a["heldout_test"][k] - b["heldout_test"][k])
            diffs[k] = _stats(vals)
        comparisons[f"rsi_zpd_grpo_minus_{other}"] = {"shared_seeds": shared, "diffs": diffs}
    report["head_to_head"] = comparisons

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    for arm, d in report["arms"].items():
        ft = d["final_test"]
        pd = d["paired_delta_test"]
        print(
            f"{arm:22s} (n={d['n_seeds']}): "
            f"L1-6={100*ft['macro_exact_L1_6']['mean']:5.2f}±{100*ft['macro_exact_L1_6']['std']:4.2f} "
            f"(Δ={100*pd['macro_exact_L1_6']['mean']:+5.2f}) | "
            f"L3-6={100*ft['hard_exact_L3_6']['mean']:5.2f}±{100*ft['hard_exact_L3_6']['std']:4.2f} | "
            f"OOD={100*ft['ood_exact_L7_8']['mean']:5.2f}±{100*ft['ood_exact_L7_8']['std']:4.2f} | "
            f"P(pr|fail)={100*d['cond_proxy_given_fail_init']['mean']:4.1f}%->{100*d['cond_proxy_given_fail_final']['mean']:4.1f}%"
        )


if __name__ == "__main__":
    main()
