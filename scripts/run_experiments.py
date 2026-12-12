#!/usr/bin/env python3
"""Run matched StatePlan-RSI experiments and aggregate completed runs."""

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
from statistics import fmean, pstdev
import sys
from tempfile import NamedTemporaryFile

import torch

# Support direct execution from a checkout with the dependencies already installed.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsi_loop import (
    ExperimentConfig,
    ModelConfig,
    StatePlanTokenizer,
    build_benchmark_datasets,
    run_arm,
    select_device,
    train_seed_model,
)


ARMS = (
    "seed_only_sft",
    "unverified_self_train",
    "uniform_star",
    "rsi_zpd_grpo",
    "noisy_verifier_rsi",
)
DEFAULT_SEEDS = (42, 123, 2026)
DEFAULT_OUTPUT = Path("experiments/results")
PILOT_SIZES = {"seed_d1": 24, "seed_d2": 24, "val_per_dist": 4, "test_per_dist": 4}
FULL_SIZES = {"seed_d1": 2500, "seed_d2": 4000, "val_per_dist": 100, "test_per_dist": 120}
PILOT_OVERRIDES = {
    "generations": 2,
    "seed_steps": 10,
    "batch_size": 32,
    "rollout_batch_size": 64,
    "eval_batch_size": 64,
    "problems_per_gen": 12,
    "group_size": 2,
    "grad_steps_per_gen": 2,
    "model_config": ModelConfig(d_model=48, n_heads=4, n_layers=2, d_ff=96),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full", "arm"), default="pilot",
                        help="small pilot, architecture defaults, or explicitly selected arms")
    parser.add_argument("--arms", nargs="+", metavar="ARM",
                        help=f"space- or comma-separated arm names ({', '.join(ARMS)})")
    parser.add_argument("--seeds", nargs="+", metavar="SEED",
                        help="space- or comma-separated integers (default: 42, 123, 2026)")
    parser.add_argument("--seed-d1", type=int, help="override the number of distance-1 seed episodes")
    parser.add_argument("--seed-d2", type=int, help="override the number of distance-2 seed episodes")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--generations", type=int)
    parser.add_argument("--seed-steps", type=int)
    parser.add_argument("--problems-per-gen", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--grad-steps-per-gen", type=int)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="directory for logs and summaries (default: experiments/results)")
    parser.add_argument("--save-seed-ckpt", action="store_true",
                        help="save one shared seed-model state dict per seed")
    args = parser.parse_args(argv)

    if args.mode == "arm" and args.arms is None:
        parser.error("--mode arm requires --arms")
    args.arms = (
        tuple(arm.strip() for value in args.arms for arm in value.split(","))
        if args.arms else ARMS
    )
    unknown = set(args.arms) - set(ARMS)
    if unknown:
        parser.error(f"unknown arm names: {', '.join(map(repr, sorted(unknown)))}")
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must contain distinct values")

    try:
        args.seeds = (
            tuple(int(seed) for value in args.seeds for seed in value.split(","))
            if args.seeds else DEFAULT_SEEDS
        )
    except ValueError:
        parser.error("--seeds must contain integers")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**64 for seed in args.seeds):
        parser.error("--seeds must contain distinct integers from 0 through 2**64 - 1")

    args.dataset_sizes = (PILOT_SIZES if args.mode == "pilot" else FULL_SIZES).copy()
    for name in ("seed_d1", "seed_d2"):
        value = getattr(args, name)
        if value is not None:
            if value < 0:
                parser.error(f"--{name.replace('_', '-')} must be nonnegative")
            args.dataset_sizes[name] = value
    if args.dataset_sizes["seed_d1"] + args.dataset_sizes["seed_d2"] == 0:
        parser.error("at least one seed episode is required")

    overrides = PILOT_OVERRIDES.copy() if args.mode == "pilot" else {}
    for name in ("generations", "seed_steps", "problems_per_gen", "group_size", "grad_steps_per_gen"):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value
    try:
        args.config = ExperimentConfig(output_dir=str(args.output_dir), **overrides)
        args.device = select_device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return args


def metric_stats(values):
    """Aggregate across the seeds that report a numeric value."""
    values = [value for value in values if value is not None]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": fmean(values), "std": pstdev(values), "n": len(values)}


def summarize_metrics(reports):
    reports = [report for report in reports if report is not None]
    if not reports:
        return {}
    fields = sorted(set().union(*(report.keys() for report in reports)))
    summary = {
        field: metric_stats(report.get(field) for report in reports)
        for field in fields if field != "per_length"
    }
    if "per_length" in fields:
        groups = [report.get("per_length", {}) for report in reports]
        lengths = sorted(set().union(*groups), key=int)
        summary["per_length"] = {
            length: summarize_metrics([group.get(length) for group in groups])
            for length in lengths
        }
    return summary


def write_aggregate(args, runs):
    arms = {}
    completed_seeds = set()
    for arm in ARMS:
        summaries = runs[arm]
        arm_seeds = [summary["seed"] for summary in summaries]
        completed_seeds.update(arm_seeds)
        arms[arm] = {
            "seeds": arm_seeds,
            "n_seeds": len(summaries),
            "total_grad_steps": metric_stats(summary["total_grad_steps"] for summary in summaries),
            "accepted_generations": metric_stats(summary["accepted_generations"] for summary in summaries),
        }
        for field in ("initial_val", "final_val", "initial_test", "heldout_test"):
            arms[arm][field] = summarize_metrics([summary[field] for summary in summaries])

    path = args.output_dir / "aggregated_summary.json"
    payload = {
        "mode": args.mode,
        "device": args.device.type,
        "seeds": [seed for seed in args.seeds if seed in completed_seeds],
        "requested_seeds": list(args.seeds),
        "dataset_sizes": args.dataset_sizes,
        "generations": args.config.generations,
        "seed_steps": args.config.seed_steps,
        "grad_steps_per_gen": args.config.grad_steps_per_gen,
        "std_definition": "population",
        "arms": arms,
    }
    contents = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(contents)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = StatePlanTokenizer()
    runs = {arm: [] for arm in ARMS}
    path = write_aggregate(args, runs)

    for seed in args.seeds:
        config = replace(args.config, seed=seed)
        datasets = build_benchmark_datasets(seed, **args.dataset_sizes)
        log.info("Training shared seed model %d on %s", seed, args.device)
        seed_model = train_seed_model(config, tokenizer, datasets, args.device)
        base = seed_model.cpu().state_dict()
        if args.save_seed_ckpt:
            torch.save(base, args.output_dir / f"seed{seed}.pt")
        for arm in args.arms:
            runs[arm].append(run_arm(arm, config, base, tokenizer, datasets, args.device))
            write_aggregate(args, runs)

    log.info("Wrote %s", path)
    return path


if __name__ == "__main__":
    main()
