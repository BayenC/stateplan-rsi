#!/usr/bin/env python3
"""Plot StatePlan-RSI experiment logs and print a cross-seed results summary."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import re
from statistics import fmean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


FONT_STACK = ["Hiragino Sans GB", "STHeiti", "PingFang SC", "DejaVu Sans"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
ARM_LABELS = {
    "seed_only_sft": ("种子 SFT", "Seed SFT"),
    "unverified_self_train": ("无验证自训", "Unverified"),
    "uniform_star": ("均匀 STaR", "Uniform STaR"),
    "rsi_zpd_grpo": ("精确验证 RSI", "Exact RSI"),
    "noisy_verifier_rsi": ("代理验证 RSI", "Proxy RSI"),
}
ARM_COLORS = dict(zip(ARM_LABELS, ["#565656", COLORS[1], COLORS[2], COLORS[0], COLORS[3]]))
ARM_MARKERS = dict(zip(ARM_LABELS, ["o", "s", "^", "D", "P"]))
RSI = "rsi_zpd_grpo"
PROXY_RSI = "noisy_verifier_rsi"
TEST_MACRO = "macro_exact_L1_6"
OOD = "ood_exact_L7_8"
GROUPS = {
    "seed_exact_L1_2": "种子 Seed\nd=1–2",
    "hard_exact_L3_6": "困难 Hard\nd=3–6",
    OOD: "分布外 OOD\nd=7–8",
}
DPI = 300


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_generations(path, arm, seed):
    """Read complete records, allowing an in-progress run's incomplete last line."""
    records = {}
    with path.open(encoding="utf-8") as log:
        for line_number, line in enumerate(log, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if not line.endswith("\n"):
                    break
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            generation = row["generation"]
            if (row["arm"], row["seed"]) != (arm, seed) or generation < 1 or generation in records:
                raise ValueError(f"{path}:{line_number}: invalid run identity or generation")
            counts = row["length_counts"]
            total = sum(counts.values())
            gated = row["curriculum"] is not None
            archive = row["archive_by_rem"]
            records[generation] = {
                "test": row["accepted_test"],
                "validation": row["accepted_val"],
                "seed_probe_kl": row["seed_probe_kl"],
                "curriculum_proportion": {
                    str(d): counts.get(str(d), 0) / total for d in range(1, 7)
                } if gated and total else None,
                "archive_by_rem": {
                    str(d): archive.get(str(d), 0) for d in range(3, 8)
                } if archive is not None else None,
                "rollback": int(not row["accepted"]) if gated else None,
            }
    return records


def load_results(directory):
    aggregate = read_json(directory / "aggregated_summary.json")
    runs = defaultdict(dict)
    pattern = re.compile(r"(.+)_seed([0-9]+)(?:\.jsonl|_summary\.json)")
    files = defaultdict(dict)
    for path in sorted(directory.iterdir()):
        match = pattern.fullmatch(path.name)
        if match:
            arm, seed = match.groups()
            kind = "log" if path.suffix == ".jsonl" else "summary"
            files[arm, int(seed)][kind] = path

    for (arm, seed), paths in files.items():
        generations = read_generations(paths["log"], arm, seed) if "log" in paths else {}
        initial = {}
        if "summary" in paths:
            summary = read_json(paths["summary"])
            if (summary["arm"], summary["seed"]) != (arm, seed):
                raise ValueError(f"{paths['summary']}: invalid run identity")
            initial = {"test": summary["initial_test"], "validation": summary["initial_val"]}
            final = generations.setdefault(summary["generations"], {})
            # The summary contains the terminal evaluation even when per-gen test logging is off.
            final.update(test=summary["heldout_test"], validation=summary["final_val"])
        if arm in (RSI, PROXY_RSI):
            initial["archive_by_rem"] = dict.fromkeys(map(str, range(3, 8)), 0)
        if generations or initial:
            generations[0] = {**initial, "seed_probe_kl": 0.0}
            runs[arm][seed] = generations

    if not runs:
        raise ValueError(f"No run logs or summaries found in {directory}")
    order = dict.fromkeys([*ARM_LABELS, *aggregate["arms"], *runs])
    return aggregate, {arm: runs[arm] for arm in order if arm in runs}


def stats(values):
    return {"mean": fmean(values), "std": pstdev(values), "n": len(values)}


def summarize(reports):
    """Aggregate each numeric field across seeds that observed it."""
    columns = defaultdict(list)
    for report in reports:
        for key, value in report.items():
            if isinstance(value, dict) or (isinstance(value, (int, float)) and isfinite(value)):
                columns[key].append(value)
    return {
        key: summarize(values) if isinstance(values[0], dict) else stats(values)
        for key, values in columns.items()
    }


def value(report, *keys):
    for key in keys:
        if not isinstance(report, dict):
            return None
        report = report.get(key)
    return report


def aggregate_runs(aggregate, runs):
    baselines = {}
    arms = {}
    for arm, seeds in runs.items():
        by_generation = defaultdict(list)
        for seed, records in sorted(seeds.items()):
            for generation, report in records.items():
                by_generation[generation].append(report)
            initial_test = value(records, 0, "test")
            if initial_test:
                # The runner trains one shared seed checkpoint per seed.
                baselines.setdefault(seed, initial_test)

        by_generation = {
            gen: summarize(reports) for gen, reports in sorted(by_generation.items())
        }
        endpoint = max((gen for gen, row in by_generation.items() if row.get("test")), default=None)
        deltas = defaultdict(list)
        for records in seeds.values():
            for metric in (TEST_MACRO, *GROUPS):
                start = value(records, 0, "test", metric)
                end = value(records, endpoint, "test", metric)
                if start is not None and end is not None:
                    deltas[metric].append(end - start)
        arms[arm] = {
            "seeds": sorted(seeds),
            "endpoint_generation": endpoint,
            "paired_delta": {metric: stats(values) for metric, values in deltas.items()},
            "by_generation": by_generation,
        }

    return {
        "std_definition": "population",
        "experiment": {key: item for key, item in aggregate.items() if key != "arms"},
        "reported_completed_seeds_by_arm": {
            arm: row["seeds"] for arm, row in aggregate["arms"].items()
        },
        "gen0_heldout_baseline": summarize(baselines.values()),
        "arms": arms,
    }


def arm_label(arm):
    return " ".join(ARM_LABELS.get(arm, (arm,)))


def arm_color(arm):
    return ARM_COLORS.get(arm, "#565656")


def font_settings():
    # Select the first installed family in the stack and request its actual
    # weights. Hiragino ships as W3/W6, so 400 and 700 trigger font substitutions.
    by_family = defaultdict(set)
    for font in font_manager.fontManager.ttflist:
        if font.name in FONT_STACK and font.style == "normal":
            by_family[font.name].add(font_manager.weight_dict.get(font.weight, font.weight))
    family = next(name for name in FONT_STACK if by_family[name])
    weights = by_family[family]
    regular = min(weights, key=lambda weight: abs(weight - 400))
    bold = min(weights, key=lambda weight: abs(weight - 700))
    return {
        "font.family": [family],
        "font.weight": regular,
        "axes.titleweight": regular,
        "axes.labelweight": regular,
        "figure.titleweight": bold,
    }


def make_figure(title, panels, height):
    fig, axes = plt.subplots(1, panels, figsize=(6.05 * panels, height), layout="constrained")
    fig.suptitle(title, fontsize=17)
    return fig, axes


def panel(ax, letter, chinese, english, ylabel=None):
    ax.set_title(f"{letter}   {chinese}\n      {english}", loc="left", pad=11)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E6EB", linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)


def no_data(ax):
    ax.text(0.5, 0.5, "暂无记录 / No observations", transform=ax.transAxes,
            ha="center", va="center", color="#56616B")


def generations_axis(ax, records):
    ax.set_xlabel("代数 / Generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.set_xlim(-0.22, max(max(records, default=0) + 0.22, 0.5))


def percent_axis(ax, limits=(-0.03, 1.03)):
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(*limits)


def plot_series(ax, x, summaries, color, *, linestyle="-", marker="o", bounds=None):
    if not any(summaries):
        return
    means = np.array([item["mean"] if item else np.nan for item in summaries])
    stds = np.array([item["std"] if item else np.nan for item in summaries])
    lower, upper = means - stds, means + stds
    if bounds:
        lower, upper = np.clip(lower, *bounds), np.clip(upper, *bounds)
    ax.fill_between(x, lower, upper, color=color, alpha=0.13, linewidth=0)
    ax.plot(x, means, color=color, linestyle=linestyle, marker=marker, markersize=4.5,
            linewidth=1.8, markeredgecolor="white", markeredgewidth=0.45)


def plot_arms(ax, arms, *metric, bounds=None):
    last = max((max(row["by_generation"]) for row in arms.values()), default=0)
    x = range(last + 1)
    observed = False
    for arm, row in arms.items():
        summaries = [value(row["by_generation"], gen, *metric) for gen in x]
        observed |= any(summaries)
        plot_series(ax, x, summaries, arm_color(arm), marker=ARM_MARKERS.get(arm, "o"),
                    bounds=bounds)
    if not observed:
        no_data(ax)
    generations_axis(ax, x)


def arm_legend(fig, arms, *, endpoints=False, bars=False, extra=()):
    handles = []
    for arm, row in arms.items():
        label = arm_label(arm)
        if endpoints:
            label += f" (G{row['endpoint_generation']})"
        handles.append(Line2D([], [], color=arm_color(arm), label=label,
                              linestyle="None" if bars else "-",
                              marker="s" if bars else ARM_MARKERS.get(arm, "o")))
    handles.extend(extra)
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=min(3, len(handles)))


def learning_curves(metrics):
    fig, axes = make_figure("递归自我改进学习曲线 / RSI learning curves", 2, 4.9)
    arms = metrics["arms"]
    for ax, letter, name, translation, field in zip(
        axes, "AB", ("留出测试宏平均", "未见分布外测试"),
        ("Held-out test macro (d=1–6)", "Unseen OOD test (d=7–8)"), (TEST_MACRO, OOD)
    ):
        panel(ax, letter, name, translation, "精确准确率 / Exact accuracy")
        baseline = metrics["gen0_heldout_baseline"].get(field)
        if baseline:
            ax.axhline(baseline["mean"], color="#666E76", linestyle=":", linewidth=1.35)
        plot_arms(ax, arms, "test", field, bounds=(0, 1))
        percent_axis(ax)
    extra = [Patch(facecolor="#666E76", alpha=0.13, label="均值 ± 标准差 / Mean ± SD")]
    if metrics["gen0_heldout_baseline"]:
        extra.append(Line2D([], [], color="#666E76", linestyle=":", label="种子基线 Gen‑0 baseline"))
    arm_legend(fig, arms, extra=extra)
    return fig


def endpoints(arms):
    return {arm: row for arm, row in arms.items() if row["endpoint_generation"] is not None}


def endpoint_test(row):
    return row["by_generation"][row["endpoint_generation"]]["test"]


def grouped_bars(ax, arms, groups, get_stats):
    centers = np.arange(len(groups))
    width = 0.78 / max(1, len(arms))
    for index, (arm, row) in enumerate(arms.items()):
        offset = (index - (len(arms) - 1) / 2) * width
        for center, metric in zip(centers, groups):
            item = get_stats(row, metric)
            if item:
                ax.bar(center + offset, item["mean"], width * 0.9, color=arm_color(arm),
                       yerr=item["std"], capsize=2,
                       error_kw={"elinewidth": 0.8, "ecolor": arm_color(arm)})
                if item["mean"] == item["std"] == 0:
                    ax.hlines(0, center + offset - width * 0.45, center + offset + width * 0.45,
                              color=arm_color(arm), linewidth=1.6, zorder=3)
    ax.set_xticks(centers, groups.values())
    ax.set_xlim(-0.55, len(groups) - 0.45)


def horizon_extrapolation(metrics):
    fig, (distance_ax, delta_ax) = make_figure(
        "规划距离外推 / Horizon extrapolation", 2, 5.0)
    arms = endpoints(metrics["arms"])
    panel(distance_ax, "A", "各距离的留出测试准确率", "Held-out accuracy by distance",
          "精确准确率 / Exact accuracy")
    depths = list(range(1, 9))
    distance_ax.axvspan(6.5, 8.35, color=COLORS[5], alpha=0.16, linewidth=0)
    distance_ax.text(7.4, 0.98, "OOD", transform=distance_ax.get_xaxis_transform(),
                     ha="center", va="top", color="#324554")
    for arm, row in arms.items():
        test = endpoint_test(row)
        observations = [value(test, "per_length", str(d), "exact_correct") for d in depths]
        plot_series(distance_ax, depths, observations, arm_color(arm),
                    marker=ARM_MARKERS.get(arm, "o"), bounds=(0, 1))
    distance_ax.set(xticks=depths, xlim=(0.72, 8.35), xlabel="最短路径距离 / Shortest-path distance")
    percent_axis(distance_ax, (-0.03, 1.12))

    panel(delta_ax, "B", "相对第 0 代的变化", "Paired change from Gen 0",
          "准确率变化 / Change (pp)")
    delta_ax.axhline(0, color="#666E76", linewidth=0.9)
    grouped_bars(delta_ax, arms, GROUPS, lambda row, key: row["paired_delta"].get(key))
    delta_ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:g}")
    if not arms:
        no_data(distance_ax)
    if not any(row["paired_delta"] for row in arms.values()):
        no_data(delta_ax)
    arm_legend(fig, arms, endpoints=True)
    return fig


def model_collapse(metrics):
    fig, axes = make_figure("模型坍塌诊断与策略漂移 / Collapse diagnostics and policy drift", 3, 4.95)
    arms = metrics["arms"]
    panels = [
        ("预测词元熵", "Predictive token entropy", "熵 / Entropy (nats)",
         ("test", "mean_entropy_L1_6"), (0, np.inf)),
        ("动作二元组多样性", "Action distinct-2gram diversity", "不同二元组比例 / Distinct fraction",
         ("test", "distinct_2gram_L1_6"), (0, 1)),
        ("相对种子策略的累积 KL 漂移", "Cumulative seed KL divergence", "KL (nats)",
         ("seed_probe_kl",), (0, np.inf)),
    ]
    for ax, letter, (chinese, english, ylabel, metric, bounds) in zip(axes, "ABC", panels):
        panel(ax, letter, chinese, english, ylabel)
        plot_arms(ax, arms, *metric, bounds=bounds)
        ax.set_ylim(bottom=0)
    ax = axes[1]
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    arm_legend(fig, arms)
    return fig


def goodhart(metrics):
    fig, (proxy_ax, fidelity_ax) = make_figure(
        "代理指标与真实表现 / Goodhart and world-model fidelity", 2, 5.65)
    arms = metrics["arms"]
    compared = {arm: arms[arm] for arm in (RSI, PROXY_RSI) if arm in arms}
    panel(proxy_ax, "A", "奇偶代理与精确准确率", "Parity proxy vs. exact outcomes",
          "测试准确率 / Test accuracy")
    outcomes = [
        ("macro_proxy_L1_6", "--", "奇偶代理 / Parity d=1–6"),
        (TEST_MACRO, "-", "精确 / Exact d=1–6"),
        (OOD, ":", "分布外 / OOD d=7–8"),
    ]
    last = max((max(row["by_generation"]) for row in compared.values()), default=0)
    x = range(last + 1)
    observed = False
    for arm, row in compared.items():
        for metric, style, _ in outcomes:
            summaries = [value(row["by_generation"], gen, "test", metric) for gen in x]
            observed |= any(summaries)
            plot_series(proxy_ax, x, summaries, arm_color(arm), linestyle=style,
                        marker=ARM_MARKERS[arm], bounds=(0, 1))
    if not observed:
        no_data(proxy_ax)
    generations_axis(proxy_ax, x)
    percent_axis(proxy_ax)

    panel(fidelity_ax, "B", "世界模型忠实度（d=1–6）", "World-model fidelity (d=1–6)",
          "测试准确率 / Test accuracy")
    arms = endpoints(arms)
    fidelity = {
        "macro_step_acc_L1_6": "单步准确率\nStep accuracy",
        "macro_trace_exact_L1_6": "整轨迹精确率\nTrace exactness",
    }
    grouped_bars(fidelity_ax, arms, fidelity, lambda row, key: endpoint_test(row).get(key))
    percent_axis(fidelity_ax, (-0.03, 1.12))
    if not arms:
        no_data(fidelity_ax)

    styles = [Line2D([], [], color="#4E5660", linestyle=style, label=label)
              for _, style, label in outcomes]
    colors = [Line2D([], [], color=arm_color(arm), marker=ARM_MARKERS[arm],
                     linestyle="None", label=arm_label(arm)) for arm in compared]
    proxy_ax.legend(handles=[*styles, *colors], loc="upper center",
                    bbox_to_anchor=(0.5, -0.17), ncols=2)
    handles = [Line2D([], [], color=arm_color(arm), marker="s", linestyle="None",
                      label=f"{arm_label(arm)} (G{row['endpoint_generation']})")
               for arm, row in arms.items()]
    if handles:
        fidelity_ax.legend(handles=handles, loc="upper center",
                           bbox_to_anchor=(0.5, -0.17), ncols=2)
    return fig


def curriculum_and_archive(metrics):
    fig, (curriculum_ax, archive_ax) = make_figure(
        "精确验证 RSI 的课程与档案 / Exact RSI curriculum and archive", 2, 5.15)
    records = metrics["arms"].get(RSI, {}).get("by_generation", {})
    panel(curriculum_ax, "A", "最近发展区课程分配", "ZPD curriculum allocation",
          "问题分配比例 / Problem share")
    panel(archive_ax, "B", "前沿验证档案增长", "Frontier verified archive growth",
          "档案例数 / Archived examples")

    x = np.arange(1, max(records, default=0) + 1)
    if any("curriculum_proportion" in row for row in records.values()):
        shares = [[(value(records, int(gen), "curriculum_proportion", str(d), "mean")
                    if "curriculum_proportion" in records.get(int(gen), {}) else np.nan)
                   for gen in x] for d in range(1, 7)]
        # Half-integer edges center every allocation on its generation, including a 1-gen run.
        edges = np.arange(0.5, len(x) + 1, 1)
        stacked = np.vstack([np.zeros(len(x)), np.cumsum(shares, axis=0)])
        for d, (lower, upper, color) in enumerate(zip(stacked, stacked[1:], COLORS), start=1):
            curriculum_ax.stairs(upper, edges, baseline=lower, fill=True, linewidth=0.55,
                                 edgecolor="white", facecolor=color, label=f"d={d}")
        curriculum_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
    else:
        no_data(curriculum_ax)
    generations_axis(curriculum_ax, x)
    if len(x):
        curriculum_ax.set_xlim(0.5, x[-1] + 0.5)
    percent_axis(curriculum_ax, (0, 1))

    x = range(max(records, default=0) + 1)
    if any("archive_by_rem" in row for row in records.values()):
        handles = []
        for d, color, marker in zip(range(3, 8), COLORS, ["o", "s", "^", "D", "P"]):
            observations = [value(records, gen, "archive_by_rem", str(d)) for gen in x]
            plot_series(archive_ax, x, observations, color, marker=marker, bounds=(0, np.inf))
            handles.append(Line2D([], [], color=color, marker=marker, label=f"rem_d={d}"))
        for gen in x:
            rollback = value(records, gen, "rollback")
            if rollback and rollback["mean"] > 0:
                archive_ax.plot(gen, 0.97, marker="v", markersize=5 + 4 * rollback["mean"],
                                color="#414850", transform=archive_ax.get_xaxis_transform())
        handles.append(Line2D([], [], color="#414850", marker="v", linestyle="None",
                              label="回滚 Rollback"))
        archive_ax.legend(handles=handles, loc="upper center",
                          bbox_to_anchor=(0.5, -0.17), ncols=3)
    else:
        no_data(archive_ax)
    generations_axis(archive_ax, x)
    archive_ax.set_ylim(0, max(1, archive_ax.get_ylim()[1] * 1.12))
    archive_ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    return fig


FIGURES = {
    "fig1_rsi_learning_curves.png": learning_curves,
    "fig2_horizon_extrapolation.png": horizon_extrapolation,
    "fig3_model_collapse_and_kl.png": model_collapse,
    "fig4_goodhart_proxy_hacking.png": goodhart,
    "fig5_zpd_curriculum_and_archive.png": curriculum_and_archive,
}


def format_percent(item):
    return f"{item['mean']:.1%} ± {100 * item['std']:.1f} pp" if item else "—"


def print_summary(metrics):
    print("| Arm | Gen | Test seeds | Test d=1–6 | Seed d=1–2 | Hard d=3–6 | OOD d=7–8 | Δ Test |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm, row in metrics["arms"].items():
        endpoint = row["endpoint_generation"]
        test = endpoint_test(row) if endpoint is not None else {}
        n = value(test, TEST_MACRO, "n")
        cells = [arm, str(endpoint) if endpoint is not None else "—", str(n or 0)]
        cells.extend(format_percent(test.get(metric)) for metric in (TEST_MACRO, *GROUPS))
        delta = row["paired_delta"].get(TEST_MACRO)
        cells.append(f"{100 * delta['mean']:+.1f} ± {100 * delta['std']:.1f} pp" if delta else "—")
        print("| " + " | ".join(cells) + " |")
    print("\nLatest evaluated generation per arm. Mean ± population SD. Δ uses seeds paired with Gen 0.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results"),
                        help="input results directory (default: experiments/results)")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"),
                        help="figure and metrics directory (default: figures)")
    args = parser.parse_args(argv)
    try:
        aggregate, runs = load_results(args.results_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    metrics = aggregate_runs(aggregate, runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        **font_settings(),
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "axes.edgecolor": "#A4ADBA",
        "axes.titlecolor": "#202831",
        "text.color": "#202831",
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.10,
    }):
        for filename, draw in FIGURES.items():
            fig = draw(metrics)
            try:
                fig.savefig(args.output_dir / filename, dpi=DPI, facecolor="white")
            finally:
                plt.close(fig)

    (args.output_dir / "metrics_summary.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(metrics)


if __name__ == "__main__":
    main()
