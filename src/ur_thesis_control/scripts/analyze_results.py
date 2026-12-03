#!/usr/bin/env python3
"""Analyze benchmark CSVs and generate thesis-ready comparison plots.

Usage:
    python3 scripts/analyze_results.py
    python3 scripts/analyze_results.py --results-dir ~/thesis_ws/results --out-dir ~/thesis_ws/results/plots
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CONDITIONS = [
    ("nominal", "Nominal"),
    ("noise_1cm", "Noise\n1 cm"),
    ("noise_2cm", "Noise 2 cm\n(1-Sample)"),
    ("iid2cm_filter_only", "Noise 2 cm\n(4-Avg Only)"),
    ("adaptive_noise_2cm", "Noise 2 cm\n(Avg+Retry)"),
    ("noise_3cm", "Noise 3 cm\n(1-Sample)"),
    ("iid3cm_filter_only", "Noise 3 cm\n(4-Avg Only)"),
    ("adaptive_noise_3cm", "Noise 3 cm\n(Avg+Retry)"),
    ("delay_500ms", "Delay\n500 ms"),
    ("noise_2cm_delay_500ms", "2 cm + 500 ms\n(Baseline)"),
    ("adaptive_noise_2cm_delay_500ms", "2 cm + 500 ms\n(Adaptive)"),
]

PALETTE = [
    "#4C72B0", "#55A868",
    "#C44E52", "#E1A948", "#DD8452",
    "#A63A3E", "#D49B35", "#E59866",
    "#8172B3",
    "#937860", "#64B5CD",
]

PAIRED_COMPARISONS = [
    ("noise_2cm", "iid2cm_filter_only", "2 cm i.i.d.: 1-Sample -> 4-Avg"),
    ("iid2cm_filter_only", "adaptive_noise_2cm", "2 cm i.i.d.: 4-Avg -> Avg+Retry"),
    ("noise_2cm", "adaptive_noise_2cm", "2 cm i.i.d.: 1-Sample -> Avg+Retry"),
    ("noise_3cm", "iid3cm_filter_only", "3 cm i.i.d.: 1-Sample -> 4-Avg"),
    ("iid3cm_filter_only", "adaptive_noise_3cm", "3 cm i.i.d.: 4-Avg -> Avg+Retry"),
    ("noise_3cm", "adaptive_noise_3cm", "3 cm i.i.d.: 1-Sample -> Avg+Retry"),
    ("noise_2cm_delay_500ms", "adaptive_noise_2cm_delay_500ms", "2 cm + 500 ms: Base -> Adap"),
]


def wilson_ci(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for proportion k/n, returned as (low, high) in [0, 1]."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_latest_runs(results_dir: str, conditions: list, expected_trials: int = 10, seeds=range(5)):
    """Select the latest complete run per (condition, seed)."""
    cond_names = {c for c, _ in conditions}
    latest = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        name = os.path.basename(path)
        m = re.match(r"^(.+)_seed(\d+)_(\d{8}_\d{6})\.csv$", name)
        if not m:
            continue
        cond, seed, ts = m.group(1), int(m.group(2)), m.group(3)
        if cond not in cond_names or seed not in seeds:
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == expected_trials:
            prev = latest.get((cond, seed))
            if prev is None or ts > prev[0]:
                latest[(cond, seed)] = (ts, path, rows)
    return latest


def mcnemar_exact(b_map: dict, a_map: dict):
    """Exact two-sided McNemar test on paired boolean outcomes."""
    both_pass = sum(1 for k in b_map if b_map[k] and a_map.get(k, False))
    recovered = sum(1 for k in b_map if (not b_map[k]) and a_map.get(k, False))
    regressed = sum(1 for k in b_map if b_map[k] and (not a_map.get(k, False)))
    both_fail = sum(1 for k in b_map if (not b_map[k]) and (not a_map.get(k, False)))
    n_disc = recovered + regressed
    p_val = 1.0
    if n_disc > 0:
        k = min(recovered, regressed)
        p_val = min(1.0, sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc) * 2.0)
    return {
        "both_pass": both_pass,
        "recovered": recovered,
        "regressed": regressed,
        "both_fail": both_fail,
        "p_value": p_val,
    }


def _rate_and_ci(rows):
    n = len(rows)
    k = sum(r["success"] == "True" for r in rows)
    p = 100.0 * k / n if n else 0.0
    lo, hi = wilson_ci(k, n)
    return p, p - lo * 100.0, hi * 100.0 - p, k, n


def _median_iqr(vals):
    """Return 'median [Q1-Q3]' string for a non-empty list of floats."""
    if not vals:
        return "N/A"
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    if n < 4:
        return f"{med:.1f} [{s[0]:.1f}-{s[-1]:.1f}]"
    q = statistics.quantiles(s, n=4)
    return f"{med:.1f} [{q[0]:.1f}-{q[2]:.1f}]"


def _newcombe_rd_ci(k1: int, n1: int, k2: int, n2: int):
    """Risk difference (p2 - p1) in percentage points with 95% Newcombe-Wilson CI."""
    if n1 == 0 or n2 == 0:
        return (0.0, 0.0, 0.0)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    rd = p2 - p1
    lo = rd - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = rd + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return (100.0 * rd, 100.0 * lo, 100.0 * hi)


def holm_bonferroni(p_values: list) -> list:
    """Apply Holm-Bonferroni step-down correction to a list of raw p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_idx] = val
        prev = val
    return adj


def print_summary(conditions, latest, seeds=range(5)):
    by_cond = {}
    print("\n=== Summary Table (95% Wilson CI, Median [IQR], Time Budgets) ===")
    header = (
        f"{'Condition':30s} | {'Success (95% Wilson CI)':26s} | {'<=30s':6s} | {'<=60s':6s} | "
        f"{'Err Succ (mm)':18s} | {'Err Fail (mm)':18s} | {'Dur All (s)':18s} | Failures"
    )
    print(header)
    print("-" * len(header))

    for cond, _ in conditions:
        rows = []
        for s in seeds:
            if (cond, s) in latest:
                rows.extend(latest[(cond, s)][2])
        by_cond[cond] = rows
        n = len(rows)
        if n == 0:
            print(f"{cond:30s} | 0/0                        | N/A    | N/A    | N/A                | N/A                | N/A                | -")
            continue
        succ = [r for r in rows if r["success"] == "True"]
        succ_30 = sum(1 for r in succ if r["duration_s"] != "" and float(r["duration_s"]) <= 30.0)
        succ_60 = sum(1 for r in succ if r["duration_s"] != "" and float(r["duration_s"]) <= 60.0)
        fail = [r for r in rows if r["success"] != "True"]
        errs_succ = [float(r["place_error_m"]) * 1000.0 for r in succ if r["place_error_m"] != ""]
        errs_fail = [float(r["place_error_m"]) * 1000.0 for r in fail if r["place_error_m"] != ""]
        durs = [float(r["duration_s"]) for r in rows if r["duration_s"] != ""]
        fails = Counter(r["failure_stage"] for r in fail)

        lo, hi = wilson_ci(len(succ), n)
        succ_s = f"{len(succ):2d}/{n:<2d} ({100.0 * len(succ) / n:5.1f}% [{100*lo:4.1f},{100*hi:5.1f}])"
        fail_s = ", ".join(f"{k}:{v}" for k, v in fails.items()) if fails else "-"
        print(
            f"{cond:30s} | {succ_s:26s} | {100.0*succ_30/n:5.1f}% | {100.0*succ_60/n:5.1f}% | "
            f"{_median_iqr(errs_succ):18s} | {_median_iqr(errs_fail):18s} | {_median_iqr(durs):18s} | {fail_s}"
        )

    print("\n=== Paired Baseline vs. Adaptive (Holm-corrected McNemar, Risk Diff, Matched Duration) ===")
    raw_pairs = []
    for base_c, adap_c, title in PAIRED_COMPARISONS:
        if not by_cond.get(base_c) or not by_cond.get(adap_c):
            continue
        b_rows = { (int(r["seed"]), int(r["trial"])): r for r in by_cond[base_c] }
        a_rows = { (int(r["seed"]), int(r["trial"])): r for r in by_cond[adap_c] }
        b_map = {k: r["success"] == "True" for k, r in b_rows.items()}
        a_map = {k: r["success"] == "True" for k, r in a_rows.items()}
        mc = mcnemar_exact(b_map, a_map)
        k1 = sum(b_map.values())
        k2 = sum(a_map.get(k, False) for k in b_map)
        rd, rd_lo, rd_hi = _newcombe_rd_ci(k1, len(b_map), k2, len(b_map))

        # Matched-completion duration (only trials where BOTH succeeded)
        matched_diffs = [
            float(a_rows[k]["duration_s"]) - float(b_rows[k]["duration_s"])
            for k in b_map
            if b_map[k] and a_map.get(k, False)
            and b_rows[k]["duration_s"] != "" and a_rows[k]["duration_s"] != ""
        ]
        dur_diff_s = (
            f"{statistics.mean(matched_diffs):+.2f}s (n={len(matched_diffs)})"
            if matched_diffs else "N/A"
        )
        raw_pairs.append((title, mc, rd, rd_lo, rd_hi, dur_diff_s))

    p_holm = holm_bonferroni([p[1]["p_value"] for p in raw_pairs])
    for (title, mc, rd, rd_lo, rd_hi, dur_diff_s), ph in zip(raw_pairs, p_holm):
        print(
            f"  {title:25s} | RD={rd:+5.1f}% [{rd_lo:+5.1f},{rd_hi:+5.1f}] | "
            f"rec={mc['recovered']}, reg={mc['regressed']} | "
            f"p_raw={mc['p_value']:.6f}, p_holm={ph:.6f} | matched_dt={dur_diff_s}"
        )
    return by_cond


def _save_fig(fig, out_dir: str, stem: str, save_pdf: bool):
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if save_pdf:
        fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")


def generate_plots(conditions, latest, by_cond: dict, out_dir: str, seeds=range(5), save_pdf: bool = True):
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    active = [(c, lbl) for c, lbl in conditions if by_cond.get(c)]
    labels = [lbl for _, lbl in active]
    conds = [c for c, _ in active]
    colors = PALETTE[:len(conds)]

    # 1. Success rate bar chart across all conditions
    rates, err_lo, err_hi, counts = [], [], [], []
    for c in conds:
        p, lo, hi, k, n = _rate_and_ci(by_cond[c])
        rates.append(p)
        err_lo.append(lo)
        err_hi.append(hi)
        counts.append((k, n))

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    bars = ax.bar(range(len(conds)), rates, yerr=[err_lo, err_hi], capsize=4,
                  color=colors, edgecolor="#222222", linewidth=0.8, zorder=3)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("xArm 6 Pick-and-Place Success Rate Across All Conditions (N = 50 / condition)")
    for idx, (bar, (k, n), r) in enumerate(zip(bars, counts, rates)):
        ax.text(bar.get_x() + bar.get_width() / 2.0, r + err_hi[idx] + 2.0,
                f"{r:.0f}%\n({k}/{n})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    _save_fig(fig, out_dir, "fig1_success_rate", save_pdf)

    # 2. Placement error (successful trials) boxplot
    err_data = [
        [float(r["place_error_m"]) * 1000.0 for r in by_cond[c]
         if r["success"] == "True" and r["place_error_m"] != ""]
        for c in conds
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    bp = ax.boxplot(err_data, patch_artist=True, widths=0.52, showfliers=True,
                    medianprops={"color": "#111111", "linewidth": 1.6})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(30.0, color="#C44E52", linestyle="--", linewidth=1.2, label="Success threshold (30 mm)")
    ax.set_xticks(range(1, len(conds) + 1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Placement Error (mm)")
    ax.set_title("Placement Error on Successful Trials")
    ax.legend(loc="upper left", frameon=True)
    _save_fig(fig, out_dir, "fig2_place_error_box", save_pdf)

    # 3. Trial duration boxplot
    dur_data = [
        [float(r["duration_s"]) for r in by_cond[c] if r["duration_s"] != ""]
        for c in conds
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    bp = ax.boxplot(dur_data, patch_artist=True, widths=0.52, showfliers=True,
                    medianprops={"color": "#111111", "linewidth": 1.6})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(conds) + 1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Trial Duration (s)")
    ax.set_title("Trial Completion Duration Across Conditions")
    _save_fig(fig, out_dir, "fig3_duration_box", save_pdf)

    # 4. Per-seed paired comparison across all 3 stress pairs
    seed_list = list(seeds)
    pairs = [(b, a, t) for b, a, t in PAIRED_COMPARISONS if by_cond.get(b) and by_cond.get(a)]
    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.2), sharey=True)
        if len(pairs) == 1:
            axes = [axes]
        x = list(range(len(seed_list)))
        w = 0.36
        for ax, (b_c, a_c, title) in zip(axes, pairs):
            base_scores = [sum(r["success"] == "True" for r in latest.get((b_c, s), (None, None, []))[2]) for s in seed_list]
            adap_scores = [sum(r["success"] == "True" for r in latest.get((a_c, s), (None, None, []))[2]) for s in seed_list]
            b1 = ax.bar([i - w / 2 for i in x], base_scores, width=w, color="#C44E52", edgecolor="#222222", label="Baseline")
            b2 = ax.bar([i + w / 2 for i in x], adap_scores, width=w, color="#2E8B57", edgecolor="#222222", label="Adaptive")
            ax.set_xticks(x)
            ax.set_xticklabels([f"S{s}" for s in seed_list])
            ax.set_ylim(0, 11.8)
            ax.set_title(title)
            for bar in list(b1) + list(b2):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.18, f"{int(h)}", ha="center", va="bottom", fontsize=8)
        axes[0].set_ylabel("Successful Trials (out of 10)")
        axes[-1].legend(loc="lower right", frameon=True)
        fig.suptitle("Per-Seed Recovery: Open-Loop Baseline vs. Closed-Loop Adaptive", fontsize=13, y=1.02)
        _save_fig(fig, out_dir, "fig4_seed_comparison", save_pdf)

    # 5. Full Perception-Noise Degradation Curve (0 -> 1 -> 2 -> 3 cm)
    noise_levels = [0.0, 1.0, 2.0, 3.0]
    base_conds = ["nominal", "noise_1cm", "noise_2cm", "noise_3cm"]
    filt_conds = ["nominal", "noise_1cm", "iid2cm_filter_only", "iid3cm_filter_only"]
    adap_conds = ["nominal", "noise_1cm", "adaptive_noise_2cm", "adaptive_noise_3cm"]

    b_rates, b_lo, b_hi = [], [], []
    f_rates, f_lo, f_hi = [], [], []
    a_rates, a_lo, a_hi = [], [], []
    for bc, fc, ac in zip(base_conds, filt_conds, adap_conds):
        bp_r, blo, bhi, _, _ = _rate_and_ci(by_cond.get(bc, []))
        fp_r, flo, fhi, _, _ = _rate_and_ci(by_cond.get(fc, []))
        ap_r, alo, ahi, _, _ = _rate_and_ci(by_cond.get(ac, []))
        b_rates.append(bp_r); b_lo.append(blo); b_hi.append(bhi)
        f_rates.append(fp_r); f_lo.append(flo); f_hi.append(fhi)
        a_rates.append(ap_r); a_lo.append(alo); a_hi.append(ahi)

    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    ax.errorbar(noise_levels, b_rates, yerr=[b_lo, b_hi], fmt="-o", linewidth=2.2, markersize=8,
                capsize=5, color="#C44E52", label="Open-Loop (1 Sample)")
    if by_cond.get("iid2cm_filter_only"):
        ax.errorbar(noise_levels, f_rates, yerr=[f_lo, f_hi], fmt="-^", linewidth=2.2, markersize=8,
                    capsize=5, color="#E1A948", label="Open-Loop + 4-Sample Averaging")
    ax.errorbar(noise_levels, a_rates, yerr=[a_lo, a_hi], fmt="-s", linewidth=2.2, markersize=8,
                capsize=5, color="#2E8B57", label="Adaptive (Averaging + Retries)")
    for x_v, br, fr, ar in zip(noise_levels, b_rates, f_rates, a_rates):
        ax.annotate(f"{br:.0f}%", (x_v, br), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=8.5, fontweight="bold", color="#A63A3E")
        if by_cond.get("iid2cm_filter_only") and abs(fr - br) > 1.0:
            ax.annotate(f"{fr:.0f}%", (x_v, fr), textcoords="offset points", xytext=(0, -15),
                        ha="center", fontsize=8.5, fontweight="bold", color="#B87E14")
        if abs(ar - br) > 1.0:
            ax.annotate(f"{ar:.0f}%", (x_v, ar), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8.5, fontweight="bold", color="#1E6B42")
    ax.set_xticks(noise_levels)
    ax.set_xticklabels(["0 cm\n(Nominal)", "1 cm", "2 cm", "3 cm"])
    ax.set_ylim(0, 114)
    ax.set_xlabel("Perception Noise Std (cm)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Degradation Curve Under Increasing Perception Noise (N = 50 / point)")
    ax.legend(loc="lower left", frameon=True)
    _save_fig(fig, out_dir, "fig5_degradation_curve", save_pdf)

    # 6. Combined-Perturbation Comparison (Noise + Delay interaction)
    combo_items = [
        ("nominal", "Nominal\n(0 cm, 0 ms)", "#4C72B0"),
        ("delay_500ms", "Delay Only\n(0 cm, 500 ms)", "#8172B3"),
        ("noise_2cm", "Noise Only\n(2 cm, 0 ms)\nBaseline", "#C44E52"),
        ("adaptive_noise_2cm", "Noise Only\n(2 cm, 0 ms)\nAdaptive", "#DD8452"),
        ("noise_2cm_delay_500ms", "Combined\n(2 cm + 500 ms)\nBaseline", "#937860"),
        ("adaptive_noise_2cm_delay_500ms", "Combined\n(2 cm + 500 ms)\nAdaptive", "#2E8B57"),
    ]
    combo_active = [(c, lbl, col) for c, lbl, col in combo_items if by_cond.get(c)]
    if combo_active:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
        c_rates, c_lo, c_hi, c_durs, c_durs_sd = [], [], [], [], []
        for c, _, _ in combo_active:
            p, lo, hi, _, _ = _rate_and_ci(by_cond[c])
            c_rates.append(p); c_lo.append(lo); c_hi.append(hi)
            d = [float(r["duration_s"]) for r in by_cond[c] if r["duration_s"] != ""]
            c_durs.append(statistics.mean(d) if d else 0.0)
            c_durs_sd.append(statistics.stdev(d) if len(d) > 1 else 0.0)

        xs = range(len(combo_active))
        c_labels = [lbl for _, lbl, _ in combo_active]
        c_cols = [col for _, _, col in combo_active]

        b_r = ax1.bar(xs, c_rates, yerr=[c_lo, c_hi], capsize=4, color=c_cols, edgecolor="#222222", zorder=3)
        ax1.set_xticks(xs); ax1.set_xticklabels(c_labels, fontsize=8.5)
        ax1.set_ylim(0, 116); ax1.set_ylabel("Success Rate (%)")
        ax1.set_title("Success Rate: Single vs. Combined Perturbations")
        for idx, (bar, r) in enumerate(zip(b_r, c_rates)):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, r + c_hi[idx] + 2.0,
                     f"{r:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

        b_d = ax2.bar(xs, c_durs, yerr=c_durs_sd, capsize=4, color=c_cols, edgecolor="#222222", zorder=3)
        ax2.set_xticks(xs); ax2.set_xticklabels(c_labels, fontsize=8.5)
        ax2.set_ylim(0, max(c_durs) + max(c_durs_sd) + 5.0)
        ax2.set_ylabel("Mean Trial Duration (s)")
        ax2.set_title("Completion Time: Latency & Recovery Overhead")
        for idx, (bar, d, sd) in enumerate(zip(b_d, c_durs, c_durs_sd)):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, d + sd + 0.6,
                     f"{d:.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        _save_fig(fig, out_dir, "fig6_combined_perturbation", save_pdf)


    # 7. Persistent-Bias Strategy Ablation Curve (1 -> 2 -> 3 -> 5 cm)
    bias_levels = [1.0, 2.0, 3.0, 5.0]
    bias_tags = ["1cm", "2cm", "3cm", "5cm"]
    bias_latest = load_latest_runs(
        os.path.dirname(out_dir) if os.path.basename(out_dir) == "plots" else out_dir,
        [(f"bias{b}_{st}", "") for b in bias_tags for st in ("reobserve", "expanding", "contact")],
    )
    if bias_latest:
        strat_specs = [
            ("reobserve", "Re-observe Only", "-o", "#C44E52"),
            ("expanding", "Expanding Ring (2-4-6 cm)", "-^", "#DD8452"),
            ("contact", "Contact-Informed (Ours)", "-s", "#2E8B57"),
        ]
        fig, ax = plt.subplots(figsize=(8.0, 4.7))
        for st, lbl, fmt, col in strat_specs:
            ys, y_lo, y_hi = [], [], []
            for b in bias_tags:
                rows = []
                for s in seeds:
                    if (f"bias{b}_{st}", s) in bias_latest:
                        rows.extend(bias_latest[(f"bias{b}_{st}", s)][2])
                p, lo, hi, _, _ = _rate_and_ci(rows)
                ys.append(p); y_lo.append(lo); y_hi.append(hi)
            ax.errorbar(bias_levels, ys, yerr=[y_lo, y_hi], fmt=fmt, linewidth=2.2,
                        markersize=8, capsize=5, color=col, label=lbl)
            for xv, yv in zip(bias_levels, ys):
                dy = 9 if st == "contact" else (-15 if st == "reobserve" else 4)
                ax.annotate(f"{yv:.0f}%", (xv, yv), textcoords="offset points", xytext=(0, dy),
                            ha="center", fontsize=8.5, fontweight="bold", color=col)
        ax.set_xticks(bias_levels)
        ax.set_xticklabels(["1 cm", "2 cm", "3 cm", "5 cm\n(> cube width)"])
        ax.set_ylim(0, 114)
        ax.set_xlabel("Persistent Trial Bias Std (cm)")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title("Persistent-Bias Ablation: Recovery Strategy Comparison (N = 50 / point)")
        ax.legend(loc="lower left", frameon=True)
        _save_fig(fig, out_dir, "fig7_bias_strategy_curve", save_pdf)

        # 8. Time-Budget Success (<=30s, <=60s, Overall) & Nudge Rate at 2, 3, 5 cm
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
        x = list(range(3))
        w = 0.25
        for idx, (st, lbl, _, col) in enumerate(strat_specs):
            s30_vals, nudge_vals = [], []
            for b in ["2cm", "3cm", "5cm"]:
                rows = []
                for s in seeds:
                    if (f"bias{b}_{st}", s) in bias_latest:
                        rows.extend(bias_latest[(f"bias{b}_{st}", s)][2])
                n = len(rows)
                s30 = sum(1 for r in rows if r["success"] == "True" and float(r["duration_s"]) <= 30.0)
                nud = sum(1 for r in rows if r.get("max_nudge_m") and float(r["max_nudge_m"]) > 0.005)
                s30_vals.append(100.0 * s30 / n if n else 0.0)
                nudge_vals.append(100.0 * nud / n if n else 0.0)
            offs = [xi + (idx - 1) * w for xi in x]
            b_a = ax1.bar(offs, s30_vals, width=w, color=col, edgecolor="#222222", label=lbl, zorder=3)
            b_b = ax2.bar(offs, nudge_vals, width=w, color=col, edgecolor="#222222", label=lbl, zorder=3)
            for bar in b_a:
                ax1.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.5,
                         f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8)
            for bar in b_b:
                ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.5,
                         f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8)
        for ax in (ax1, ax2):
            ax.set_xticks(x)
            ax.set_xticklabels(["2 cm Bias", "3 cm Bias", "5 cm Bias"])
            ax.set_ylim(0, 105)
        ax1.set_ylabel("Success within 30 s (%)")
        ax1.set_title("Time-Budgeted Success (<= 30 s)")
        ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
        ax2.set_ylabel("Trials with Block Nudged > 5 mm (%)")
        ax2.set_title("Unintended Block Displacement During Retries")
        _save_fig(fig, out_dir, "fig8_time_budget_and_nudge", save_pdf)

        # 9. Bias Angle Relative to Gripper Closing Axis (explains 3-5 cm plateau)
        fig, ax = plt.subplots(figsize=(7.6, 4.5))
        bins = [("Along Closing\n(0-30 deg)", 0, 30), ("Diagonal\n(30-60 deg)", 30, 60), ("Across Closing\n(60-90 deg)", 60, 91)]
        x = list(range(len(bins)))
        w = 0.25
        for idx, (b_tag, lbl, col) in enumerate([("2cm", "2 cm Bias", "#55A868"), ("3cm", "3 cm Bias", "#DD8452"), ("5cm", "5 cm Bias", "#C44E52")]):
            rows = [r for s in seeds if (f"bias{b_tag}_contact", s) in bias_latest for r in bias_latest[(f"bias{b_tag}_contact", s)][2]]
            vals = []
            for _, lo_a, hi_a in bins:
                bucket = []
                for r in rows:
                    bx = float(r["perceived_x"]) - float(r["cube_x"])
                    by = float(r["perceived_y"]) - float(r["cube_y"])
                    bmag = math.hypot(bx, by)
                    if bmag < 0.005:
                        continue
                    yaw = math.radians(math.remainder(float(r["cube_yaw_deg"]), 90.0))
                    ang = math.degrees(math.acos(min(1.0, abs((bx * math.sin(yaw) - by * math.cos(yaw)) / bmag))))
                    if lo_a <= ang < hi_a:
                        bucket.append(r["success"] == "True")
                vals.append(100.0 * sum(bucket) / len(bucket) if bucket else 0.0)
            offs = [xi + (idx - 1) * w for xi in x]
            bars = ax.bar(offs, vals, width=w, color=col, edgecolor="#222222", label=lbl, zorder=3)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.5,
                        f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([b[0] for b in bins])
        ax.set_ylim(0, 114)
        ax.set_ylabel("Success Rate (%)")
        ax.set_title("Contact-Informed Success vs. Bias Angle Relative to Closing Axis")
        ax.legend(loc="upper right", frameon=True)
        _save_fig(fig, out_dir, "fig9_bias_angle", save_pdf)


def main():
    parser = argparse.ArgumentParser(description="Analyze benchmark results and generate thesis plots.")
    parser.add_argument("--results-dir", default="~/thesis_ws/results", help="Directory containing benchmark CSV files")
    parser.add_argument("--out-dir", default="", help="Output directory for plots (default: <results-dir>/plots)")
    parser.add_argument("--no-pdf", action="store_true", help="Skip saving PDF copies of figures")
    args = parser.parse_args()

    results_dir = os.path.expanduser(args.results_dir)
    out_dir = os.path.expanduser(args.out_dir) if args.out_dir else os.path.join(results_dir, "plots")

    latest = load_latest_runs(results_dir, DEFAULT_CONDITIONS)
    by_cond = print_summary(DEFAULT_CONDITIONS, latest)
    generate_plots(DEFAULT_CONDITIONS, latest, by_cond, out_dir, save_pdf=not args.no_pdf)

    bias_conditions = [
        (f"bias{b}_{st}", f"Bias {b} ({st})")
        for b in ("1cm", "2cm", "3cm", "5cm")
        for st in ("reobserve", "expanding", "contact")
    ]
    bias_latest = load_latest_runs(results_dir, bias_conditions)
    if bias_latest:
        print("\n=== Persistent-Bias Strategy Ablation (N = 50 / condition) ===")
        bias_by_cond = print_summary(bias_conditions, bias_latest)
        print("\n=== Paired Strategy Comparisons (Holm-corrected McNemar) ===")
        raw = []
        for b in ("2cm", "3cm", "5cm"):
            for base_st, comp_st in (("reobserve", "expanding"), ("reobserve", "contact"), ("expanding", "contact")):
                bc, ac = f"bias{b}_{base_st}", f"bias{b}_{comp_st}"
                b_rows = {(int(r["seed"]), int(r["trial"])): r for r in bias_by_cond.get(bc, [])}
                a_rows = {(int(r["seed"]), int(r["trial"])): r for r in bias_by_cond.get(ac, [])}
                if not b_rows or not a_rows:
                    continue
                b_map = {k: r["success"] == "True" for k, r in b_rows.items()}
                a_map = {k: r["success"] == "True" for k, r in a_rows.items()}
                mc = mcnemar_exact(b_map, a_map)
                rd, rd_lo, rd_hi = _newcombe_rd_ci(sum(b_map.values()), len(b_map), sum(a_map.values()), len(a_map))
                raw.append((f"{b}: {base_st} -> {comp_st}", mc, rd, rd_lo, rd_hi))
        ph = holm_bonferroni([r[1]["p_value"] for r in raw])
        for (lbl, mc, rd, rlo, rhi), p_h in zip(raw, ph):
            print(f"  {lbl:28s} | RD={rd:+5.1f}% [{rlo:+5.1f},{rhi:+5.1f}] | rec={mc['recovered']}, reg={mc['regressed']} | p_raw={mc['p_value']:.6f}, p_holm={p_h:.6f}")


if __name__ == "__main__":
    main()
