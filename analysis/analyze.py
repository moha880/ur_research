#!/usr/bin/env python3
"""Select the result files to use, tidy results/, and regenerate figures and tables.

Usage (from the repository root):
    python3 analysis/analyze.py select              # show which runs are used and why the rest are not
    python3 analysis/analyze.py select --move       # move unused runs into results/excluded/<reason>/
    python3 analysis/analyze.py figures             # write results/figures/*.png|pdf and results/tables/*.csv
    python3 analysis/analyze.py figures --since 2026-12-10   # only runs started on or after a date
    python3 analysis/analyze.py figures --since all          # every run, including ones from older code

By default only runs started after the frozen-code tag (bench-v1) are used, so results from
older controller versions are never mixed with the final ones.

Rules:
  * One run per (condition, seed): the latest complete 10-trial run, or else the latest partial run.
  * A run is excluded if it is empty, if every trial failed while resetting the simulator
    (failure_stage reset_*), if it belongs to the teleop/copilot study, or if a later run replaced it.
  * Condition names are parsed, so new runs named like bias4cm_contact or iid3cm_adaptive
    appear in the figures without code changes. A suffix after "__" marks a robustness variant
    (for example bias3cm_contact__grip_soft); variants appear only in fig9 and the tables.

Needs: python3 with pandas, numpy and matplotlib (sudo apt install python3-pandas python3-matplotlib).
"""
import argparse
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TRIALS_PER_RUN = 10
SIDE_PREFIXES = ("teleop", "copilot")          # human-in-the-loop study, not part of this paper
CLOSING_AXIS_OFFSET_DEG = 90                    # gripper closes along the cube's local y-axis (matches fig. 9)
TIME_BUDGET_S = 30
FREEZE_TAG = "bench-v1"                         # runs before this tag's commit used older controller code
FILE_RE = re.compile(r"^(?P<cond>.+)_seed(?P<seed>\d+)_(?P<date>\d{8})_(?P<time>\d{6})\.csv$")

# ---------------------------------------------------------------- conditions

STRATEGY_NAMES = {
    "openloop": "No retry", "reobserve": "Re-observe", "expanding": "Expanding ring",
    "contact": "Contact-informed", "contact_rotate": "Contact + rotate", "filter_only": "Averaging only",
    "retries_only": "Retries only", "adaptive": "Averaging + retries",
}
# Under bias these three are the ablation (fig. 4), not search strategies, so they stay out of the
# strategy comparison (figs. 2, 5, 8 and the bias paired tests).
EARLIER_BIAS_METHODS = {"Averaging only", "Retries only", "Averaging + retries"}
STRATEGY_ORDER = ["No retry", "Single look", "Averaging only", "Re-observe", "Retries only",
                  "Expanding ring", "Contact-informed", "Contact + rotate", "Averaging + retries"]


def parse_condition(cond):
    """Return (noise_type, sigma_cm, delay_ms, method, variant) for a condition name."""
    cond, _, variant = cond.partition("__")
    delay = 500 if "delay_500ms" in cond else 0
    if cond in ("nominal", "delay_500ms"):
        return "none", 0.0, delay, "Single look", variant
    m = re.match(r"^noise_(\d+(?:\.\d+)?)cm", cond)
    if m:
        return "iid", float(m.group(1)), delay, "Single look", variant
    m = re.match(r"^adaptive_noise_(\d+(?:\.\d+)?)cm", cond)
    if m:
        return "iid", float(m.group(1)), delay, "Averaging + retries", variant
    m = re.match(r"^(iid|bias)(\d+(?:\.\d+)?)cm_(.+)$", cond)
    if m:
        method = STRATEGY_NAMES.get(m.group(3), m.group(3))
        if m.group(1) == "iid" and method == "No retry":
            method = "Single look"   # one look, no retry: the same controller as noise_<N>cm
        return m.group(1), float(m.group(2)), delay, method, variant
    return "other", float("nan"), delay, cond, variant


# ---------------------------------------------------------------- loading and selection

def read_csv(path):
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def inventory(since=None):
    """Every CSV directly in results/, with the reason it is used or not."""
    rows = []
    for p in sorted(RESULTS.glob("*.csv")):
        m = FILE_RE.match(p.name)
        if not m:
            continue
        df = read_csv(p)
        started = pd.Timestamp(f"{m['date']} {m['time']}")
        rows.append(dict(file=p.name, condition=m["cond"], seed=int(m["seed"]), started=started,
                         trials=len(df), df=df))
    inv = pd.DataFrame(rows)
    if inv.empty:
        sys.exit(f"No result files found in {RESULTS}")
    inv["status"] = ""
    for i, r in inv.iterrows():
        df = r.df
        if r.trials == 0:
            inv.at[i, "status"] = "empty"
        elif "failure_stage" in df and df["failure_stage"].astype(str).str.startswith("reset").all():
            inv.at[i, "status"] = "infrastructure_failure"
        elif r.condition.startswith(SIDE_PREFIXES):
            inv.at[i, "status"] = "side_experiments"
        elif since is not None and r.started < since:
            inv.at[i, "status"] = "before_cutoff"
    for _, g in inv[inv.status == ""].groupby(["condition", "seed"]):
        full = g[g.trials >= TRIALS_PER_RUN]
        pick = (full if len(full) else g).sort_values("started").index[-1]
        inv.loc[pick, "status"] = "used" if inv.loc[pick, "trials"] >= TRIALS_PER_RUN else "used_incomplete"
    rest = inv.status == ""
    inv.loc[rest & (inv.trials >= TRIALS_PER_RUN), "status"] = "superseded"
    inv.loc[rest & (inv.trials < TRIALS_PER_RUN), "status"] = "pilot"
    return inv


def trials_table(inv):
    """All trials from the runs in use, with parsed condition columns and derived quantities."""
    used = inv[inv.status.isin(["used", "used_incomplete"])]
    frames = []
    for _, r in used.iterrows():
        df = r.df.copy()
        df["file"] = r.file
        df["condition"] = r.condition          # trust the file name; some files log a different label
        df["run_started"] = r.started
        frames.append(df)
    t = pd.concat(frames, ignore_index=True)
    parsed = t["condition"].map(parse_condition)
    t["noise_type"] = parsed.map(lambda x: x[0])
    t["sigma_cm"] = parsed.map(lambda x: x[1])
    t["delay_ms"] = parsed.map(lambda x: x[2])
    t["method"] = parsed.map(lambda x: x[3])
    t["variant"] = parsed.map(lambda x: x[4])
    t["success"] = t["success"].astype(str).str.lower().eq("true")
    t["perception_error_mm"] = t["perception_error_m"] * 1000
    t["place_error_mm"] = t["place_error_m"] * 1000
    ex, ey = t["perceived_x"] - t["cube_x"], t["perceived_y"] - t["cube_y"]
    ang = np.degrees(np.arctan2(ey, ex)) - t["cube_yaw_deg"] - CLOSING_AXIS_OFFSET_DEG
    ang = np.abs((ang + 180) % 180)
    t["bias_angle_deg"] = np.where(ang > 90, 180 - ang, ang)
    t.loc[t["sigma_cm"].fillna(0) == 0, "bias_angle_deg"] = np.nan
    if "grasp_attempts" not in t:
        t["grasp_attempts"] = np.nan
    return t


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test: binomial test on the b + c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def newest_per_setting(t):
    """Where two condition names mean the same setting (noise_3cm and iid3cm_openloop, say),
    keep only the one whose runs are newest, so figures and paired tests never mix the two."""
    key = ["noise_type", "sigma_cm", "delay_ms", "method", "variant"]
    newest = t.groupby(key + ["condition"], dropna=False).run_started.max().reset_index()
    keep = newest.sort_values("run_started").groupby(key, dropna=False).tail(1).condition
    dropped = sorted(set(t.condition) - set(keep))
    if dropped and not getattr(newest_per_setting, "reported", False):
        print("Older duplicates left out of figures and paired tests: " + ", ".join(dropped))
        newest_per_setting.reported = True
    return t[t.condition.isin(keep)]


def success_table(t):
    rows = []
    for cond, g in t.groupby("condition"):
        ok = g[g.success]
        lo, hi = wilson(ok.shape[0], len(g))
        att = g["grasp_attempts"].dropna()
        rows.append(dict(
            condition=cond, noise_type=g.noise_type.iat[0], sigma_cm=g.sigma_cm.iat[0], delay_ms=g.delay_ms.iat[0],
            method=g.method.iat[0], variant=g.variant.iat[0], seeds=g.seed.nunique(), trials=len(g), successes=len(ok),
            success_rate=len(ok) / len(g), ci95_low=lo, ci95_high=hi,
            median_place_error_mm=ok.place_error_mm.median(),
            mean_duration_success_s=ok.duration_s.mean(), mean_duration_failure_s=g[~g.success].duration_s.mean(),
            success_within_budget=(ok.duration_s <= TIME_BUDGET_S).sum() / len(g),
            mean_grasp_attempts=att.mean() if len(att) else np.nan,
            fail_grasp=(g.failure_stage == "grasp").sum(), fail_off_target=(g.failure_stage == "off_target").sum(),
            fail_other=(~g.success & ~g.failure_stage.isin(["grasp", "off_target"])).sum()))
    return pd.DataFrame(rows).sort_values(["variant", "noise_type", "sigma_cm", "method"])


def paired_tests(t):
    """All pairs of methods at each (noise type, sigma), paired on (seed, trial). Holm within each noise type."""
    rows = []
    base = newest_per_setting(t)
    base = base[(base.delay_ms == 0) & base.noise_type.isin(["iid", "bias"]) & (base.variant == "")]
    base = base[~((base.noise_type == "bias") & base.method.isin(EARLIER_BIAS_METHODS))]
    for (nt, sig), g in base.groupby(["noise_type", "sigma_cm"]):
        by = {m: s.set_index(["seed", "trial"]).success for m, s in g.groupby("method")}
        methods = [m for m in STRATEGY_ORDER if m in by] + sorted(set(by) - set(STRATEGY_ORDER))
        for i, a in enumerate(methods):
            for b in methods[i + 1:]:
                idx = by[a].index.intersection(by[b].index)
                if len(idx) == 0:
                    continue
                xa, xb = by[a][idx], by[b][idx]
                only_a, only_b = int((xa & ~xb).sum()), int((xb & ~xa).sum())
                rows.append(dict(noise_type=nt, sigma_cm=sig, method_a=a, method_b=b, paired_trials=len(idx),
                                 success_a=xa.mean(), success_b=xb.mean(), only_a=only_a, only_b=only_b,
                                 p=mcnemar_exact(only_a, only_b)))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Pairs where both methods succeed or fail together on every trial carry no information
    # (p = 1); they are reported but left out of the Holm family.
    df["p_holm"] = 1.0
    informative = (df.only_a + df.only_b) > 0
    for nt, g in df[informative].groupby("noise_type"):
        df.loc[g.index, "p_holm"] = holm(g.p.values)
    df["significant_after_holm"] = df.p_holm < 0.05
    return df


def attempt_budget(t):
    """Success if the robot had been allowed at most k grasp attempts (from the logged attempt count)."""
    g0 = t[t.grasp_attempts.notna()]
    rows = []
    for (cond, method, nt, sig, var), g in g0.groupby(["condition", "method", "noise_type", "sigma_cm", "variant"]):
        kmax = int(g.grasp_attempts.max())
        for k in range(1, max(kmax, 1) + 1):
            rows.append(dict(condition=cond, method=method, noise_type=nt, sigma_cm=sig, variant=var, max_attempts=k,
                             success_rate=(g.success & (g.grasp_attempts <= k)).mean(), trials=len(g)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def figures(t, outdir):
    import traceback

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
    colors = {"No retry": "#4c72b0", "Single look": "#4c72b0", "Averaging only": "#dd8452", "Re-observe": "#c44e52",
              "Retries only": "#8172b3", "Expanding ring": "#ccb974", "Contact-informed": "#55a868",
              "Contact + rotate": "#2f6b3a", "Averaging + retries": "#64b5cd"}
    t = newest_per_setting(t)
    st_all = success_table(t).set_index("condition")
    st = st_all[st_all.variant == ""]        # main runs; robustness variants only go to fig9
    tm = t[t.variant == ""]
    made, failed = [], []

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        made.append(name)

    def ordered(methods):
        return [m for m in STRATEGY_ORDER if m in set(methods)] + sorted(set(methods) - set(STRATEGY_ORDER))

    def curve(ax, rows, label, color, offset=0.0):
        rows = rows.sort_values("sigma_cm")
        x = rows.sigma_cm + offset
        y = rows.success_rate * 100
        err = [(y - rows.ci95_low * 100).clip(lower=0), (rows.ci95_high * 100 - y).clip(lower=0)]
        ax.errorbar(x, y, yerr=err, marker="o", capsize=3, lw=2, ms=5, color=color, label=label)

    def finish_curve(ax, xlabel):
        ax.set_ylim(-3, 105)
        ax.set_ylabel("Success rate (%)")
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False, fontsize=9)

    bias = st[(st.noise_type == "bias") & (st.delay_ms == 0) & ~st.method.isin(EARLIER_BIAS_METHODS)]

    def fig1_iid_noise():
        # Only measured points: a controller appears only at the noise levels it was run at
        iid = st[(st.delay_ms == 0) & st.noise_type.isin(["iid", "none"])]
        if iid.empty:
            return
        fig, ax = plt.subplots(figsize=(6.4, 4))
        methods = ordered(iid.method)
        for j, m in enumerate(methods):
            curve(ax, iid[iid.method == m], m, colors.get(m), offset=(j - (len(methods) - 1) / 2) * 0.04)
        ax.set_xticks(sorted(iid.sigma_cm.unique()))
        finish_curve(ax, "Perception noise σ per axis (cm), fresh draw on every look")
        ax.set_title("Random noise: success by controller (95% Wilson intervals)")
        save(fig, "fig1_iid_noise")

    def fig2_bias_strategies():
        if bias.empty:
            return
        fig, ax = plt.subplots(figsize=(6.4, 4))
        methods = ordered(bias.method)
        for j, m in enumerate(methods):
            curve(ax, bias[bias.method == m], m, colors.get(m), offset=(j - (len(methods) - 1) / 2) * 0.05)
        ax.set_xticks(sorted(bias.sigma_cm.unique()))
        finish_curve(ax, "Persistent bias σ per axis (cm), same offset on every look")
        ax.set_title("Persistent bias: success by recovery strategy")
        save(fig, "fig2_bias_strategies")

    def fig3_capture_radius():
        edges = [0, 10, 20, 25, 30, 35, 40, 50, 60, 80, 1000]
        labels = [f"{a}–{b}" if b < 1000 else f">{a}" for a, b in zip(edges[:-1], edges[1:])]
        groups = {"Single look": tm.method.isin(["Single look", "No retry"]) & (tm.sigma_cm > 0) & (tm.delay_ms == 0)}
        for m in ["Re-observe", "Expanding ring", "Contact-informed", "Contact + rotate"]:
            groups[m] = (tm.noise_type == "bias") & (tm.method == m)
        fig, ax = plt.subplots(figsize=(7.2, 4))
        for m, msk in groups.items():
            g = tm[msk]
            if g.empty:
                continue
            b = pd.cut(g.perception_error_mm, edges, labels=labels)
            r = g.groupby(b, observed=False).success.agg(["mean", "count"])
            r = r[r["count"] > 0]
            xs = [labels.index(str(i)) for i in r.index]
            ax.plot(xs, list(r["mean"] * 100), marker="o", lw=2, color=colors.get(m), label=m)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        finish_curve(ax, "Perception error of the first look (mm)")
        ax.set_title("Success by perception error")
        save(fig, "fig3_capture_radius")

    def fig4_ablation_3cm():
        def first(*names):
            return next((n for n in names if n in st.index), None)
        pairs = {"One look": (first("iid3cm_openloop", "noise_3cm"), first("bias3cm_openloop")),
                 "Averaging only": (first("iid3cm_filter_only"), first("bias3cm_filter_only")),
                 "Retries only": (first("iid3cm_retries_only"), first("bias3cm_retries_only")),
                 "Both": (first("iid3cm_adaptive", "adaptive_noise_3cm"), first("bias3cm_adaptive"))}
        pairs = {k: v for k, v in pairs.items() if v[0] or v[1]}
        if not pairs:
            return
        fig, ax = plt.subplots(figsize=(6.4, 4))
        x = np.arange(len(pairs))
        for j, (lab, col) in enumerate([("Random noise", "#4c72b0"), ("Persistent bias", "#c44e52")]):
            vals = [st.loc[v[j]] if v[j] else None for v in pairs.values()]
            ys = [v.success_rate * 100 if v is not None else np.nan for v in vals]
            lo = [max(0, v.success_rate * 100 - v.ci95_low * 100) if v is not None else 0 for v in vals]
            hi = [max(0, v.ci95_high * 100 - v.success_rate * 100) if v is not None else 0 for v in vals]
            xs = x + (j - 0.5) * 0.38
            ax.bar(xs, np.nan_to_num(ys), 0.36, yerr=[lo, hi], capsize=3, color=col, label=lab)
            for xi, y, h in zip(xs, ys, hi):
                if not np.isnan(y):
                    ax.text(xi, y + h + 2, f"{y:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(list(pairs))
        ax.set_ylim(0, 115)
        ax.set_ylabel("Success rate (%)")
        ax.legend(frameon=False)
        ax.set_title("3 cm: what averaging and retries each add")
        save(fig, "fig4_ablation_3cm")

    def fig5_time():
        if bias.empty:
            return
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        methods = ordered(bias.method)
        sigmas = sorted(bias.sigma_cm.unique())
        w = 0.8 / max(len(methods), 1)
        for j, m in enumerate(methods):
            r = bias[bias.method == m].set_index("sigma_cm").reindex(sigmas)
            xs = np.arange(len(sigmas)) + (j - (len(methods) - 1) / 2) * w
            axs[0].bar(xs, r.success_within_budget * 100, w, color=colors.get(m), label=m)
            axs[1].bar(xs, r.mean_duration_success_s, w, color=colors.get(m), label=m)
        for ax in axs:
            ax.set_xticks(range(len(sigmas)))
            ax.set_xticklabels([f"{s:g} cm" for s in sigmas])
            ax.set_xlabel("Persistent bias σ")
        axs[0].set_ylabel(f"Success within {TIME_BUDGET_S} s (%)")
        axs[1].set_ylabel("Mean time of successful trials (s)")
        axs[0].legend(frameon=False, fontsize=8)
        save(fig, "fig5_time")

    def fig6_bias_direction():
        methods = [m for m in ["Contact-informed", "Contact + rotate"] if m in set(tm.method)]
        if not methods:
            return
        names = ["Along (0–30°)", "Diagonal (30–60°)", "Across (60–90°)"]
        fig, axs = plt.subplots(1, len(methods), figsize=(6.4 * len(methods), 4), sharey=True, squeeze=False)
        for ax, method in zip(axs[0], methods):
            c = tm[(tm.noise_type == "bias") & (tm.method == method) & tm.bias_angle_deg.notna()]
            bins = pd.cut(c.bias_angle_deg, [-0.1, 30, 60, 90], labels=names)
            r = c.groupby([c.sigma_cm, bins], observed=False).success.agg(["mean", "count"]).reset_index()
            sigmas = sorted(r.sigma_cm.unique())
            for j, (lab, col) in enumerate(zip(names, ["#55a868", "#ccb974", "#c44e52"])):
                rr = r[r.bias_angle_deg.astype(str) == lab].set_index("sigma_cm").reindex(sigmas)
                xs = np.arange(len(sigmas)) + (j - 1) * 0.27
                ax.bar(xs, rr["mean"].fillna(0) * 100, 0.25, color=col, label=lab)
                for xi, m, n in zip(xs, rr["mean"].fillna(0), rr["count"].fillna(0)):
                    if n > 0:
                        ax.text(xi, m * 100 + 1, f"{m * 100:.0f}%\nn={int(n)}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(range(len(sigmas)))
            ax.set_xticklabels([f"{s:g} cm" for s in sigmas])
            ax.set_ylim(0, 138)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_xlabel("Persistent bias σ")
            ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
            ax.set_title(f"{method}: success by bias direction vs closing axis")
        axs[0][0].set_ylabel("Success rate (%)")
        save(fig, "fig6_bias_direction")

    def fig7_placement_error():
        keep = st[(st.delay_ms == 0) & (st.successes > 0) & (st.noise_type != "other")]
        keep = keep.sort_values(["noise_type", "sigma_cm", "method"])
        data = [tm[(tm.condition == cnd) & tm.success].place_error_mm.values for cnd in keep.index]
        names = [f"{r.noise_type} {r.sigma_cm:g} cm · {r.method}" if r.noise_type != "none" else "Nominal"
                 for r in keep.itertuples()]
        fig, ax = plt.subplots(figsize=(7, 0.28 * len(names) + 1.2))
        try:
            ax.boxplot(data, orientation="horizontal", showfliers=True, widths=0.6)   # matplotlib >= 3.10
        except TypeError:
            ax.boxplot(data, vert=False, showfliers=True, widths=0.6)                 # older matplotlib
        ax.set_yticks(range(1, len(names) + 1))
        ax.set_yticklabels(names, fontsize=8)
        ax.axvline(30, color="#c44e52", ls="--", lw=1)
        ax.set_xlabel("Placement error on successful trials (mm); dashed = 30 mm success threshold")
        save(fig, "fig7_placement_error")

    def fig8_attempt_budget():
        ab = attempt_budget(tm[(tm.noise_type == "bias") & ~tm.method.isin(EARLIER_BIAS_METHODS)])
        if ab.empty:
            return
        ab = ab[ab.groupby("sigma_cm").max_attempts.transform("max") > 1]   # skip levels where nobody retried
        if ab.empty:
            return
        sigmas = sorted(ab.sigma_cm.unique())
        fig, axs = plt.subplots(1, len(sigmas), figsize=(3 * len(sigmas), 3.4), sharey=True, squeeze=False)
        for ax, s in zip(axs[0], sigmas):
            for m in ordered(ab[ab.sigma_cm == s].method):
                g = ab[(ab.sigma_cm == s) & (ab.method == m)]
                ax.plot(g.max_attempts.to_numpy(), (g.success_rate * 100).to_numpy(), marker="o", ms=3, color=colors.get(m), label=m)
            ax.set_title(f"bias {s:g} cm")
            ax.set_xlabel("Max grasp attempts")
            ax.set_xticks(range(1, int(ab.max_attempts.max()) + 1))
        axs[0][0].set_ylabel("Success rate (%)")
        axs[0][-1].legend(frameon=False, fontsize=7)
        save(fig, "fig8_attempt_budget")

    def fig9_robustness():
        var = st_all[(st_all.variant != "") & (st_all.noise_type == "bias")]
        if var.empty:
            return
        sigmas = sorted(var.sigma_cm.unique())
        variants = [""] + sorted(var.variant.unique())
        fig, axs = plt.subplots(1, len(sigmas), figsize=(6.4 * len(sigmas), 4), sharey=True, squeeze=False)
        for ax, s in zip(axs[0], sigmas):
            here = st_all[(st_all.noise_type == "bias") & (st_all.sigma_cm == s) & st_all.variant.isin(variants)
                          & ~st_all.method.isin(EARLIER_BIAS_METHODS)]
            methods = ordered(here[here.variant != ""].method)
            w = 0.8 / len(variants)
            for j, v in enumerate(variants):
                r = here[here.variant == v].set_index("method").reindex(methods)
                xs = np.arange(len(methods)) + (j - (len(variants) - 1) / 2) * w
                y = r.success_rate * 100
                err = [(y - r.ci95_low * 100).clip(lower=0).fillna(0), (r.ci95_high * 100 - y).clip(lower=0).fillna(0)]
                ax.bar(xs, y.fillna(0), w, yerr=err, capsize=2, label=v or "main runs")
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(methods, rotation=20, ha="right")
            ax.set_ylim(0, 105)
            ax.set_title(f"bias {s:g} cm: does the ranking hold?")
            ax.legend(frameon=False, fontsize=8)
        axs[0][0].set_ylabel("Success rate (%)")
        save(fig, "fig9_robustness")

    for make in (fig1_iid_noise, fig2_bias_strategies, fig3_capture_radius, fig4_ablation_3cm, fig5_time,
                 fig6_bias_direction, fig7_placement_error, fig8_attempt_budget, fig9_robustness):
        try:
            make()
        except Exception:  # one broken figure should not stop the others
            plt.close("all")
            failed.append(make.__name__)
            print(f"\n{make.__name__} failed; the other figures are still made. Paste this to get it fixed:")
            traceback.print_exc()
    return made, failed


# ---------------------------------------------------------------- commands

def cmd_select(args):
    inv = inventory(args.since)
    summary = inv.groupby("status").agg(files=("file", "count"), trials=("trials", "sum"))
    print(summary.to_string(), "\n")
    for status in ["used_incomplete", "infrastructure_failure", "superseded", "side_experiments", "pilot", "empty", "before_cutoff"]:
        f = inv[inv.status == status]
        if len(f):
            print(f"{status} ({len(f)}):")
            for r in f.itertuples():
                print(f"   {r.file}  ({r.trials} trials)")
    if not args.move:
        print("\nDry run. Add --move to move the unused files into results/excluded/<reason>/.")
        return
    in_git = subprocess.run(["git", "-C", str(ROOT), "rev-parse"], capture_output=True).returncode == 0
    moved = 0
    # Runs from before the cutoff stay where they are: they are older-code runs, not rejects.
    for r in inv[~inv.status.isin(["used", "used_incomplete", "before_cutoff"])].itertuples():
        src = RESULTS / r.file
        dst_dir = RESULTS / "excluded" / r.status
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / r.file
        tracked = in_git and subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(src)],
                                            capture_output=True).returncode == 0
        if tracked:
            subprocess.run(["git", "-C", str(ROOT), "mv", str(src), str(dst)], check=True)
        else:
            shutil.move(str(src), str(dst))
        moved += 1
    inv.drop(columns=["df"]).to_csv(RESULTS / "manifest.csv", index=False)
    print(f"\nMoved {moved} files into results/excluded/. Wrote results/manifest.csv.")


def cmd_figures(args):
    inv = inventory(args.since)
    t = trials_table(inv)
    figdir, tabdir = RESULTS / "figures", RESULTS / "tables"
    figdir.mkdir(exist_ok=True)
    tabdir.mkdir(exist_ok=True)
    for old in list(figdir.glob("fig*.png")) + list(figdir.glob("fig*.pdf")):
        old.unlink()   # figures without data in this selection must not linger from an earlier run
    success_table(t).to_csv(tabdir / "success_rates.csv", index=False, float_format="%.4f")
    paired_tests(t).to_csv(tabdir / "paired_tests.csv", index=False, float_format="%.4g")
    attempt_budget(t).to_csv(tabdir / "attempt_budget.csv", index=False, float_format="%.4f")
    made, failed = figures(t, figdir)
    inc = inv[inv.status == "used_incomplete"]
    print(f"{len(t)} trials from {inv.status.isin(['used', 'used_incomplete']).sum()} runs.")
    if len(inc):
        print("Incomplete runs still in use: " + ", ".join(f"{r.file} ({r.trials})" for r in inc.itertuples()))
    print(f"Figures: {', '.join(made)} -> {figdir}")
    if failed:
        print(f"Figures that failed (see the messages above): {', '.join(failed)}")
    print(f"Tables: success_rates.csv, paired_tests.csv, attempt_budget.csv -> {tabdir}")


def tag_time(tag=FREEZE_TAG):
    """Commit time of the frozen-code tag (local time, like the results file names), or None."""
    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M:%S", tag],
                         capture_output=True, text=True)
    return pd.Timestamp(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "figures"):
        p = sub.add_parser(name)
        p.add_argument("--since", default=None,
                       help=f"ignore runs started before this date, e.g. 2026-12-10; 'all' uses every run "
                            f"(default: the commit time of the {FREEZE_TAG} tag)")
        if name == "select":
            p.add_argument("--move", action="store_true", help="move unused files into results/excluded/<reason>/")
    args = ap.parse_args()
    if args.since is not None:
        args.since = None if args.since.lower() == "all" else pd.Timestamp(args.since)
    else:
        args.since = tag_time()
        if args.since is None:
            print(f"No {FREEZE_TAG} tag found: using every run.")
        else:
            print(f"Using runs started on or after {args.since} (the {FREEZE_TAG} tag); --since all uses every run.")
    {"select": cmd_select, "figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
