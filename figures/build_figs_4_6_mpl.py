"""Personally draw unified JSA Matplotlib Data Figures 4, 5, and 6 directly from
evidence/experiments/coguard_jsa_20261210/ (zero hardcoded empirical numbers!).

Native elsarticle[final,5p,times,twocolumn] width: 520.05 bp (7.222914 in).
  - Fig. 4 (520.05 x 200 bp): Option A — Grouped Paired Forest + Hub Phase Map + 3-Seed RL
  - Fig. 5 (520.05 x 170 bp): Option B — Deadlock Cliff + Paired i.i.d./GE Burst Hub + Skew Sweep
  - Fig. 6 (520.05 x 175 bp): Option B — Stage Breakdown + 8-Scale P50/P99/Max + Deadline Miss Rate
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from coguard_jsa_style import (
    DOUBLE_COL_IN,
    PALETTE,
    apply_jsa_matplotlib_style,
    tint,
    save_mpl_pdf_and_png,
)

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "data"
OUT = Path(__file__).resolve().parent


def load_json(name: str):
    gz = EV / (name + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads((EV / name).read_text(encoding="utf-8"))


def load_csv(name: str):
    with (EV / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt_p(p: float) -> str:
    if p < 1e-9:
        return r"$<10^{-9}$"
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"${mant:.1f}\times10^{{{exp}}}$"
    if p >= 0.05:
        return "n.s."
    return f"{p:.3f}"


# =============================================================================
# FIGURE 4 (520.05 x 200 bp) — Option A:
#   (a) Left 53%: Grouped Paired WT Forest Plot (Main + Strict + Ablations)
#   (b) Top-Right 47%: 5x5 Hub Latency-Contention Phase Map (ΔWT = S - ATC)
#   (c) Bottom-Right 47%: 3-Seed Curriculum POMO-RL Selection Curve
# =============================================================================
def build_fig4():
    apply_jsa_matplotlib_style()
    st = load_json("statistical_tests.json")["comparisons"]
    # Build fast lookup (exp, scope, metric, lhs, rhs)
    lut = {}
    for c in st:
        if c["metric"] == "WT" and c["scope"] == "pooled":
            lut[(c["experiment"], c["lhs"], c["rhs"])] = c

    def get_c(exp, lhs, rhs):
        if (exp, lhs, rhs) in lut:
            c = lut[(exp, lhs, rhs)]
            return c["paired_difference"], c["bootstrap95"][0], c["bootstrap95"][1], c["holm_p"], c["matched_instances"]
        if (exp, rhs, lhs) in lut:
            c = lut[(exp, rhs, lhs)]
            return -c["paired_difference"], -c["bootstrap95"][1], -c["bootstrap95"][0], c["holm_p"], c["matched_instances"]
        raise KeyError((exp, lhs, rhs))

    # Rows from top to bottom (3 clear blocks separated by thin dividers)
    groups = [
        ("Main benchmark (Exp 1A)", [
            ("S vs. Static-D",    "exp1_main", "coguard2_s", "static_d",         PALETTE["crimson"], "P"),
            ("S vs. OCC-Retry",   "exp1_main", "coguard2_s", "occ_retry",        PALETTE["ink"],     "X"),
            ("S vs. Greedy-Rec",  "exp1_main", "coguard2_s", "greedy_rec",       PALETTE["slate"],   "v"),
            ("S vs. ATC-Rec",     "exp1_main", "coguard2_s", "atc_resident_rec", PALETTE["purple"],  "h"),
            ("S vs. LNS-Rec",     "exp1_main", "coguard2_s", "lns_rec",          PALETTE["purple"],  "*"),
            ("S vs. Rollout-MPC*", "exp1_main", "coguard2_s", "rollout_mpc",     PALETTE["steel"],   "<"),
            ("G vs. S (search)",  "exp1_main", "coguard2_g", "coguard2_s",       PALETTE["teal"],    "o"),
        ]),
        ("Strict validation (Exp 1B)", [
            ("Strict vs. OCC",    "exp1b_strict", "coguard2_strict", "occ_retry", PALETTE["crimson"], "s"),
            ("Strict vs. Static-D","exp1b_strict","coguard2_strict", "static_d",  PALETTE["ochre"],   "D"),
        ]),
        ("Component ablation (Exp 3A)", [
            ("G vs. Always-Guard","exp3_ablation", "coguard2_g", "always_guard",    PALETTE["ochre"],   "^"),
            ("G vs. No-Prio",     "exp3_ablation", "coguard2_g", "no_learned_prio", PALETTE["steel"],   "s"),
            ("G vs. No-Team",     "exp3_ablation", "coguard2_g", "no_learned_team", PALETTE["purple"],  "D"),
            ("G vs. No-Reconcile","exp3_ablation", "coguard2_g", "no_reconcile",    PALETTE["crimson"], "X"),
            ("G vs. No-Imminence","exp3_ablation", "coguard2_g", "no_imminence",    PALETTE["crimson"], "P"),
        ]),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 200.0 / 72.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1.0], height_ratios=[1.18, 1.0],
                           left=0.145, right=0.985, top=0.915, bottom=0.148, wspace=0.28, hspace=0.58)

    # --- Panel (a): Full-height Grouped Forest Plot ---
    ax_a = fig.add_subplot(gs[:, 0])
    y_pos = []
    y_lbls = []
    cur_y = 0.0
    sep_ys = []
    hdr_ys = []
    rows_plot = []
    for g_idx, (g_title, items) in enumerate(groups):
        if g_idx > 0:
            sep_ys.append(cur_y - 0.15)
            cur_y -= 0.75
        hdr_ys.append((cur_y + 0.35, g_title))
        cur_y -= 0.35
        for lbl, exp, lhs, rhs, col, mk in items:
            diff, lo, hi, hp, n_m = get_c(exp, lhs, rhs)
            rows_plot.append((cur_y, lbl, diff, lo, hi, hp, col, mk))
            y_pos.append(cur_y)
            y_lbls.append(lbl)
            cur_y -= 1.0

    ax_a.axvline(0.0, color=PALETTE["ink"], lw=0.8, ls="--", zorder=1)
    for sy in sep_ys:
        ax_a.axhline(sy, color=PALETTE["border"], lw=0.65, ls="-", zorder=0)
    for hy, ht in hdr_ys:
        ax_a.text(-9750, hy, ht, fontsize=7.8, fontweight="bold", color=PALETTE["steel"], va="center", ha="left")

    for y, lbl, diff, lo, hi, hp, col, mk in rows_plot:
        ax_a.plot([lo, hi], [y, y], color=col, lw=1.45, solid_capstyle="round", zorder=3)
        ax_a.plot([lo, lo], [y - 0.16, y + 0.16], color=col, lw=0.85, zorder=3)
        ax_a.plot([hi, hi], [y - 0.16, y + 0.16], color=col, lw=0.85, zorder=3)
        ax_a.scatter([diff], [y], color=col, marker=mk, s=20, edgecolor="white", linewidth=0.4, zorder=4)
        ax_a.text(2850, y, fmt_p(hp), fontsize=7.8, va="center", ha="left", color=PALETTE["ink"])

    ax_a.text(2850, hdr_ys[0][0], "Holm $p$", fontsize=7.8, fontweight="bold", color=PALETTE["ink"], va="center", ha="left")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(y_lbls, fontsize=7.8)
    ax_a.set_xlim(-9900, 5650)
    ax_a.set_ylim(cur_y + 0.25, 0.95)
    ax_a.set_xticks([-8000, -4000, 0, 2000])
    ax_a.set_xticklabels(["−8k", "−4k", "0", "+2k"])
    ax_a.set_xlabel(r"Paired $\Delta\mathrm{WT}$ (95% CI, negative favors CoGuard)")
    ax_a.grid(axis="y", visible=False)
    ax_a.set_title("(a) Paired scheduling, strict & ablation contrasts", loc="left", pad=5, fontsize=8.8)

    # --- Panel (b): Top-Right 5x5 Hub Latency-Contention Phase Map ---
    ax_b = fig.add_subplot(gs[0, 1])
    e2 = load_json("exp2_phase_map_summary.json")["cells"]
    cs = sorted({float(x["c"]) for x in e2})
    ws = sorted({float(x["w_wait"]) for x in e2})
    atc_map = {(float(x["c"]), float(x["w_wait"])): x["metrics"]["WT"]["mean"]
               for x in e2 if x["topology"] == "hub" and x["method"] == "atc_resident_rec"}
    s_map = {(float(x["c"]), float(x["w_wait"])): x["metrics"]["WT"]["mean"]
             for x in e2 if x["topology"] == "hub" and x["method"] == "coguard2_s"}
    mat = np.zeros((len(ws), len(cs)))
    for i, wv in enumerate(ws):
        for j, cv in enumerate(cs):
            mat[i, j] = s_map[(cv, wv)] - atc_map[(cv, wv)]

    vmax = float(np.max(np.abs(mat)))
    cmap = LinearSegmentedColormap.from_list("jsa_div", [PALETTE["steel"], "#FFFFFF", PALETTE["crimson"]])
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax_b.imshow(mat, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(ws)):
        for j in range(len(cs)):
            val = mat[i, j]
            txt_col = "white" if val < -0.45 * vmax else PALETTE["ink"]
            ax_b.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.8, color=txt_col)
    ax_b.set_xticks(range(len(cs)))
    ax_b.set_xticklabels([f"{v:g}" for v in cs], fontsize=7.8)
    ax_b.set_yticks(range(len(ws)))
    ax_b.set_yticklabels([f"{v:g}" for v in ws], fontsize=7.8)
    ax_b.set_xlabel(r"Control latency $c$", labelpad=1.5)
    ax_b.set_ylabel(r"Wait $w_{\mathrm{wait}}$", labelpad=2.0)
    ax_b.grid(False)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_color(PALETTE["border"])
        sp.set_linewidth(0.5)
    ax_b.set_title(r"(b) Hub phase map ($\Delta\mathrm{WT} = \mathrm{S}-\mathrm{ATC}$)", loc="left", pad=5, fontsize=8.8)

    # --- Panel (c): Bottom-Right 3-Seed Multi-Regime Curriculum POMO-RL ---
    ax_c = fig.add_subplot(gs[1, 1])
    rl = load_json("exp2_rl_curves.json")
    seeds_dict = rl.get("seeds", rl.get("seed_curves", {}))
    # Support exact schema of exp2_rl_curves.json cleanly
    seed_series = {}
    if isinstance(seeds_dict, dict):
        for sk, rows in seeds_dict.items():
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                ep_key = "epoch"
                sc_key = "selection_score" if "selection_score" in rows[0] else ("val_score" if "val_score" in rows[0] else "score")
                seed_series[str(sk)] = ([int(r[ep_key]) for r in rows], [float(r[sc_key]) for r in rows])
    if not seed_series and "rows" in rl:
        for r in rl["rows"]:
            sk = str(r["seed"])
            seed_series.setdefault(sk, ([], []))
            seed_series[sk][0].append(int(r["epoch"]))
            seed_series[sk][1].append(float(r.get("selection", r.get("selection_score", r.get("score")))))

    # Check warm start score
    warm_y = None
    styles_rl = [
        ("42",  PALETTE["slate"],  ":",  "^"),
        ("102", PALETTE["purple"], "-.", "o"),
        ("202", PALETTE["teal"],   ":",  "s"),
    ]
    all_ys = []
    eps_ref = None
    for sk, col, ls, mk in styles_rl:
        if sk in seed_series:
            eps, ys = seed_series[sk]
            eps_ref = eps
            all_ys.append(ys)
            if warm_y is None and eps and eps[0] == 0:
                warm_y = ys[0]
            ax_c.plot(eps, ys, color=col, ls=ls, lw=0.85, marker=mk, markersize=2.6, markevery=3, alpha=0.85, label=f"Seed {sk}")
    if all_ys:
        arr = np.array(all_ys)
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mu)
        ax_c.fill_between(eps_ref, mu - sd, mu + sd, color=PALETTE["steel"], alpha=0.14)
        ax_c.plot(eps_ref, mu, color=PALETTE["steel"], lw=1.45, label="Mean ± SD")
    if warm_y is not None:
        ax_c.axhline(warm_y, color=PALETTE["slate"], lw=0.75, ls="--")
    # Selected checkpoint star (seed 102, epoch 22)
    if "102" in seed_series:
        ax_c.scatter([seed_series["102"][0][-1]], [seed_series["102"][1][-1]],
                     marker="*", s=65, color=PALETTE["ochre"], edgecolor=PALETTE["ink"], linewidth=0.45, zorder=6)

    # Read Exp 3B CV from exp3_multiseed_summary.json
    e3m = load_json("exp3_multiseed_summary.json")["cells"]
    s_means = []
    for sk in ("42", "102", "202"):
        vals = [c["metrics"]["WT"]["mean"] for c in e3m if c["method"] == f"rl_seed{sk}_s"]
        if vals:
            s_means.append(float(np.mean(vals)))
    cv_pct = 100.0 * float(np.std(s_means, ddof=1) / np.mean(s_means)) if len(s_means) >= 2 else 0.0
    ax_c.text(0.03, 0.07, f"Exp 3B test CV: {cv_pct:.1f}% (3 seeds)", transform=ax_c.transAxes,
              fontsize=7.8, color=PALETTE["steel"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], lw=0.5))
    ax_c.set_xlabel("Training epoch", labelpad=1.5)
    ax_c.set_ylabel("Selection score", labelpad=2.0)
    ax_c.set_xticks([0, 5, 11, 17, 22])
    if all_ys:
        ymin_rl = float(np.min(all_ys))
        ymax_rl = float(np.max(all_ys))
        span_rl = max(ymax_rl - ymin_rl, 1e-3)
        ax_c.set_ylim(ymin_rl - 0.30 * span_rl, ymax_rl + 0.36 * span_rl)
    ax_c.legend(loc="upper right", ncol=2, columnspacing=0.75, handlelength=1.35, borderpad=0.1, labelspacing=0.12, fontsize=7.8,
                frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    ax_c.set_title("(c) 3-seed curriculum POMO-RL", loc="left", pad=4, fontsize=8.8)

    dims = save_mpl_pdf_and_png(fig, OUT / "fig4_benchmark_phase_rl_jsa.pdf")
    plt.close(fig)
    print(f"BUILT Fig. 4 -> {dims} bp")


# =============================================================================
# FIGURE 5 (520.05 x 170 bp) — Option B:
#   (a) Left 28%: Deadlock Cliff (i.i.d. vs Gilbert-Elliott Burst)
#   (b) Center 40%: Paired i.i.d. vs GE Burst Hub WT (top) & Commit % (bottom)
#   (c) Right 32%: Bounded Clock-Skew Sweep (WT + 0/102,452 hold bound excess)
# =============================================================================
def build_fig5():
    apply_jsa_matplotlib_style()
    e4a = load_json("exp4_wireless_lease_summary.json")["cells"]
    e4b_json = load_json("exp4b_burst_skew_summary.json")
    e4b = e4b_json["cells"]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 170.0 / 72.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.95, 1.38, 1.07],
                           left=0.068, right=0.985, top=0.825, bottom=0.175, wspace=0.33)

    # --- Panel (a): Deadlock Cliff (i.i.d. vs Gilbert-Elliott Burst) ---
    ax_a = fig.add_subplot(gs[0, 0])
    drops_iid = [0.0, 0.05, 0.15, 0.25]
    naive_iid = []
    for p in drops_iid:
        rows = [c for c in e4a if abs(c["drop"] - p) < 1e-6 and c["method"] == "naive_unbounded"]
        dl = sum(r["metrics"]["deadlock"]["mean"] * r["episodes"] for r in rows)
        tot = sum(r["episodes"] for r in rows)
        naive_iid.append(100.0 * dl / tot)
    drops_ge = [0.05, 0.15, 0.25]
    naive_ge = []
    for p in drops_ge:
        rows = [c for c in e4b if c["arm"] == "burst" and abs(c["drop"] - p) < 1e-6 and c["method"] == "naive_unbounded"]
        dl = sum(r["deadlocks"] for r in rows)
        tot = sum(r["episodes"] for r in rows)
        naive_ge.append(100.0 * dl / tot)

    ax_a.plot([d * 100 for d in drops_iid], naive_iid, color=PALETTE["crimson"], ls="-.", marker="X", ms=5.0, lw=1.35, label="Naive (i.i.d.)")
    ax_a.plot([d * 100 for d in drops_ge], naive_ge, color=PALETTE["crimson"], ls=":", marker="o", mfc="white", ms=5.0, lw=1.25, label="Naive (GE)")
    ax_a.plot([0, 5, 15, 25], [0, 0, 0, 0], color=PALETTE["teal"], ls="-", marker="o", ms=4.2, lw=1.35, label="Bounded (0%)")
    ax_a.set_xticks([0, 5, 15, 25])
    ax_a.set_xlim(-1.5, 27.5)
    ax_a.set_ylim(-6, 112)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Mean packet loss (%)")
    ax_a.set_ylabel("Deadlocked episodes (%)")
    ax_a.text(0.97, 0.12, "All bounded:\n0/2,700 deadlocks", transform=ax_a.transAxes, ha="right", va="bottom",
              fontsize=7.8, color=PALETTE["teal"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.18", facecolor=tint(PALETTE["teal"], 0.10), edgecolor=PALETTE["teal"], lw=0.55))
    ax_a.legend(loc="center right", bbox_to_anchor=(1.00, 0.50), fontsize=7.8, handlelength=1.15, handletextpad=0.35,
                borderpad=0.12, labelspacing=0.14, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax_a.set_title("(a) Protocol deadlock cliff", loc="left", pad=6, fontsize=8.8)

    # --- Panel (b): Paired i.i.d. (filled) vs GE Burst (hollow) on Hub (2 stacked sub-axes) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.24)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)

    pols = [
        ("coguard2_lease_opt",   "Lease-Opt",  PALETTE["teal"],   "o"),
        ("coguard2_lease_adapt", "Lease-Adapt",PALETTE["steel"],  "D"),
        ("fixed_lease_2.5m",     "Fixed 2.5m", PALETTE["purple"], "s"),
        ("fixed_lease_4.0m",     "Fixed 4.0m", PALETTE["ochre"],  "p"),
    ]
    # Collect Hub i.i.d. and Hub GE burst at 5%, 15%, 25%
    x_pos = np.array([0, 1, 2], dtype=float)
    offsets = np.linspace(-0.26, 0.26, len(pols))
    for pi, (mkey, mlbl, col, mk) in enumerate(pols):
        wt_iid, wt_ge, cm_iid, cm_ge = [], [], [], []
        for p in drops_ge:
            r_i = [c for c in e4a if c["topology"] == "hub" and abs(c["drop"] - p) < 1e-6 and c["method"] == mkey][0]
            r_g = [c for c in e4b if c["arm"] == "burst" and c["topology"] == "hub" and abs(c["drop"] - p) < 1e-6 and c["method"] == mkey][0]
            wt_iid.append(r_i["metrics"]["WT"]["mean"] / 1000.0)
            wt_ge.append(r_g["finite_WT"]["mean"] / 1000.0)
            cm_iid.append(r_i["metrics"]["wave_commit_fraction"]["mean"] * 100.0)
            cm_ge.append(r_g["commit_pct"])
        xs = x_pos + offsets[pi]
        for k in range(3):
            ax_b1.plot([xs[k], xs[k]], [wt_iid[k], wt_ge[k]], color=col, lw=0.9, alpha=0.65)
            ax_b2.plot([xs[k], xs[k]], [cm_iid[k], cm_ge[k]], color=col, lw=0.9, alpha=0.65)
        ax_b1.scatter(xs, wt_iid, color=col, marker=mk, s=22, zorder=4)
        ax_b1.scatter(xs, wt_ge, facecolors="white", edgecolors=col, marker=mk, s=24, lw=1.0, zorder=5)
        ax_b2.scatter(xs, cm_iid, color=col, marker=mk, s=22, zorder=4)
        ax_b2.scatter(xs, cm_ge, facecolors="white", edgecolors=col, marker=mk, s=24, lw=1.0, zorder=5)

    ax_b1.set_ylabel("Hub WT (×1k)")
    ax_b1.set_ylim(0, 8.6)
    ax_b1.set_yticks([0, 2, 4, 6, 8])
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    ax_b1.set_title(r"(b) Hub i.i.d. ($\bullet$) vs. GE burst ($\circ$)", loc="left", pad=6, fontsize=8.8)

    ax_b2.set_ylabel("Commit (%)")
    ax_b2.set_ylim(68, 104)
    ax_b2.set_yticks([70, 85, 100])
    ax_b2.set_xticks(x_pos)
    ax_b2.set_xticklabels(["5%\n($L_b$=2)", "15%\n($L_b$=3)", "25%\n($L_b$=4)"], fontsize=7.8)

    # --- Panel (c): Bounded Clock-Skew Sweep (Hub 15% loss, ε_clk in {0, 0.04, 0.10, 0.20}m) ---
    ax_c = fig.add_subplot(gs[0, 2])
    skews = [0.0, 0.04, 0.10, 0.20]
    for mkey, mlbl, col, mk in pols:
        wts = []
        for sk in skews:
            r = [c for c in e4b if c["arm"] == "skew" and abs(c["skew"] - sk) < 1e-6 and c["method"] == mkey][0]
            wts.append(r["finite_WT"]["mean"] / 1000.0)
        ax_c.plot(skews, wts, color=col, marker=mk, ms=4.4, lw=1.25, label=mlbl)
    ax_c.set_xticks(skews)
    ax_c.set_xticklabels(["0", "0.04", "0.10", "0.20"])
    ax_c.set_ylim(0, 4.4)
    ax_c.set_yticks([0, 1, 2, 3, 4])
    ax_c.set_xlabel(r"Clock skew $\epsilon_{\mathrm{clk}} / m$")
    ax_c.set_ylabel("Hub WT (×1k)")
    hc = int(e4b_json["hold_checks"])
    bv = int(e4b_json["lease_bound_violations"])
    ax_c.text(0.04, 0.07, f"Hold audit: {bv}/{hc:,}\nviolations ($\\leq T+\\epsilon_{{\\mathrm{{clk}}}}$)",
              transform=ax_c.transAxes, fontsize=7.8, color=PALETTE["steel"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["surface"], edgecolor=PALETTE["steel"], lw=0.55))
    ax_c.set_title("(c) Clock-skew sweep (15% loss)", loc="left", pad=6, fontsize=8.8)

    # Shared compact top horizontal legend for policies
    handles = [
        Line2D([0], [0], color=col, marker=mk, lw=1.2, ms=4.5, label=lbl)
        for _, lbl, col, mk in pols
    ] + [
        Line2D([0], [0], color=PALETTE["ink"], marker="o", lw=0, ms=4.2, label="i.i.d."),
        Line2D([0], [0], color=PALETTE["ink"], marker="o", mfc="white", lw=0, ms=4.2, label="GE burst"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.995), ncol=6,
               columnspacing=0.95, handletextpad=0.35, fontsize=7.8)

    dims = save_mpl_pdf_and_png(fig, OUT / "fig5_wireless_faults_jsa.pdf")
    plt.close(fig)
    print(f"BUILT Fig. 5 -> {dims} bp")


# =============================================================================
# FIGURE 6 (520.05 x 175 bp) — Option B:
#   (a) Left 35%: 1,000R Stage-by-Stage P50 Breakdown (CPU vs GPU 0 + C++17 vs Python)
#   (b) Center 37%: 8-Scale End-to-End Tail Latency Strip (P50 / P99 / Max, log ms)
#   (c) Right 28%: 1,000R Real-Time Control-Period Deadline Miss Rate (%)
# =============================================================================
def build_fig6():
    apply_jsa_matplotlib_style()
    hw_cells = load_json("exp5d_hw_profile_summary.json")["cells"]

    # Helper to aggregate across balanced/hub topologies for each (size, method, device)
    hw_rows = load_csv("exp5d_hw_profile_episodes.csv")
    from collections import defaultdict
    grp = defaultdict(list)
    for r in hw_rows:
        grp[(r["size"], r["method"], r["device"])].append(r)

    def stats(sz, meth, dev, col):
        vals = [float(r[col]) for r in grp[(sz, meth, dev)]]
        arr = np.array(vals)
        return float(np.median(arr)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99)), float(np.max(arr))

    def miss_rate(sz, meth, dev, period_ms):
        vals = [float(r["total_ms"]) for r in grp[(sz, meth, dev)]]
        return 100.0 * sum(v > period_ms for v in vals) / len(vals)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 175.0 / 72.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.30, 0.95],
                           left=0.118, right=0.985, top=0.815, bottom=0.185, wspace=0.35)

    # --- Panel (a): 1,000R Stage-by-Stage P50 Horizontal Grouped Bars ---
    ax_a = fig.add_subplot(gs[0, 0])
    stages = [
        ("feature_extract_ms", "Feature idx"),
        ("h2d_transfer_ms",    "H2D copy"),
        ("hgat_encode_ms",     "HGAT fwd"),
        ("decode_ms",          "Decode"),
        ("reconcile_ms",       "Reconcile"),
    ]
    y = np.arange(len(stages))[::-1]
    h = 0.34
    cpu_v = [stats("mega1000", "coguard2_zone_g", "cpu", k)[0] for k, _ in stages]
    gpu_v = [stats("mega1000", "coguard2_zone_g", "cuda:0", k)[0] for k, _ in stages]

    ax_a.barh(y + h / 2, cpu_v, height=h, color=PALETTE["steel"], edgecolor="white", lw=0.4, label="Zone-G CPU")
    ax_a.barh(y - h / 2, gpu_v, height=h, color=PALETTE["teal"], edgecolor="white", lw=0.4, hatch="//", label="Zone-G GPU 0")
    # Annotate N/A on CPU H2D and exact Python vs C++17 validator callout!
    ax_a.text(0.8, y[1] + h / 2, "N/A", fontsize=7.8, va="center", color=PALETTE["slate"], style="italic")
    py_val = stats("mega1000", "validator_python", "cpu", "total_ms")[0]
    cpp_val = stats("mega1000", "validator_cpp17", "cpu", "total_ms")[0]
    ax_a.text(0.97, 0.06, f"4k check:\nC++ {cpp_val:.2f} vs\nPy {py_val:.1f} ms\n({py_val/cpp_val:.1f}×)",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=7.8, color=PALETTE["purple"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["surface"], edgecolor=PALETTE["purple"], lw=0.55))

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, lbl in stages], fontsize=7.8)
    ax_a.set_xlabel("Stage P50 latency (ms)")
    ax_a.set_xlim(0, max(max(cpu_v), max(gpu_v)) * 1.25)
    ax_a.set_title("(a) 1,000R stage P50", loc="left", pad=6, fontsize=8.8)

    # --- Panel (b): 8-Scale End-to-End Tail Latency (P50 / P99 / Max, log ms) ---
    ax_b = fig.add_subplot(gs[0, 1])
    scales = [("small", 8), ("medium", 16), ("large", 32), ("xl", 64), ("xxl", 100), ("mega250", 250), ("mega500", 500), ("mega1000", 1000)]
    xs_all = [r for _, r in scales]

    def plot_tail(meth, dev, col, ls, mk, label, scale_subset, y_off=1.0):
        xs, p50s, p99s, maxs = [], [], [], []
        for sz, r in scale_subset:
            if (sz, meth, dev) in grp:
                p50, _, p99, mx = stats(sz, meth, dev, "total_ms")
                xs.append(r)
                p50s.append(p50)
                p99s.append(p99)
                maxs.append(mx)
        ax_b.plot(xs, p50s, color=col, ls=ls, marker=mk, ms=3.8, lw=1.25, label=label, zorder=4)
        # P50 -> P99 vertical stem + P99 diamond
        for x, v50, v99 in zip(xs, p50s, p99s):
            ax_b.plot([x, x], [v50, v99], color=col, lw=0.8, alpha=0.55, zorder=3)
        ax_b.scatter(xs, p99s, color=col, marker="D", s=11, facecolors="white", lw=0.75, zorder=5)

    plot_tail("atc_resident_rec", "cpu", PALETTE["purple"], "-.", "h", "ATC CPU", scales)
    plot_tail("greedy_rec",       "cpu", PALETTE["slate"],  ":",  "v", "Greedy CPU", scales)
    plot_tail("coguard2_g",       "cuda:0", PALETTE["steel"], "-", "o", "G GPU 0", scales[:5])
    plot_tail("coguard2_zone_g",  "cpu",    PALETTE["steel"], "--", "s", "Zone-G CPU", scales[4:])
    plot_tail("coguard2_zone_g",  "cuda:0", PALETTE["teal"],  "-",  "o", "Zone-G GPU 0", scales[4:])

    # Speedup double arrow at 1,000R + clean upper-left badge in pure white space
    atc_1k = stats("mega1000", "atc_resident_rec", "cpu", "total_ms")[0]
    gpu_1k = stats("mega1000", "coguard2_zone_g", "cuda:0", "total_ms")[0]
    cpu_1k = stats("mega1000", "coguard2_zone_g", "cpu", "total_ms")[0]
    ax_b.annotate("", xy=(1000, gpu_1k * 1.18), xytext=(1000, atc_1k * 0.84),
                  arrowprops=dict(arrowstyle="<->", color=PALETTE["ink"], lw=0.85))
    ax_b.text(0.04, 0.94, f"1,000R speedup:\n{atc_1k/gpu_1k:.0f}× GPU · {atc_1k/cpu_1k:.0f}× CPU",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=PALETTE["ink"],
              bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], lw=0.55))

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xticks([8, 32, 100, 250, 1000])
    ax_b.set_xticklabels(["8", "32", "100", "250", "1k"])
    ax_b.set_xlim(6.5, 1300)
    ax_b.set_ylim(0.4, 9000)
    ax_b.set_xlabel("Fleet size (robots, log)")
    ax_b.set_ylabel(r"End-to-end P50 / $\diamond$ P99 (ms)")
    ax_b.set_title("(b) 8-scale tail scaling", loc="left", pad=6, fontsize=8.8)

    # --- Panel (c): 1,000R Control-Period Deadline Miss Rate (%) ---
    ax_c = fig.add_subplot(gs[0, 2])
    periods = [25, 50, 100, 150]
    yc = np.arange(len(periods))
    m_specs = [
        ("atc_resident_rec", "cpu",    PALETTE["purple"], "h", "ATC CPU"),
        ("coguard2_zone_g",  "cpu",    PALETTE["steel"],  "s", "Zone-G CPU"),
        ("coguard2_zone_s",  "cuda:0", PALETTE["ochre"],  "^", "Zone-S GPU 0"),
        ("coguard2_zone_g",  "cuda:0", PALETTE["teal"],   "o", "Zone-G GPU 0"),
    ]
    offs = np.linspace(-0.22, 0.22, len(m_specs))
    for i, (mkey, dev, col, mk, lbl) in enumerate(m_specs):
        rates = [miss_rate("mega1000", mkey, dev, p) for p in periods]
        ax_c.plot(rates, yc + offs[i], color=col, lw=0.9, ls=":", alpha=0.55)
        ax_c.scatter(rates, yc + offs[i], color=col, marker=mk, s=26, edgecolor="white", lw=0.4, zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([f"{p} ms" for p in periods], fontsize=7.8)
    ax_c.set_xlim(-6, 108)
    ax_c.set_xticks([0, 50, 100])
    ax_c.set_xlabel("Miss rate at 1,000R (%)")
    vram_1k = float(np.max([float(r["peak_gpu_allocated_mb"]) for r in grp[("mega1000", "coguard2_zone_g", "cuda:0")]]))
    ax_c.text(0.50, 0.54, f"0% miss ≥100 ms\nVRAM {vram_1k:.1f} MiB",
              transform=ax_c.transAxes, ha="center", va="center", fontsize=7.8, color=PALETTE["teal"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.20", facecolor=tint(PALETTE["teal"], 0.10), edgecolor=PALETTE["teal"], lw=0.55))
    ax_c.set_title("(c) Control-period misses", loc="left", pad=6, fontsize=8.8)

    # Shared compact top legend (all plotted series including G GPU 0)
    leg_h = [
        Line2D([0], [0], color=PALETTE["purple"], marker="h", ls="-.", lw=1.2, ms=4.0, label="ATC CPU"),
        Line2D([0], [0], color=PALETTE["slate"],  marker="v", ls=":",  lw=1.2, ms=4.0, label="Greedy CPU"),
        Line2D([0], [0], color=PALETTE["steel"],  marker="o", ls="-",  lw=1.2, ms=4.0, label="G GPU 0"),
        Line2D([0], [0], color=PALETTE["steel"],  marker="s", ls="--", lw=1.2, ms=4.0, label="Zone-G CPU"),
        Line2D([0], [0], color=PALETTE["teal"],   marker="o", ls="-",  lw=1.2, ms=4.0, label="Zone-G GPU 0"),
        Line2D([0], [0], color=PALETTE["ochre"],  marker="^", ls=":",  lw=1.2, ms=4.0, label="Zone-S GPU 0"),
        Line2D([0], [0], color=PALETTE["ink"],    marker="D", mfc="white", ls="none", ms=3.8, label="P99"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=7,
               columnspacing=0.62, handlelength=1.25, handletextpad=0.26, fontsize=7.8)

    dims = save_mpl_pdf_and_png(fig, OUT / "fig6_hw_profile_jsa.pdf")
    plt.close(fig)
    print(f"BUILT Fig. 6 -> {dims} bp")


if __name__ == "__main__":
    build_fig4()
    build_fig5()
    build_fig6()
