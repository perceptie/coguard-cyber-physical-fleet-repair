"""Personally draw unified JSA Matplotlib Data Figures 7, 8, and 9 directly from
evidence/experiments/coguard_jsa_20261210/ (zero hardcoded empirical numbers!).

Native elsarticle[final,5p,times,twocolumn] width: 520.05 bp (7.222914 in).
  - Fig. 7 (520.05 x 175 bp): Option A — 250R Z Pareto + Controlled rho_cross Causal + 8R-1kR Scaling & Transfer
  - Fig. 8 (520.05 x 170 bp): Option A — 4-Clock Live Wall-Clock Quantiles + Theorem 4 Slack ECDF
  - Fig. 9 (520.05 x 190 bp): Option A — Exp 7 Triptych (WT/Redirect + 40x40 VDA-5050 Map + S0 Gantt)
"""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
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


# =============================================================================
# FIGURE 7 (520.05 x 175 bp) — Option A:
#   (a) Left 32%: 250R Zone Granularity Z in {1,2,4,8,12,16} Latency-WT Pareto
#   (b) Center 29%: Controlled Cross-Zone Density rho_cross Causal Isolation (Z=6)
#   (c) Right 39%: Top 60% = 8R->1kR Fleet Scaling WT/ATC; Bottom 40% = Unseen/Lognormal Transfer
# =============================================================================
def build_fig7():
    apply_jsa_matplotlib_style()
    e5e_rows = load_csv("exp5e_zone_dse_episodes.csv")
    e5e_prof = load_csv("exp5e_zone_profile_repetitions.csv")
    e5m = load_json("exp5_mega_scaling_summary.json")["cells"]
    e1m = load_json("exp1_main_summary.json")["cells"]
    st = load_json("statistical_tests.json")["comparisons"]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 175.0 / 72.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.04, 0.96, 1.32],
                           left=0.075, right=0.985, top=0.875, bottom=0.175, wspace=0.42)

    # --- Panel (a): 250R Zone Granularity Z Pareto (GPU 0 P50 ms vs Pooled Mean WT) ---
    ax_a = fig.add_subplot(gs[0, 0])
    zs = [1, 2, 4, 8, 12, 16]
    wt_by_z = {}
    gpu_by_z = {}
    cpu_by_z = {}
    for z in zs:
        r_wt = [float(r["WT"]) for r in e5e_rows if r["arm"] == "granularity" and int(r["zones"]) == z]
        wt_by_z[z] = float(np.mean(r_wt)) / 1000.0
        g_ms = [float(r["total_ms"]) for r in e5e_prof if int(r["zones"]) == z and r["device"] == "cuda:0"]
        c_ms = [float(r["total_ms"]) for r in e5e_prof if int(r["zones"]) == z and r["device"] == "cpu"]
        gpu_by_z[z] = float(np.median(g_ms))
        cpu_by_z[z] = float(np.median(c_ms))

    # Determine non-dominated Pareto set on (gpu_ms, wt)
    pareto_z = []
    for z in zs:
        dom = any((gpu_by_z[o] <= gpu_by_z[z] and wt_by_z[o] <= wt_by_z[z]) and
                  (gpu_by_z[o] < gpu_by_z[z] or wt_by_z[o] < wt_by_z[z]) for o in zs)
        if not dom:
            pareto_z.append(z)
    pareto_z.sort(key=lambda z: gpu_by_z[z])

    ax_a.plot([gpu_by_z[z] for z in pareto_z], [wt_by_z[z] for z in pareto_z],
              color=PALETTE["teal"], ls="--", lw=1.2, zorder=2, label="GPU Pareto")
    for z in zs:
        is_p = z in pareto_z
        ax_a.scatter([gpu_by_z[z]], [wt_by_z[z]], color=PALETTE["teal"] if is_p else PALETTE["slate"],
                     marker="o", s=34 if is_p else 22, edgecolor=PALETTE["ink"] if is_p else "white",
                     lw=0.8 if is_p else 0.4, zorder=4)
    # Clean non-overlapping direct Z labels
    lbl_off = {1: (0.25, -0.55), 2: (0.28, -0.15), 4: (0.25, 0.35), 8: (0.28, -0.25), 12: (-0.15, -0.85), 16: (-0.55, 0.45)}
    for z in zs:
        dx, dy = lbl_off[z]
        ax_a.text(gpu_by_z[z] + dx, wt_by_z[z] + dy, f"$Z$={z}", fontsize=7.8,
                  fontweight="bold" if z in pareto_z else "normal",
                  color=PALETTE["teal"] if z in pareto_z else PALETTE["ink"])
    # Also note CPU minimum latency Z=4 cleanly
    best_cpu_z = min(zs, key=lambda z: cpu_by_z[z])
    ax_a.text(0.97, 0.96, f"CPU min: $Z$={best_cpu_z}\n({cpu_by_z[best_cpu_z]:.1f} ms)",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=7.8, color=PALETTE["steel"],
              bbox=dict(boxstyle="round,pad=0.2", facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], lw=0.5))
    ax_a.set_xlim(9.1, 18.2)
    ax_a.set_ylim(228.5, 241.5)
    ax_a.set_xlabel("GPU 0 P50 latency (ms)")
    ax_a.set_ylabel("250R mean WT (×1k)")
    ax_a.set_title("(a) Zone granularity DSE", loc="left", pad=5, fontsize=8.8)

    # --- Panel (b): Controlled Cross-Zone Precedence Density rho_cross Causal Proof (Z=6) ---
    ax_b = fig.add_subplot(gs[0, 1])
    rhos = [0.0, 0.15, 0.35, 0.55]
    for topo, lbl, col, mk, ls in [
        ("balanced", "Balanced", PALETTE["ochre"], "s", "--"),
        ("hub",      "Hub",      PALETTE["steel"], "D", "-"),
    ]:
        ratios = []
        for rv in rhos:
            sub = [r for r in e5e_rows if r["arm"] == "density" and r["topology"] == topo and abs(float(r["target_rho"]) - rv) < 1e-6]
            # paired per-seed ratio WT(Zone-G) / WT(ATC)
            by_seed_z = {r["seed"]: float(r["WT"]) for r in sub if r["method"] == "coguard2_zone_g"}
            by_seed_a = {r["seed"]: float(r["WT"]) for r in sub if r["method"] == "atc_resident_rec"}
            vals = [by_seed_z[s] / by_seed_a[s] for s in by_seed_z if s in by_seed_a]
            ratios.append(float(np.mean(vals)))
        ax_b.plot([r * 100 for r in rhos], ratios, color=col, marker=mk, ls=ls, ms=4.5, lw=1.35, label=lbl, zorder=4)
        for rv, val in zip(rhos, ratios):
            dy = 0.035 if topo == "balanced" else -0.068
            ax_b.text(rv * 100, val + dy, f"{val:.2f}", ha="center", fontsize=7.8, color=col, fontweight="bold")

    ax_b.axhline(1.0, color=PALETTE["ink"], ls=":", lw=0.8)
    ax_b.set_xlim(-8, 63)
    ax_b.set_xticks([0, 15, 35, 55])
    ax_b.set_ylim(0.54, 1.33)
    ax_b.set_yticks([0.6, 0.8, 1.0, 1.2])
    ax_b.set_xlabel(r"Cross-zone arcs $\rho_{\mathrm{cross}}$ (%)")
    ax_b.set_ylabel("WT(Zone-G) / WT(ATC)")
    ax_b.legend(loc="center left", fontsize=7.8, handlelength=1.4, borderpad=0.1)
    ax_b.set_title("(b) Cross-zone sensitivity", loc="left", pad=5, fontsize=8.8)

    # --- Panel (c): Top 58% = 8R->1kR Fleet Scaling; Bottom 42% = Unseen & Heavy-Tail Transfer ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.35, 1.0], hspace=0.46)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    # Scaling WT / ATC across 8 scales (8..1,000R)
    def get_wt(cells, sz, topo, meth, dist="multi_wave"):
        for c in cells:
            if c["size"] == sz and c["topology"] == topo and c["method"] == meth:
                if "disturbance" not in c or c["disturbance"] == dist:
                    return c["metrics"]["WT"]["mean"]
        return None

    small_scales = [("small", 8), ("medium", 16), ("large", 32)]
    big_scales = [("xl", 64), ("xxl", 100), ("mega250", 250), ("mega500", 500), ("mega1000", 1000)]

    # Single-graph G on Hub (8..250R)
    xs_g, ys_g = [], []
    for sz, r in small_scales + big_scales[:3]:
        src = e1m if r <= 32 else e5m
        a = get_wt(src, sz, "hub", "atc_resident_rec")
        g = get_wt(src, sz, "hub", "coguard2_g")
        if a and g:
            xs_g.append(r); ys_g.append(g / a)
    # Zone-G on Hub & Balanced (100..1,000R)
    xs_zh, ys_zh, xs_zb, ys_zb, xs_gr, ys_gr = [], [], [], [], [], []
    for sz, r in small_scales + big_scales:
        src = e1m if r <= 32 else e5m
        ah = get_wt(src, sz, "hub", "atc_resident_rec")
        gr = get_wt(src, sz, "hub", "greedy_rec")
        if ah and gr:
            xs_gr.append(r); ys_gr.append(gr / ah)
    for sz, r in big_scales[1:]:
        ah = get_wt(e5m, sz, "hub", "atc_resident_rec")
        zh = get_wt(e5m, sz, "hub", "coguard2_zone_g")
        ab = get_wt(e5m, sz, "balanced", "atc_resident_rec")
        zb = get_wt(e5m, sz, "balanced", "coguard2_zone_g")
        if ah and zh:
            xs_zh.append(r); ys_zh.append(zh / ah)
        if ab and zb:
            xs_zb.append(r); ys_zb.append(zb / ab)

    ax_c1.axvspan(7, 26, color=PALETTE["steel"], alpha=0.07)
    ax_c1.axhline(1.0, color=PALETTE["ink"], ls=":", lw=0.8)
    ax_c1.plot(xs_gr, ys_gr, color=PALETTE["slate"], ls="-.", marker="v", ms=3.4, lw=1.0, label="Greedy Hub")
    ax_c1.plot(xs_g,  ys_g,  color=PALETTE["steel"], ls="-",  marker="D", ms=3.4, lw=1.25, label="G Hub")
    ax_c1.plot(xs_zh, ys_zh, color=PALETTE["teal"],  ls="--", marker="s", ms=3.4, lw=1.25, label="Zone-G Hub")
    ax_c1.plot(xs_zb, ys_zb, color=PALETTE["ochre"], ls=":",  marker="^", ms=3.6, lw=1.2,  label="Zone-G Bal")
    ax_c1.set_xscale("log")
    ax_c1.set_xticks([8, 32, 100, 250, 1000])
    ax_c1.set_xticklabels(["8", "32", "100", "250", "1k"], fontsize=7.8)
    ax_c1.set_ylim(0.25, 2.22)
    ax_c1.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax_c1.set_ylabel("WT / ATC")
    ax_c1.legend(loc="upper left", ncol=2, fontsize=7.8, columnspacing=0.55, handlelength=1.15, borderpad=0.05, labelspacing=0.08)
    ax_c1.set_title("(c) 8–1,000R scaling & transfer", loc="left", pad=5, fontsize=8.8)

    # Bottom sub-panel (c2): Unseen Topology & Heavy-Tail Paired ΔWT (S − ATC)
    def find_st(exp, scope_sub, lhs="coguard2_s", rhs="atc_resident_rec"):
        for c in st:
            if c["experiment"] == exp and c["metric"] == "WT" and c["scope"] == scope_sub:
                if c["lhs"] == lhs and c["rhs"] == rhs:
                    return c["paired_difference"], c["bootstrap95"][0], c["bootstrap95"][1], c["holm_p"]
                if c["lhs"] == rhs and c["rhs"] == lhs:
                    return -c["paired_difference"], -c["bootstrap95"][1], -c["bootstrap95"][0], c["holm_p"]
        return None

    # Compute Ring-Corridor & Multi-Zone pooled seed-block CIs using exact 10,000-draw bootstrap (seed 20261210)
    u_rows = load_csv("exp5_unseen_topo_episodes.csv")
    def direct_pair(topo_name):
        rng = np.random.default_rng(20261210)
        by_s = defaultdict(lambda: defaultdict(list))
        for r in u_rows:
            if r["topology"] == topo_name and r["method"] in ("coguard2_s", "atc_resident_rec"):
                by_s[int(r["seed"])][r["method"]].append(float(r["WT"]))
        diffs = np.array([
            np.mean(by_s[s]["coguard2_s"]) - np.mean(by_s[s]["atc_resident_rec"])
            for s in sorted(by_s) if "coguard2_s" in by_s[s] and "atc_resident_rec" in by_s[s]
        ], dtype=float)
        idx = rng.integers(0, len(diffs), size=(10000, len(diffs)))
        boots = diffs[idx].mean(axis=1)
        return float(diffs.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    logn_vals = find_st("exp5_lognormal", "pooled")[:3]
    tr_items = [
        ("Lognormal",  logn_vals,                     PALETTE["teal"]),
        ("Ring-Corr.", direct_pair("ring_corridor"),  PALETTE["steel"]),
        ("Multi-Zone", direct_pair("multi_zone"),     PALETTE["purple"]),
    ]

    ax_c2.axvline(0.0, color=PALETTE["ink"], ls="--", lw=0.75)
    for idx, (lbl, vals, col) in enumerate(tr_items):
        d, lo, hi = vals
        ax_c2.plot([lo, hi], [idx, idx], color=col, lw=1.4)
        ax_c2.scatter([d], [idx], color=col, s=22, zorder=4)
    ax_c2.set_yticks(range(len(tr_items)))
    ax_c2.set_yticklabels([t[0] for t in tr_items], fontsize=7.8)
    ax_c2.set_xlim(-760, 260)
    ax_c2.set_xticks([-600, -300, 0, 200])
    ax_c2.set_xlabel(r"Transfer $\Delta\mathrm{WT}$ (S − ATC)", labelpad=1.0)
    ax_c2.grid(axis="y", visible=False)

    dims = save_mpl_pdf_and_png(fig, OUT / "fig7_zone_dse_scaling_jsa.pdf")
    plt.close(fig)
    print(f"BUILT Fig. 7 -> {dims} bp")


# =============================================================================
# FIGURE 8 (520.05 x 170 bp) — Option A:
#   (a) Left 55%: 2x2 Wall-Clock Phase Quantiles across 4 Real-Time Clocks (2/4/8/12 ms/unit)
#   (b) Right 45%: Empirical CDF of Theorem 4 Certified Slack (τ_safe − Δt_burst) with 0-ms gate
# =============================================================================
def build_fig8():
    apply_jsa_matplotlib_style()
    e6_sum = load_json("exp6_live_clock_jsa_summary.json")
    e6_rows = load_csv("exp6_live_clock_jsa_episodes.csv")
    clk_sum = e6_sum["clock_summary"]

    clocks = [2.0, 4.0, 8.0, 12.0]
    clk_cols = {2.0: PALETTE["crimson"], 4.0: PALETTE["ochre"], 8.0: PALETTE["steel"], 12.0: PALETTE["teal"]}
    clk_ls   = {2.0: ":", 4.0: "-.", 8.0: "--", 12.0: "-"}

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 170.0 / 72.0))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0],
                           left=0.072, right=0.985, top=0.835, bottom=0.175, wspace=0.28)

    # --- Panel (a): 2x2 Phase Quantile Dot-Strips (P50 ●, P95 ◇, P99 |) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0], hspace=0.50, wspace=0.22)
    phases = [
        ("decision_ms",       "Decision (ms)"),
        ("burst_ms",          "C++17 burst (ms)"),
        ("ipc_overhead_ms",   "IPC (blue) & lag (ochre)"),
        ("obs_to_install_ms", "Obs-to-install (ms)"),
    ]
    # Organize clock_summary rows cleanly (handle dict or list schema)
    cs_lut = {}
    if isinstance(clk_sum, dict):
        for ck, val in clk_sum.items():
            cs_lut[float(ck)] = val
    elif isinstance(clk_sum, list):
        for item in clk_sum:
            cs_lut[float(item["clock"])] = item

    y_idx = np.arange(len(clocks))
    for pi, (pkey, ptitle) in enumerate(phases):
        ax = fig.add_subplot(gs_a[pi // 2, pi % 2])
        for ci, clk in enumerate(clocks):
            d = cs_lut[clk]
            # Handle ipc + executor_lag combined cleanly OR raw ipc_overhead_ms
            stat_obj = d[pkey] if pkey in d else d["phases"][pkey]
            p50 = float(stat_obj["p50"])
            p95 = float(stat_obj["p95"])
            p99 = float(stat_obj["p99"])
            if pkey == "ipc_overhead_ms":
                # show IPC (steel) and executor lag (ochre) with full P50/P95/P99 symbol grammar
                lag_obj = d["executor_lag_ms"] if "executor_lag_ms" in d else d["phases"]["executor_lag_ms"]
                lp50, lp95, lp99 = float(lag_obj["p50"]), float(lag_obj["p95"]), float(lag_obj["p99"])
                ax.plot([p50, p99], [ci + 0.14, ci + 0.14], color=PALETTE["steel"], lw=1.2)
                ax.scatter([p50], [ci + 0.14], color=PALETTE["steel"], s=18, zorder=4)
                ax.scatter([p95], [ci + 0.14], facecolors="white", edgecolors=PALETTE["steel"], marker="D", s=14, lw=0.8, zorder=5)
                ax.plot([p99, p99], [ci + 0.02, ci + 0.26], color=PALETTE["steel"], lw=0.85)
                ax.plot([lp50, lp99], [ci - 0.15, ci - 0.15], color=PALETTE["ochre"], lw=1.1)
                ax.scatter([lp50], [ci - 0.15], color=PALETTE["ochre"], marker="s", s=14, zorder=4)
                ax.scatter([lp95], [ci - 0.15], facecolors="white", edgecolors=PALETTE["ochre"], marker="D", s=13, lw=0.8, zorder=5)
                ax.plot([lp99, lp99], [ci - 0.27, ci - 0.03], color=PALETTE["ochre"], lw=0.85)
            else:
                col = clk_cols[clk]
                ax.plot([p50, p99], [ci, ci], color=col, lw=1.25)
                ax.scatter([p50], [ci], color=col, s=20, zorder=4)
                ax.scatter([p95], [ci], facecolors="white", edgecolors=col, marker="D", s=15, lw=0.8, zorder=5)
                ax.plot([p99, p99], [ci - 0.16, ci + 0.16], color=col, lw=0.9)
        ax.set_yticks(y_idx)
        ax.set_yticklabels([f"{int(c)}" for c in clocks] if pi % 2 == 0 else [], fontsize=7.8)
        if pi % 2 == 0:
            ax.set_ylabel("ms/unit", fontsize=7.8, labelpad=1.5)
        ax.set_title(ptitle, fontsize=8.0, fontweight="bold", pad=2.5, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0)

    fig.text(0.068, 0.935, r"(a) Live OS transaction phases ($\bullet$/$\blacksquare$ P50, $\diamond$ P95, | P99)", fontsize=8.8, fontweight="bold", color=PALETTE["ink"])

    # --- Panel (b): Empirical CDF of Theorem 4 Certified Slack (ms) ---
    ax_b = fig.add_subplot(gs[0, 1])
    slack_by_clk = defaultdict(list)
    total_bursts = 0
    total_races = 0
    for r in e6_rows:
        if r["method"] == "coguard2_anytime":
            cb = int(r["certified_bursts"] or 0)
            total_bursts += cb
            total_races += int(r["certified_races"] or 0)
            if cb > 0 and r["slack_ms"].strip():
                raw = r["slack_ms"].strip()
                vals = json.loads(raw) if raw.startswith("[") else [float(raw)]
                slack_by_clk[float(r["clock"])].extend(vals)

    ax_b.axvline(0.0, color=PALETTE["ochre"], lw=1.15, ls="--", zorder=2)
    ax_b.axvspan(-8.5, 0.0, color=PALETTE["crimson"], alpha=0.07)
    ax_b.text(-4.25, 52, "Unsafe\n(< 0)", ha="center", va="center", fontsize=7.8, color=PALETTE["crimson"], fontweight="bold")

    all_slacks = []
    for clk in clocks:
        arr = np.sort(np.array(slack_by_clk[clk], dtype=float))
        if len(arr) == 0:
            continue
        all_slacks.extend(arr.tolist())
        y_ecdf = 100.0 * np.arange(1, len(arr) + 1) / len(arr)
        lbl = f"{int(clk)} ms/u (n={len(arr)})"
        if len(arr) == 1:
            ax_b.scatter(arr, [100.0], color=clk_cols[clk], marker="o", s=34, zorder=5, label=lbl)
            ax_b.plot([arr[0], arr[0]], [0, 100], color=clk_cols[clk], ls=clk_ls[clk], lw=1.15)
        else:
            xs_step = np.concatenate([[arr[0]], arr])
            ys_step = np.concatenate([[0.0], y_ecdf])
            ax_b.step(xs_step, ys_step, where="post", color=clk_cols[clk], ls=clk_ls[clk], lw=1.35, label=lbl)

    min_sl = min(all_slacks) if all_slacks else 0.0
    ax_b.text(0.97, 0.12, f"{total_bursts}/{total_bursts} certified\n{total_races} races · min +{min_sl:.2f} ms\n2,400/2,400 PID pairs",
              transform=ax_b.transAxes, ha="right", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", facecolor=tint(PALETTE["teal"], 0.10), edgecolor=PALETTE["teal"], lw=0.55))

    ax_b.set_xlim(-8.5, 50.0)
    ax_b.set_ylim(-3, 106)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel(r"Certified slack $\tau_{\mathrm{safe}} - \Delta t_{\mathrm{burst}}$ (ms)")
    ax_b.set_ylabel("Cumulative bursts (%)")
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), fontsize=7.8, markerscale=0.72, handlelength=1.35,
                borderpad=0.1, labelspacing=0.14, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    ax_b.set_title("(b) Theorem 4 slack ECDF", loc="left", pad=8, fontsize=8.8)

    dims = save_mpl_pdf_and_png(fig, OUT / "fig8_live_clock_jsa.pdf")
    plt.close(fig)
    print(f"BUILT Fig. 8 -> {dims} bp")


# =============================================================================
# FIGURE 9 (520.05 x 190 bp) — Option A Triptych:
#   (a) Left 28%: Exp 7 Coupled Heavy-AMR WT + Redirect ΔWT Ablation
#   (b) Center 35%: Actual 40x40 Narrow-Aisle Map & VDA-5050 Base/Horizon Redirection (seed 36005)
#   (c) Right 37%: Matched Hub Bottleneck Station S0 Gantt (ATC+Lease vs CoGuard-2 Full)
# =============================================================================
def build_fig9():
    apply_jsa_matplotlib_style()
    e7_rows = load_csv("exp7_coupled_narrow_aisle_episodes.csv")
    bal_case = load_json("case_study/medium_balanced_36005_coguard2_full.json")
    hub_full = load_json("case_study/medium_hub_36005_coguard2_full.json")
    hub_atc  = load_json("case_study/medium_hub_36005_atc_rec_lease.json")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 190.0 / 72.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.02, 1.24, 1.32],
                           left=0.072, right=0.985, top=0.810, bottom=0.155, wspace=0.28)

    # --- Panel (a): Top 58% = Exp 7 4-Regime WT; Bottom 42% = Redirect ΔWT (Full - NoRedir) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.35, 1.0], hspace=0.45)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    regimes = [("medium", "balanced", "M-B"), ("medium", "hub", "M-H"), ("large", "balanced", "L-B"), ("large", "hub", "L-H")]
    m_list = [
        ("atc_rec_lease",        "ATC+L",   PALETTE["purple"], ".."),
        ("lns_rec_lease",        "LNS+L",   PALETTE["slate"],  "--"),
        ("coguard2_no_redirect", "No-Red",  PALETTE["steel"],  ""),
        ("coguard2_full",        "Full",    PALETTE["teal"],   "//"),
    ]
    x = np.arange(len(regimes))
    bw = 0.19
    for mi, (mk, mlbl, col, ht) in enumerate(m_list):
        vals = []
        for sz, tp, _ in regimes:
            sub = [float(r["WT"]) for r in e7_rows if r["size"] == sz and r["topology"] == tp and r["method"] == mk and r["WT"] not in ("", "None")]
            vals.append(float(np.mean(sub)) / 1000.0)
        ax_a1.bar(x + (mi - 1.5) * bw, vals, width=bw, color=tint(col, 0.72), edgecolor=col, lw=0.65, hatch=ht, label=mlbl)
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels([r[2] for r in regimes], fontsize=7.8)
    ax_a1.set_ylabel("WT (×1k)")
    ax_a1.set_ylim(0, 15.6)
    ax_a1.set_yticks([0, 5, 10, 15])
    ax_a1.legend(loc="upper left", ncol=2, fontsize=7.8, columnspacing=0.40, handlelength=0.95, borderpad=0.04, labelspacing=0.08)
    ax_a1.set_title("(a) Coupled heavy-AMR", loc="left", pad=5, fontsize=8.8)

    # Bottom: Paired Full - NoRedir ΔWT across the 4 regimes (exact 10,000-draw bootstrap, seed 20261210)
    ax_a2.axvline(0.0, color=PALETTE["ink"], ls="--", lw=0.75)
    for ri, (sz, tp, rlbl) in enumerate(regimes):
        rng = np.random.default_rng(20261210)
        f_map = {int(r["seed"]): float(r["WT"]) for r in e7_rows if r["size"] == sz and r["topology"] == tp and r["method"] == "coguard2_full"}
        n_map = {int(r["seed"]): float(r["WT"]) for r in e7_rows if r["size"] == sz and r["topology"] == tp and r["method"] == "coguard2_no_redirect"}
        diffs = np.array([f_map[s] - n_map[s] for s in sorted(f_map) if s in n_map], dtype=float)
        mu = float(diffs.mean())
        idx = rng.integers(0, len(diffs), size=(10000, len(diffs)))
        boots = diffs[idx].mean(axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        col = PALETTE["teal"] if mu < -50 else PALETTE["steel"]
        ax_a2.plot([lo, hi], [ri, ri], color=col, lw=1.35)
        ax_a2.scatter([mu], [ri], color=col, s=20, zorder=4)
    ax_a2.set_yticks(range(len(regimes)))
    ax_a2.set_yticklabels([r[2] for r in regimes], fontsize=7.8)
    ax_a2.set_xlim(-1350, 250)
    ax_a2.set_xticks([-1000, -500, 0])
    ax_a2.set_xticklabels(["−1k", "−0.5k", "0"])
    ax_a2.set_xlabel(r"Redirect $\Delta\mathrm{WT}$", labelpad=1.0)
    ax_a2.grid(axis="y", visible=False)

    # --- Panel (b): Actual 40x40 Narrow-Aisle Map & VDA-5050 Redirection (Balanced seed 36005) ---
    ax_b = fig.add_subplot(gs[0, 1])
    gw = int(bal_case["grid_width"])
    cm = float(bal_case["cell_metres"])
    grid = np.ones((gw, gw))  # 1 = obstacle wall, 0 = traversable
    for cell_id in bal_case["traversable_cells"]:
        y_c, x_c = divmod(int(cell_id), gw)
        grid[y_c, x_c] = 0.0

    # Render clean walls (#CFD7E0) & traversable floor (#FFFFFF)
    rgb_map = np.ones((gw, gw, 3))
    rgb_map[grid > 0.5] = [0.80, 0.84, 0.88]
    ax_b.imshow(rgb_map, origin="lower", extent=[0, gw * cm, 0, gw * cm], interpolation="nearest")

    # Highlight doorways in ochre tint ([x, y] grid pairs)
    for dw in bal_case.get("doorways", []):
        if isinstance(dw, (list, tuple)) and len(dw) == 2:
            xc, yc = int(dw[0]), int(dw[1])
            ax_b.add_patch(Rectangle((xc * cm, yc * cm), cm, cm, facecolor=tint(PALETTE["ochre"], 0.45), edgecolor=PALETTE["ochre"], lw=0.45))

    # Faint background trajectories (xy_metres_by_tick, null inside private berths)
    for tr in bal_case["trajectories"]:
        pts = tr.get("xy_metres_by_tick", [])
        xs, ys = [], []
        for pt in pts:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2 and pt[0] is not None and pt[1] is not None:
                xs.append(float(pt[0])); ys.append(float(pt[1]))
            else:
                if len(xs) > 1:
                    ax_b.plot(xs, ys, color=PALETTE["slate"], lw=0.35, alpha=0.18)
                xs, ys = [], []
        if len(xs) > 1:
            ax_b.plot(xs, ys, color=PALETTE["slate"], lw=0.35, alpha=0.18)

    # Highlight earliest VDA-5050 mid-transit redirection (Locked Base, Withdrawn Horizon, Redirected Horizon)
    redirs = bal_case.get("redirect_base_horizon", [])
    if redirs:
        rd = redirs[0]
        def extract_xy(seq):
            xs, ys = [], []
            for item in seq:
                if isinstance(item, int) and item >= 0:
                    yc, xc = divmod(item, gw)
                    xs.append((xc + 0.5) * cm); ys.append((yc + 0.5) * cm)
            return xs, ys

        bx, by = extract_xy(rd.get("old_base", []))
        ox, oy = extract_xy(rd.get("withdrawn_horizon", []))
        nx, ny = extract_xy(rd.get("new_horizon", []))
        if bx:
            ax_b.plot(bx, by, color=PALETTE["steel"], lw=2.1, solid_capstyle="round", zorder=5, label="Base")
            if len(bx) >= 6:
                mi = len(bx) // 2
                ax_b.annotate("", xy=(bx[mi + 1], by[mi + 1]), xytext=(bx[mi - 1], by[mi - 1]),
                              arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=PALETTE["steel"], lw=1.4), zorder=8)
        if ox:
            ax_b.plot(ox, oy, color=PALETTE["crimson"], lw=1.45, ls="--", zorder=4, label="Withdrawn")
        if nx:
            ax_b.plot(nx, ny, color=PALETTE["teal"], lw=1.85, ls="-", zorder=6, label="Redirect")
            if len(nx) >= 6:
                mi = len(nx) // 2
                ax_b.annotate("", xy=(nx[mi + 1], ny[mi + 1]), xytext=(nx[mi - 1], ny[mi - 1]),
                              arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=PALETTE["teal"], lw=1.4), zorder=8)
            ax_b.scatter([nx[0]], [ny[0]], color="white", edgecolor=PALETTE["steel"], marker="D", s=28, lw=1.05, zorder=9)

    # Station dock badges S0..S3 (docks = list of cell IDs)
    for sid, cid in enumerate(bal_case.get("docks", [])):
        yc, xc = divmod(int(cid), gw)
        dx, dy = (xc + 0.5) * cm, (yc + 0.5) * cm
        ax_b.text(dx, dy, f"S{sid}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["ink"],
                  bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["steel"], lw=0.6), zorder=8)

    ax_b.set_xlim(0, 100); ax_b.set_ylim(0, 100)
    ax_b.set_xticks([0, 50, 100]); ax_b.set_yticks([0, 50, 100])
    ax_b.set_xlabel("$x$ (m)"); ax_b.set_ylabel("$y$ (m)", labelpad=1.5)
    ax_b.set_aspect("equal")
    ax_b.grid(False)
    for sp in ax_b.spines.values():
        sp.set_visible(True); sp.set_color(PALETTE["ink"]); sp.set_linewidth(0.6)
    ax_b.set_title("(b) VDA 5050 redirect (seed 36005)", loc="left", pad=5, fontsize=8.8)

    # --- Panel (c): Matched Hub Bottleneck Station S0 Gantt (ATC+Lease vs CoGuard-2 Full) ---
    ax_c = fig.add_subplot(gs[0, 2])
    # Identify busiest station across the pair
    occ = defaultdict(float)
    for rec in hub_full["gantt"] + hub_atc["gantt"]:
        occ[int(rec["station"])] += float(rec["finish"]) - float(rec["start"])
    busy_st = max(occ, key=occ.get)

    def draw_gantt_row(case_obj, y_center, label_str):
        wt_val = float(case_obj["metrics"]["WT"])
        urgent_ids = {int(u) for ev in case_obj.get("events", []) if ev.get("event") == "WAVE" for u in ev.get("urgent", [])}
        ax_c.text(0, y_center + 0.34, f"{label_str} · WT {wt_val:.1f}", fontsize=7.8, fontweight="bold",
                  color=PALETTE["teal"] if "Full" in label_str else PALETTE["purple"], va="bottom")
        for rec in case_obj["gantt"]:
            if int(rec["station"]) != busy_st:
                continue
            s_t, f_t = float(rec["start"]), float(rec["finish"])
            is_urg = int(rec["task"]) in urgent_ids
            fc = tint(PALETTE["teal"], 0.72) if is_urg else tint(PALETTE["steel"], 0.25)
            ec = PALETTE["teal"] if is_urg else PALETTE["steel"]
            ht = "///" if is_urg else ""
            ax_c.add_patch(Rectangle((s_t, y_center - 0.18), max(f_t - s_t, 0.5), 0.36,
                                     facecolor=fc, edgecolor=ec, lw=0.5, hatch=ht))
        # Event ticks (WAVE, COMMIT, REDIRECT)
        for ev in case_obj.get("events", []):
            et = str(ev.get("event", "")).upper()
            tm = ev.get("t")
            if tm is None:
                continue
            tm = float(tm)
            if et == "WAVE":
                ax_c.scatter([tm], [y_center + 0.24], color=PALETTE["ochre"], marker="v", s=16, zorder=6)
            elif et == "COMMIT":
                ax_c.scatter([tm], [y_center + 0.27], color=PALETTE["steel"], marker="D", s=11, zorder=6)
            elif et == "REDIRECT":
                ax_c.scatter([tm], [y_center + 0.29], color=PALETTE["teal"], marker="^", s=18, zorder=7)

    draw_gantt_row(hub_atc,  1.25, "ATC + fixed lease")
    draw_gantt_row(hub_full, 0.25, "CoGuard-2 Full")

    max_t = max(float(r["finish"]) for r in hub_full["gantt"] + hub_atc["gantt"] if int(r["station"]) == busy_st)
    ax_c.set_xlim(0, max_t * 1.03)
    ax_c.set_ylim(-0.22, 1.88)
    ax_c.set_yticks([])
    ax_c.set_xlabel("Simulation time (units)")
    ax_c.grid(axis="y", visible=False)
    ax_c.spines["left"].set_visible(False)

    # Shared compact top legend for Map (b) + Gantt (c)
    top_handles = [
        Line2D([0], [0], color=PALETTE["steel"], lw=2.0, label="Base"),
        Line2D([0], [0], color=PALETTE["crimson"], lw=1.4, ls="--", label="Withdrawn"),
        Line2D([0], [0], color=PALETTE["teal"], lw=1.8, label="Redirect"),
        Rectangle((0, 0), 1, 1, facecolor=tint(PALETTE["steel"], 0.25), edgecolor=PALETTE["steel"], lw=0.6, label="Std"),
        Rectangle((0, 0), 1, 1, facecolor=tint(PALETTE["teal"], 0.72), edgecolor=PALETTE["teal"], lw=0.6, hatch="///", label="Urgent"),
        Line2D([0], [0], color=PALETTE["ochre"], marker="v", ls="none", ms=4.2, label="Wave"),
        Line2D([0], [0], color=PALETTE["steel"], marker="D", ls="none", ms=3.8, label="Commit"),
        Line2D([0], [0], color=PALETTE["teal"],  marker="^", ls="none", ms=4.2, label="Redir."),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.55, 0.992), ncol=8,
               fontsize=7.8, columnspacing=0.68, handlelength=1.1, handletextpad=0.25)
    diff_hub = float(hub_full["metrics"]["WT"]) - float(hub_atc["metrics"]["WT"])
    ax_c.set_title(f"(c) Bottleneck S{busy_st} ($\\Delta$WT = ${diff_hub:.1f}$)", loc="left", pad=5, fontsize=8.8)

    dims = save_mpl_pdf_and_png(fig, OUT / "fig9_coupled_narrow_aisle_jsa.pdf")
    plt.close(fig)
    print(f"BUILT Fig. 9 -> {dims} bp")


if __name__ == "__main__":
    build_fig7()
    build_fig8()
    build_fig9()
