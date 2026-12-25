"""Draw the statistical figures from the release archive. No network or fitted models."""

import gzip
import json
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from coguard_jsa_style import DOUBLE_COL_IN, PALETTE, TEXT_FAMILY
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# Use the same open fonts as the PowerPoint files, including when the fonts
# ship inside LibreOffice and have not been installed system-wide.
if os.getenv("COGUARD_FONTS"):
    fonts = Path(os.environ["COGUARD_FONTS"])
    for font in fonts.glob("LiberationSerif-*.ttf"):
        mpl.font_manager.fontManager.addfont(font)

OUT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("COGUARD_DATA", OUT.parents[1] / "data"))
if not DATA.is_dir():
    raise FileNotFoundError("Point COGUARD_DATA at the directory of frozen CSVs.")
A, P = PALETTE["ochre"], PALETTE["purple"]
INK, B, G, R, S, L = [PALETTE[k] for k in ("ink", "steel", "teal", "crimson", "slate", "border")]
mpl.rcParams.update(
    {
        "font.family": next(
            k
            for k in [TEXT_FAMILY, "Times New Roman", "DejaVu Serif"]
            if k in {t.name for t in mpl.font_manager.fontManager.ttflist}
        ),
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "legend.fontsize": 8.45,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "hatch.linewidth": 0.45,
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "axes.edgecolor": S,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelpad": 3,
        "legend.frameon": False,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.4,
        "lines.markersize": 4,
        "lines.linewidth": 1.15,
    }
)


def rows(prefix):
    return pd.read_csv(next(DATA.glob("exp" + prefix + "*_episodes.csv")), low_memory=False)


def statistics():
    file = DATA / "statistical_tests.json.gz"
    with gzip.open(file) if file.exists() else (DATA / "statistical_tests.json").open("rb") as f:
        return [c for c in json.load(f)["comparisons"] if c["metric"] == "WT"]


def contrast(stats, exp, left, right, scope=None):
    def match(s):
        return (
            s == "pooled"
            if scope is None
            else isinstance(s, dict) and all(s[k] == v for k, v in scope.items())
        )

    (c,) = [
        c
        for c in stats
        if c["experiment"] == exp and {c["lhs"], c["rhs"]} == {left, right} and match(c["scope"])
    ]
    sign = 1 if left == c["lhs"] else -1
    return (sign * c["paired_difference"], *sorted(sign * np.array(c["bootstrap95"])))


def chart(height=165):
    return plt.figure(figsize=(DOUBLE_COL_IN, height / 72))


def panel(f, x, text):
    f.text(x, 0.975, text, fontsize=10, fontweight="bold", ha="left", va="top")


def axis(f, x, w, y=0.22, h=0.58):
    ax = f.add_axes([x, y, w, h])
    ax.grid(axis="y", color=L, lw=0.5)
    return ax


def save(f, name):
    f.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    f.savefig(OUT / (name + ".png"), dpi=300)
    plt.close(f)


def forest(ax, y, triple, color, marker="o"):
    val, lo, hi = triple
    ax.errorbar(
        val,
        y,
        xerr=[[val - lo], [hi - val]],
        fmt=marker,
        c=color,
        ms=4.4,
        capsize=2.2,
        elinewidth=1.12,
        markeredgewidth=0.7,
        zorder=4,
    )


def trend(ax, x, y, c, mark, lab, dashed=False, openmark=False):
    ax.plot(
        x,
        y,
        marker=mark,
        color=c,
        ls="--" if dashed else "-",
        label=lab,
        markerfacecolor="white" if openmark else c,
        clip_on=False,
    )


def key(f, x, y, handles, labels, ncol=2, span=1.25, gap=1.2):
    f.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(x, y),
        ncol=ncol,
        borderaxespad=0,
        borderpad=0,
        handlelength=span,
        columnspacing=gap,
        labelspacing=0.17,
    )


def sample(col, marker, ls="-", openmark=False):
    return Line2D([], [], color=col, marker=marker, ls=ls, mfc="white" if openmark else col)


def admission():
    f = chart(144)
    panel(f, 0.004, "a   First start among edited jobs")
    panel(f, 0.438, "b   Mean hold cost")
    panel(f, 0.66, "c   Validation by seed")
    ledger = pd.read_csv(DATA.parent / "supplementary/start_audit.csv")
    policies = ["always_guard", "coguard2_g"]
    counts = ledger.groupby(["method", "outcome"]).size().unstack().loc[policies]
    rt = rows("3_abl").groupby("method").RT_total.mean().loc[policies]
    assert counts.sum().sum() == 1216
    ax = axis(f, 0.119, 0.287, 0.25, 0.465)
    ax.set(
        xlim=(0, 605),
        ylim=(1.48, -0.48),
        yticks=[0, 1],
        yticklabels=["Always-Guard", "G"],
        xticks=[0, 200, 400, 600],
        xlabel="Successful commits",
    )
    bx = axis(f, 0.446, 0.156, 0.25, 0.465)
    for a in (ax, bx):
        a.grid(False)
        a.grid(axis="x", color=L, lw=0.48)
    colors = [B, "#FFE2AB", G]
    legend = [
        Patch(facecolor=k, edgecolor="white", hatch="///" if i == 2 else None, lw=0.35)
        for i, k in enumerate(colors)
    ]
    key(f, 0.21, 0.842, legend, ["Before receipt", "After receipt", "None"], 3, 0.95, 1)
    for j, pol in enumerate(policies):
        start = 0
        for col, stat in zip(colors, ["pre_install", "pre_prepare", "intact"]):
            n = int(counts.loc[pol, stat])
            ax.barh(
                j,
                n,
                height=0.56,
                left=start,
                color=col,
                edgecolor="white",
                lw=0.5,
                hatch="///" if stat == "intact" else None,
            )
            ax.text(
                start + n / 2,
                j,
                str(n),
                color=INK if col == colors[1] else "white",
                ha="center",
                va="center",
                fontsize=8.1,
                weight="bold",
                bbox={"fc": col, "ec": "none", "pad": 0.55} if stat == "intact" else None,
            )
            start += n
        bx.barh(j, rt[pol], height=0.56, color=[B, G][j])
        bx.text(
            rt[pol] - 4, j, f"{rt[pol]:.1f}", ha="right", va="center", color="white", weight="bold"
        )
    bx.set(
        ylim=ax.get_ylim(),
        xlim=(0, 153),
        xticks=[0, 50, 100, 150],
        yticks=[],
        xlabel="Resource-time",
    )
    cx = axis(f, 0.715, 0.267, 0.25, 0.465)
    train = json.loads((DATA / "exp2_rl_curves.json").read_text())["history"]["runs"]
    for k, col, ls in zip(["42", "102", "202"], [B, G, P], ["--", "-", "-."]):
        x = np.array([r["epoch"] for r in train[k]])
        y = np.array([r["selection"] for r in train[k]])
        pos = np.argmin(y)
        cx.plot(x, y, color=col, ls=ls, label=k, lw=1.05)
        cx.plot(x[pos], y[pos], "o", mfc="white", mec=col, ms=4, zorder=3)
    cx.set(
        ylim=(0.24, 0.304),
        xlim=(-0.5, 22.7),
        xticks=[0, 5, 10, 15, 20],
        yticks=[0.24, 0.26, 0.28, 0.3],
        ylabel="Normalized WT",
        xlabel="Epoch",
    )
    key(f, 0.836, 0.842, *cx.get_legend_handles_labels(), 3, 1.5, 1)
    save(f, "fig05_admission")


def benchmark(stats):
    f = chart(166)
    panel(f, 0.004, "a   Paired WT difference")
    panel(f, 0.415, "b   Balanced")
    panel(f, 0.673, "c   Hub")
    ax = axis(f, 0.112, 0.273, 0.218, 0.542)
    ax.axvline(0, ls="--", lw=0.8, c=R)
    refs = [
        "static_d",
        "occ_retry",
        "greedy_rec",
        "atc_resident_rec",
        "direct_atomic",
        "lns_rec",
        "rollout_mpc",
    ]
    for y, ref in enumerate(refs):
        for dy, policy, col, m in [(-0.17, "coguard2_g", B, "o"), (0.17, "coguard2_s", G, "s")]:
            forest(ax, y + dy, contrast(stats, "exp1_main", policy, ref), col, m)
    ax.set(
        yticks=range(7),
        yticklabels=["Static-D", "OCC-Retry", "Greedy-Rec", "ATC", "Atomic", "LNS", "Rollout*"],
        ylim=(6.52, -0.52),
        xlabel="CoGuard − comparator",
    )
    ax.set_xticks([-4000, -3000, -2000, -1000, 0], ["−4k", "−3k", "−2k", "−1k", "0"])
    key(
        f,
        0.218,
        0.862,
        [sample(B, "o", ""), sample(G, "s", "")],
        ["CoGuard-G", "CoGuard-S"],
        span=0.75,
    )
    d = rows("2_phase")
    cmap = LinearSegmentedColormap.from_list("gain", ["#244982", "#638FC4", "#BAD4EA", "#F4F8FD"])
    for j, topo in enumerate(["balanced", "hub"]):
        ax = axis(f, 0.48 + 0.238 * j, 0.188, 0.218, 0.612)
        z = d[d.topology == topo].groupby(["w_wait", "c", "method"]).WT.mean().unstack()
        delta = (z.coguard2_s - z.atc_resident_rec).unstack()
        assert delta.shape == (5, 5) and np.isfinite(delta.values).all()
        ax.grid(False)
        edges = np.arange(6) - 0.5
        im = ax.pcolormesh(
            edges, edges, delta, cmap=cmap, vmin=-720, vmax=0, edgecolors="white", linewidth=0.55
        )
        ax.set(
            xticks=range(5), yticks=range(5), xlabel="Control delay", ylabel="Wait" if not j else ""
        )
        ax.set_xticklabels([f"{v:g}" for v in delta.columns])
        ax.set_yticklabels([f"{v:g}" for v in delta.index] if not j else [""] * 5)
        for (y, x), v in np.ndenumerate(delta.values):
            if v > 0:
                ax.add_patch(
                    Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, fc="#FDEADF", ec=R, lw=0.95)
                )
            if v > 0 or v in [delta.values.min(), delta.values.max()]:
                ax.text(
                    x,
                    y,
                    f"{v:+.0f}".replace("-", "−"),
                    ha="center",
                    va="center",
                    color="#9B311C" if v > 0 else "white" if v < -450 else INK,
                    fontsize=8.45,
                    weight="bold",
                )
    cax = f.add_axes([0.926, 0.218, 0.013, 0.612])
    cb = f.colorbar(im, cax=cax, ticks=[-720, -480, -240, 0])
    cb.outline.set_visible(False)
    # Keep the color ramp vectorized with the heatmap cells. A small overlap
    # prevents antialiasing seams in viewers that render each strip separately.
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.2)
    f.text(0.931, 0.865, "ΔWT", ha="center", fontsize=8.5)
    save(f, "fig06_schedule")


def wireless():
    f = chart(146)
    iid = rows("4_wire")
    b = rows("4b")
    ge = b[b.arm == "burst"]
    names = ["Unbounded stalls", "Commit", "Recovery", "Skew at the hub"]
    for j, x in enumerate([0.055, 0.29, 0.523, 0.809]):
        panel(f, x - 0.05, "abcd"[j] + "   " + names[j])
        a = axis(f, x, 0.167 if j < 3 else 0.173, 0.24, 0.47)
        if j == 3:
            for policy, col, mark in [
                ("coguard2_lease_adapt", P, "^"),
                ("coguard2_lease_opt", G, "o"),
            ]:
                q = b[(b.arm == "skew") & (b.method == policy)].groupby("skew")
                assert q.size().eq(30).all()
                v = q.WT.mean()
                trend(a, v.index * 100, v, col, mark, policy)
            a.set(
                xticks=[0, 4, 10, 20],
                xticklabels=["0", "4", "10", "20"],
                xlim=(-1, 21),
                yticks=[1600, 2000, 2400],
                ylim=(1450, 2500),
                xlabel="Offset bound (% of $m$)",
                ylabel="Mean WT",
            )
            continue
        policies = (
            [("naive_unbounded", R, "D")]
            if j == 0
            else [("fixed_lease_4.0m", B, "s"), ("coguard2_lease_opt", G, "o")]
        )
        for method, col, m in policies:
            for burst, df in enumerate([iid, ge]):
                q = df[df.method == method].groupby("drop")
                assert q.size().eq(60).all()
                if j == 0:
                    v = q.deadlock.mean()
                elif j == 1:
                    v = q.commit_waves.sum() / q.waves.sum()
                else:
                    v = q.recovered_waves.sum() / q.failed_waves.sum().replace(0, np.nan)
                trend(a, v.index * 100, v * 100, col, m, method, burst, burst)
        ticks = [60, 80, 100] if j == 1 else [0, 25, 50, 75, 100]
        a.set(
            xticks=[0, 5, 15, 25],
            xlabel="Mean loss (%)",
            xlim=(-1, 26),
            ylim=(54 if j == 1 else -4, 104),
            yticks=ticks,
            yticklabels=[f"{n}%" for n in ticks],
        )
    key(
        f,
        0.5,
        0.848,
        [
            sample(S, "o"),
            sample(S, "o", "--", True),
            sample(R, "D", ""),
            sample(B, "s", ""),
            sample(G, "o", ""),
            sample(P, "^", ""),
        ],
        ["Independent", "Burst", "Unbounded", "Fixed 4$m$", "Lease-Opt", "Lease-Adapt"],
        6,
        1.65,
        1.4,
    )
    save(f, "fig07_wireless")


def live():
    runs = rows("6_live")
    pts = []
    for r in runs[runs.method == "coguard2_anytime"].itertuples():
        for step in json.loads(r.bursts):
            (msg,) = [
                t
                for t in json.loads(r.transactions)
                if t["kind"] == "INSTALL"
                and (t["wave"], t["retry"]) == (step["wave"], step["retry"])
            ]
            bound = step["deadline"] * r.clock
            pts.append(
                [
                    r.clock,
                    bound - step["end"] * r.clock,
                    bound - (msg["executor_receive_ns"] - r.origin_ns) / 1e6,
                ]
            )
    xy = np.asarray(pts)
    gap = xy[:, 1] - xy[:, 2]
    assert len(pts) == 55 and np.all(xy > 0) and np.all(gap > 0)
    f = chart(155)
    for x, t in zip(
        [0.004, 0.337, 0.675], ["a   All searches", "b   Near the bound", "c   End to receipt"]
    ):
        panel(f, x, t)
    keys = [(2, P, "^"), (4, A, "D"), (8, B, "o"), (12, G, "s")]
    key(
        f,
        0.34,
        0.856,
        [sample(c, m, "", k == 8) for k, c, m in keys],
        [f"{k} ms × {int(sum(xy[:, 0] == k))}" for k, c, m in keys],
        4,
        0.82,
        1.17,
    )
    for i, (x, lim) in enumerate([(0.105, 48), (0.426, 6)]):
        ax = axis(f, x, 0.204, 0.217, 0.536)
        ax.plot([0, lim], [0, lim], ls="--", color=S, lw=0.85)
        if i == 0:
            ax.add_patch(Rectangle((0, 0), 6, 6, ec=R, fc="#FDF3EC", lw=0.8))
        for k, col, m in keys[::-1]:
            v = xy[(xy[:, 0] == k) & (xy[:, 1] <= lim)]
            ax.scatter(
                v[:, 1],
                v[:, 2],
                marker=m,
                s=[12, 22][i],
                lw=0.8 if k == 8 else 0.35,
                facecolors="none" if k == 8 else col,
                edgecolors=col if k == 8 else "white",
                zorder=4,
            )
        ax.set(
            xlim=(0, lim),
            ylim=(0, lim),
            xticks=np.linspace(0, lim, 5 if i == 0 else 4),
            yticks=np.linspace(0, lim, 5 if i == 0 else 4),
            xlabel="End margin (ms)",
            ylabel="Receipt margin (ms)",
        )
        if i:
            for j, xx, yy in [(1, 0.6, 2.7), (2, 4.15, 0.4)]:
                _, u, v = xy[np.argmin(xy[:, j])]
                ax.annotate(
                    f"{(u if j == 1 else v):.2f}",
                    (u, v),
                    xytext=(xx, yy),
                    arrowprops={"arrowstyle": "-", "lw": 0.65, "color": S},
                    color=INK,
                    weight="bold",
                )
    ax = axis(f, 0.745, 0.234, 0.217, 0.536)
    x = np.sort(gap)
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(np.r_[0.75, x, 3], np.r_[0, y, 1], where="post", c=G, lw=1.55)
    ax.plot(gap, np.zeros_like(gap) + 0.014, "|", color=B, ms=3, alpha=0.6)
    ax.set(
        xlim=(0.75, 3),
        ylim=(0, 1.03),
        xticks=[1, 1.5, 2, 2.5, 3],
        yticks=[0, 0.25, 0.5, 0.75, 1],
        yticklabels=["0", "25", "50", "75", "100"],
        ylabel="Cumulative (%)",
        xlabel="Elapsed time (ms)",
    )
    for q, dx, dy in [(0.5, 0.29, -0.05), (0.95, 0.18, -0.17)]:
        v = np.quantile(x, q)
        ax.plot([0.75, v, v], [q, q, 0], ls=":", lw=0.9, color=S)
        ax.text(v + dx, q + dy, f"{v:.2f}", color=INK, weight="bold", va="center")
    save(f, "fig08_margins")


def hardware():
    f = chart(154)
    for x, t in zip(
        [0.004, 0.354, 0.672], ["a   Decision time", "b   Zone-G stages", "c   Zone-G overruns"]
    ):
        panel(f, x, t)
    d = rows("5d")
    sizes = ["small", "medium", "large", "xl", "xxl", "mega250", "mega500", "mega1000"]
    ax = axis(f, 0.079, 0.233, 0.222, 0.515)
    for method, dev, col, m, n in [
        ("atc_resident_rec", "cpu", S, "^", "ATC (CPU)"),
        ("coguard2_g", "cuda:0", A, "D", "G"),
        ("coguard2_zone_g", "cuda:0", G, "s", "Zone-G"),
    ]:
        v = (
            d[(d.method == method) & (d.device == dev)]
            .groupby("size")
            .total_ms.median()
            .reindex(sizes)
        )
        trend(ax, range(8), v, col, m, n, method == "atc_resident_rec")
    ax.set_yscale("log")
    ax.set(
        xticks=range(8),
        xticklabels=["8", "16", "32", "64", "100", "250", "500", "1k"],
        ylim=(0.85, 4600),
        xlim=(-0.2, 7.2),
        ylabel="Median (ms)",
        xlabel="Robots",
    )
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1k"])
    ax.minorticks_off()
    key(f, 0.16, 0.852, *ax.get_legend_handles_labels(), 3, 1.05, 0.7)
    d = d[(d["size"] == "mega1000") & (d.method == "coguard2_zone_g")]
    labels = ["Features", "Upload", "HGAT", "Decode", "Check"]
    names = ["feature_extract", "h2d_transfer", "hgat_encode", "decode", "reconcile"]
    a = axis(f, 0.413, 0.222, 0.222, 0.515)
    a.set(
        yticks=range(5),
        yticklabels=labels,
        ylim=(4.47, -0.47),
        xlim=(0, 26),
        xticks=[0, 5, 10, 15, 20, 25],
        xlabel="Stage median (ms)",
    )
    b = axis(f, 0.737, 0.237, 0.222, 0.515)
    b.set(
        xticks=[0, 25, 50, 75, 100],
        yticks=[0, 25, 50, 75, 100],
        yticklabels=["0%", "25%", "50%", "75%", "100%"],
        xlim=(0, 106),
        ylim=(-3, 105),
        xlabel="Control period (ms)",
    )
    for t in [50, 100]:
        b.axvline(t, c=A, ls="--", lw=0.88)
    for j, n in enumerate(names):
        v = d.groupby("device")[n + "_ms"].median()
        if j != 1:
            a.plot(v.loc[["cpu", "cuda:0"]], [j - 0.125, j + 0.125], color=S, lw=0.95)
    for k, (dev, col, m) in enumerate([("cpu", B, "o"), ("cuda:0", G, "s")]):
        sub = d[d.device == dev]
        assert len(sub) == 30
        idx = [j for j in range(5) if k == 1 or j != 1]
        a.scatter(
            [sub[names[j] + "_ms"].median() for j in idx],
            [j + (k - 0.5) * 0.25 for j in idx],
            s=18,
            marker=m,
            facecolor=col if k == 0 else "white",
            edgecolor=col,
            zorder=4,
        )
        x = np.sort(sub.total_ms.values)
        y = 100 * (np.arange(len(x), -1, -1) / len(x))
        b.step(np.r_[0, x, 106], np.r_[y, 0], where="post", c=col, lw=1.3, ls="--" if k else "-")
        n = int(sum(x > 50))
        b.plot(50, n / len(x) * 100, marker=m, c=col, mfc="white" if k else col)
        b.text(56 if not k else 34, n / len(x) * 100 + 7, f"{n}/{len(x)}", color=col, weight="bold")
    key(
        f,
        0.65,
        0.852,
        [sample(B, "o"), sample(G, "s", "--", True)],
        ["CPU", "GPU path"],
        2,
        1.8,
        1.8,
    )
    save(f, "fig09_compute")


def partition():
    f = chart(151)
    for x, t in zip(
        [0.004, 0.348, 0.685],
        ["a   Zone count", "b   Cross-zone dependencies", "c   Default partition"],
    ):
        panel(f, x, t)
    a, b, c = [axis(f, x, 0.236, 0.23, 0.516) for x in [0.083, 0.426, 0.743]]
    data = rows("5e_zone_dse")
    perf = rows("5_mega")
    timing = pd.read_csv(DATA / "exp5e_zone_profile_repetitions.csv")
    x = timing[timing.device == "cuda:0"].groupby("zones").total_ms.median()
    y = data[data.arm == "granularity"].groupby("zones").WT.mean().reindex(x.index) / 1000
    sel = [k for k in x.index if not ((x <= x[k]) & (y <= y[k]) & ((x < x[k]) | (y < y[k]))).any()]
    assert sel == [1, 2]
    a.plot(x[sel], y[sel], c=G, lw=1, zorder=2)
    offset = {1: (5, -1), 2: (5, -1), 4: (4, 0), 8: (5, -3), 12: (5, -1), 16: (-12, 1)}
    for k in x.index:
        col = G if k in sel else S
        a.plot(x[k], y[k], marker="o" if k in sel else "s", mfc=G if k in sel else "white", mec=col)
        a.annotate(
            str(k),
            (x[k], y[k]),
            xytext=offset[k],
            textcoords="offset points",
            color=col,
            va="center",
            weight="bold",
        )
    a.set(
        xticks=[10, 12, 14, 16],
        xlim=(9.15, 17.6),
        ylim=(228.6, 241.2),
        yticks=[230, 235, 240],
        xlabel="GPU median (ms)",
        ylabel="Mean WT (thousands)",
    )
    key(
        f,
        0.159,
        0.849,
        [sample(G, "o"), sample(S, "s", "", True)],
        ["Pareto frontier", "Other"],
        2,
        1.35,
    )
    for layout, col, m in [("balanced", B, "s"), ("hub", G, "o")]:
        q = data[
            (data.arm == "density") & (data.topology == layout) & (data.method == "coguard2_zone_g")
        ]
        grouped = q.groupby("target_rho").zone_atc_wt_ratio
        assert grouped.count().eq(15).all()
        r = grouped.mean()
        trend(b, r.index * 100, r.values, col, m, layout.title(), layout == "balanced")
        q = perf[perf.topology == layout].groupby(["size", "method"]).WT.mean().unstack()
        q = q.loc[["xxl", "mega250", "mega500", "mega1000"]]
        trend(
            c,
            range(4),
            q.coguard2_zone_g / q.atc_resident_rec,
            col,
            m,
            layout.title(),
            layout == "balanced",
        )
    for ax in [b, c]:
        ax.axhline(1, c=S, ls=":", lw=1.1)
        ax.set(ylim=(0.58, 1.425), yticks=[0.6, 0.8, 1, 1.2, 1.4])
    b.set(xticks=[0, 15, 35, 55], xlabel="Target cross-zone arcs (%)", ylabel="Mean of ratios")
    c.set(
        xticks=range(4),
        xticklabels=["100", "250", "500", "1,000"],
        xlabel="Robots",
        ylabel="Ratio of means",
    )
    key(f, 0.664, 0.85, *b.get_legend_handles_labels(), 2, 1.7)
    save(f, "fig10_partition")


def route(ax, case, r, new=False):
    w = case["grid_width"]
    grid = np.zeros(w * w)
    grid[case["traversable_cells"]] = 1
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((-0.5, -0.5), w, w, fc="#C5D0DD", ec="none"))
    for iy, row in enumerate(grid.reshape((w, w))):
        for lo, hi in np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2):
            ax.add_patch(
                Rectangle((lo - 0.5, iy - 0.5), hi - lo, 1, fc="#F5F8FB", ec="#F5F8FB", lw=0.12)
            )
    for x, y in case["doorways"]:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc="#FFE7C6", ec=A, lw=0.45))
    col = G if new else R
    b = r["old_base"][-1]
    assert b == r["withdrawn_horizon"][0] == r["new_horizon"][0] == 775
    for key, k, ls, lw in [
        ("old_base", B, "-", 2.35),
        (
            "new_horizon" if new else "withdrawn_horizon",
            col,
            (0, (4, 1.3, 1, 1.3)) if new else (0, (2.3, 1.2)),
            1.6 if new else 1.55,
        ),
    ]:
        path = np.array([v for v in r[key] if v >= 0])
        assert grid[path].all()
        ax.plot(path % w, path // w, c=k, ls=ls, lw=lw, solid_capstyle="round", zorder=3)
    ax.scatter(b % w, b // w, s=18, marker="D", color=INK, ec="white", lw=0.4, zorder=6)
    for j, dx, dy in [(3, 0, 2.25), (1, 0, 2.7)]:
        v = case["docks"][j]
        ax.scatter(v % w, v // w, s=16, marker="s", c="white", ec=INK, lw=0.8, zorder=4)
        ax.text(
            v % w + dx,
            v // w + dy,
            rf"$\mathrm{{S}}_{{{j}}}$",
            color=INK,
            fontsize=9.1,
            weight="bold",
            va="center",
            ha="center",
            bbox={"fc": "white", "ec": "none", "pad": 0.2},
        )

    def pointer(u, v, c):
        ax.annotate(
            "",
            xy=v,
            xytext=u,
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 0.65,
                "color": c,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 9,
            },
            zorder=5,
        )

    pointer((31, 20), (28.5, 20), B)
    if new:
        pointer((28, 19), (30, 19), G)
    else:
        pointer((13, 13), (13, 10.5), R)
    ax.set(xlim=(4, 38), ylim=(2, 25.5))
    ax.set_axis_off()


def motion(stats):
    f = chart(129)
    directory = DATA / "case_study"
    seed = json.loads((directory / "selection.json").read_text())["hub"]["selected"]
    case = json.loads((directory / f"medium_hub_{seed}_coguard2_full.json").read_text())
    (r,) = [r for r in case["redirect_base_horizon"] if r["robot"] == 7]
    assert (r["boundary_tick"], r["old_task"], r["new_task"]) == (163, 6, 21)
    for i, x in enumerate([0.003, 0.226]):
        panel(f, x, ["a   Withdrawn", "b   Replacement"][i])
        route(f.add_axes([x, 0.207, 0.211, 0.603]), case, r, i == 1)
    key(
        f,
        0.22,
        0.162,
        [sample(B, ""), sample(R, "", "--"), sample(G, "", "-."), sample(INK, "D", "")],
        ["Base", "Old", "New", "Tick 163"],
        4,
        1.22,
        1,
    )
    panel(f, 0.46, "c   Route requests")
    panel(f, 0.703, "d   Effect on WT")
    counts = rows("7_coupled")
    full = counts[counts.method == "coguard2_full"]
    ax = axis(f, 0.558, 0.112, 0.249, 0.566)
    bx = axis(f, 0.747, 0.23, 0.249, 0.566)
    bx.axvline(0, c=R, lw=0.85, ls="--")
    for j, (s, layout) in enumerate(
        [
            ("medium", "balanced"),
            ("large", "balanced"),
            ("medium", "hub"),
            ("large", "hub"),
            (None, None),
        ]
    ):
        scope = {"size": s, "topology": layout} if s else None
        delta = contrast(
            stats, "exp7_coupled_narrow_aisle", "coguard2_full", "coguard2_no_redirect", scope
        )
        forest(bx, j, delta, G if j == 4 else B, "D" if j == 4 else "o")
        q = full[(full["size"] == s) & (full.topology == layout)] if s else full
        req, done = int(q.redirect_packets.sum()), int(q.redirects.sum())
        assert len(q) == (20 if s else 80)
        ax.text(
            0.5,
            j,
            f"{done} / {req}",
            color=G if j == 4 else INK,
            ha="center",
            va="center",
            weight="bold" if j == 4 else "normal",
            size=8.65,
        )
    ax.set(
        yticks=range(5),
        yticklabels=["M Balanced", "L Balanced", "M Hub", "L Hub", "Pooled"],
        xticks=[],
        ylim=(4.5, -0.5),
        xlim=(0, 1),
    )
    ax.tick_params(length=0)
    ax.grid(False)
    ax.axhline(3.5, c=S, lw=0.6, xmin=-0.81, clip_on=False)
    ax.spines[["bottom", "left"]].set_visible(False)
    f.text(0.563, 0.077, "Accepted / sent", ha="center", va="center")
    bx.set(
        yticks=range(5),
        yticklabels=[""] * 5,
        ylim=(4.5, -0.5),
        xticks=[-1200, -800, -400, 0],
        xlim=(-1280, 115),
        xlabel="Full − No-Redirect",
    )
    save(f, "fig11_routes")


if __name__ == "__main__":
    admission()
    stats = statistics()
    benchmark(stats)
    wireless()
    live()
    hardware()
    partition()
    motion(stats)
