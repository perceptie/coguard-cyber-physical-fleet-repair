"""One-command standalone artifact verifier for CoGuard 2.0.

Verifies:
  1. SHA-256 integrity of every file listed in SHA256SUMS.
  2. Frozen best checkpoint exact float32 parameter count (69,833).
  3. Core experimental counts and headline metrics directly from data/.
  4. Finite witnesses, executor traces and the cross-zone subproblem.
  5. Profile records across cell archives, JSONL and CSV.
  6. Start classifications and the Hub transaction.
  7. Coverage, timing measures and commitments for the controlled episodes.

For independent reconstruction of the statistical results, also run
python3 supplementary/check_contrasts.py.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"


def load_csv(name: str):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0")


def verify_sha256():
    lines = [
        ln.strip()
        for ln in (REPO / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert lines, "Empty manifest"
    expected_paths = set()
    for ln in lines:
        expected, rel = ln.split(None, 1)
        p = REPO / rel
        assert rel not in expected_paths and not Path(rel).is_absolute()
        assert ".." not in Path(rel).parts and not p.is_symlink()
        expected_paths.add(rel)
        assert p.exists(), f"Missing tracked file: {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
    print(f"[OK] SHA256SUMS verified: {len(lines)}/{len(lines)} files")


def verify_checkpoint():
    cp = REPO / "checkpoints/coguard_v2_best.pt"
    with zipfile.ZipFile(cp) as zf:
        n_params = sum(zi.file_size for zi in zf.infolist() if "/data/" in zi.filename) // 4
    assert n_params == 69833, f"Expected 69833 parameters, got {n_params}"
    print(f"[OK] Frozen checkpoint verified: {n_params:,} float32 parameters")


def verify_profiles(records):
    def index(rows):
        out = {}
        for row in rows:
            key = tuple(
                str(row[k])
                for k in ("size", "method", "device", "zones", "seed", "topology", "rep")
            )
            assert key not in out, key
            out[key] = {k: str(v) for k, v in row.items()}
        return out

    expected = index(records)
    with (DATA / "profile_observations.jsonl").open(encoding="utf-8") as f:
        assert index(map(json.loads, f)) == expected
    with tarfile.open(DATA / "profile_cells.tar.gz") as archive:
        members = archive.getmembers()
        assert len(members) == len({item.name for item in members}) == 83
        assert all(item.isfile() and item.name.endswith(".jsonl") for item in members)
        raw = (json.loads(line) for item in members for line in archive.extractfile(item))
        assert index(raw) == expected
    print(f"[OK] {len(expected):,} profile rows agree across 83 cells, JSONL and both CSVs")


def verify_headline_metrics():
    prov = json.loads((DATA / "run_provenance.json").read_text(encoding="utf-8"))
    for experiment, count in prov["design_counts"].items():
        with (DATA / (experiment + "_episodes.csv")).open(newline="", encoding="utf-8") as f:
            assert sum(1 for _ in csv.DictReader(f)) == count, experiment
    total_ep = sum(prov["design_counts"].values())
    assert total_ep == 29210, total_ep

    hw = load_csv("exp5d_hw_profile_episodes.csv")
    zn = load_csv("exp5e_zone_profile_repetitions.csv")
    assert len(hw) == 3410 and len(zn) == 1800
    verify_profiles(hw + zn)

    with gzip.open(DATA / "statistical_tests.json.gz", "rt", encoding="utf-8") as f:
        stats = json.load(f)["comparisons"]
    assert len(stats) == 75536, len(stats)

    # Exp 1A pooled S vs ATC-Rec (handle canonical pair orientation)
    c_1a = next(
        c
        for c in stats
        if c["experiment"] == "exp1_main"
        and c["metric"] == "WT"
        and c["scope"] == "pooled"
        and {c["lhs"], c["rhs"]} == {"coguard2_s", "atc_resident_rec"}
    )
    sign = 1.0 if c_1a["lhs"] == "coguard2_s" else -1.0
    assert abs(sign * float(c_1a["paired_difference"]) - (-876.1679)) < 1e-3

    # The same control used for the WT and on-time rate comparisons.
    main = load_csv("exp1_main_episodes.csv")

    def policy(name):
        sample = [r for r in main if r["method"] == name]
        panel = {(r["size"], r["topology"], r["seed"], r["disturbance"]): r for r in sample}
        assert len(panel) == len(sample) == 600
        return panel

    g, atc, atomic = map(policy, ("coguard2_g", "atc_resident_rec", "direct_atomic"))
    assert g.keys() == atc.keys() == atomic.keys()
    assert len({k[2] for k in g}) == 50

    def compared_to_atomic(panel, metric, layout=None):
        pairs = [
            float(panel[k][metric]) - float(atomic[k][metric])
            for k in panel
            if layout is None or (k[0], k[1], k[3]) == ("large", layout, "multi_wave")
        ]
        assert len(pairs) == (600 if layout is None else 50)
        return float(np.mean(pairs))

    assert round(compared_to_atomic(g, "WT"), 1) == -826.1
    assert round(compared_to_atomic(atc, "WT"), 1) == 99.4
    assert round(100 * compared_to_atomic(g, "urgent_on_time_rate"), 2) == -8.31
    assert round(compared_to_atomic(g, "WT", "balanced"), 1) == 619.6
    assert round(compared_to_atomic(g, "WT", "hub"), 1) == -3325.5

    # Check policy-level admission rates and restriction time on the same cases.
    ablation = load_csv("exp3_ablation_episodes.csv")

    def panel(method):
        matching = [r for r in ablation if r["method"] == method]
        by_case = {(r["size"], r["topology"], r["seed"]): r for r in matching}
        assert len(by_case) == len(matching) == 200
        return by_case

    strict, guarded, selective = map(panel, ("no_reconcile", "always_guard", "coguard2_g"))
    assert strict.keys() == guarded.keys() == selective.keys()

    def avg(group, key):
        return np.mean([float(r[key]) for r in group.values()])

    for g in (strict, guarded, selective):
        for row in g.values():
            commits, aborts = int(row["commits"]), int(row["aborts"])
            assert abs(float(row["commit_rate"]) - commits / (commits + aborts)) < 1e-12
    assert [round(100 * avg(g, "commit_rate"), 1) for g in (strict, guarded, selective)] == [
        17.1,
        99.4,
        99.1,
    ]
    assert [round(avg(g, "RT_total"), 1) for g in (guarded, selective)] == [147.0, 79.7]
    assert round(avg(strict, "WT") - avg(guarded, "WT")) == 7995

    # Exp 4A-4B bounded lease deadlocks & Exp 4B hold audit
    e4a = load_csv("exp4_wireless_lease_episodes.csv")
    e4b = load_csv("exp4b_burst_skew_episodes.csv")
    bounded_4a = [r for r in e4a if r["method"] != "naive_unbounded"]
    bounded_4b = [r for r in e4b if r["method"] != "naive_unbounded"]
    assert len(bounded_4a) + len(bounded_4b) == 2700
    assert sum(is_true(r["deadlock"]) for r in bounded_4a + bounded_4b) == 0
    hold_checks_4b = sum(int(float(r["lease_hold_checks"])) for r in bounded_4b)
    hold_viol_4b = sum(int(float(r["lease_bound_violations"])) for r in bounded_4b)
    assert hold_checks_4b == 102452 and hold_viol_4b == 0

    # Exp 5D+ 1,000R GPU 0 Zone-G P50 & speedup over ATC-Rec
    z1k_gpu = [
        float(r["total_ms"])
        for r in hw
        if r["size"] == "mega1000" and r["method"] == "coguard2_zone_g" and r["device"] == "cuda:0"
    ]
    atc1k = [
        float(r["total_ms"])
        for r in hw
        if r["size"] == "mega1000" and r["method"] == "atc_resident_rec" and r["device"] == "cpu"
    ]
    cpu = [
        float(r["total_ms"])
        for r in hw
        if r["size"] == "mega1000" and r["method"] == "coguard2_zone_g" and r["device"] == "cpu"
    ]
    assert len(cpu) == len(z1k_gpu) == 30 and max(z1k_gpu) < 100
    assert round(float(np.median(cpu)), 2) == 52.22
    scaling = [
        r
        for r in load_csv("exp5_mega_scaling_episodes.csv")
        if r["size"] == "mega1000" and r["topology"] == "hub"
    ]
    decisions = [
        d
        for row in load_csv("exp5_mega_scaling_episodes.csv")
        if row["size"] == "mega1000" and row["method"] == "coguard2_zone_g"
        for d in json.loads(row["zone_decisions"])
    ]
    assert len(decisions) == 60
    for d in decisions:
        assert d["forwards"] == 1 and d["zones"] == 20
        assert d["pending"] == d["included"] and d["urgent"] == d["urgent_included"]
        assert d["cross_zone_proposed_rows"] == 0
    assert sum(d["pending"] for d in decisions) == 142953
    assert sum(d["old_cross_zone_rows"] for d in decisions) == 75812

    def hub_wt(method):
        return np.mean([float(r["WT"]) for r in scaling if r["method"] == method])

    assert round(100 * (hub_wt("coguard2_zone_g") / hub_wt("atc_resident_rec") - 1), 1) == 8.6
    p50_gpu = float(np.median(z1k_gpu))
    p50_atc = float(np.median(atc1k))
    assert abs(p50_gpu - 30.0483) < 1e-3
    assert abs(p50_atc / p50_gpu - 110.13) < 0.05

    # Exp 6+ 55/55 certified bursts & post-burst receipt slack
    e6 = load_csv("exp6_live_clock_jsa_episodes.csv")
    assert len(e6) == 2400
    assert len({(r["coordinator_pid"], r["executor_pid"]) for r in e6}) == len(e6)
    assert all(
        r["coordinator_pid"] != r["executor_pid"]
        and is_true(r["replay_pass"])
        and is_true(r["pose_replay_pass"])
        and int(r["obstacle_collisions"]) == 0
        for r in e6
    )
    assert sum(int(r["pose_samples"]) for r in e6) == 33725136
    post_ms, end_slacks, recv_slacks, layouts = [], [], [], []
    anytime_runs = triggered = 0
    for r in e6:
        if r["method"] != "coguard2_anytime":
            continue
        anytime_runs += 1
        bursts = json.loads(r["bursts"]) if r["bursts"].strip().startswith("[") else []
        triggered += int(bool(bursts))
        if not bursts:
            continue
        txs = json.loads(r["transactions"])
        tx_map = {(t["wave"], t["retry"]): t for t in txs if t.get("kind") == "INSTALL"}
        assert len(tx_map) == sum(t.get("kind") == "INSTALL" for t in txs)
        clk, org = float(r["clock"]), int(r["origin_ns"])
        for b in bursts:
            assert b["certified"] and not b["races"]
            t = tx_map[(b["wave"], b["retry"])]
            end_ms = float(b["end"]) * clk
            recv_ms = (int(t["executor_receive_ns"]) - org) / 1e6
            dead_ms = float(b["deadline"]) * clk
            assert end_ms <= recv_ms < dead_ms
            assert abs(dead_ms - end_ms - b["slack_ms"]) < 1e-9
            post_ms.append(recv_ms - end_ms)
            end_slacks.append(dead_ms - end_ms)
            recv_slacks.append(dead_ms - recv_ms)
            layouts.append(r["topology"])
    assert (anytime_runs, triggered) == (240, 50)
    assert len(post_ms) == 55 and min(recv_slacks) > 1.20
    assert [round(float(x), 2) for x in np.percentile(post_ms, (50, 95))] == [1.60, 1.79]
    assert round(min(end_slacks), 2) == 2.95 and layouts[np.argmin(end_slacks)] == "hub"
    assert round(min(recv_slacks), 2) == 1.20 and layouts[np.argmin(recv_slacks)] == "balanced"

    # Exp 7 coupled narrow-aisle safety & bounded-lease deadlocks
    e7 = load_csv("exp7_coupled_narrow_aisle_episodes.csv")
    assert len(e7) == 480
    assert sum(int(float(r["robot_steps"])) for r in e7) == 15477568
    assert (
        sum(
            int(float(r["fixed_obstacle"]))
            + int(float(r["vertex"]))
            + int(float(r["edge_swap"]))
            + int(float(r["traffic_deadlocks"]))
            for r in e7
        )
        == 0
    )
    bounded_7 = [
        r
        for r in e7
        if r["method"]
        in ("atc_rec_lease", "lns_rec_lease", "coguard2_no_redirect", "coguard2_full")
    ]
    assert len(bounded_7) == 320 and sum(is_true(r["deadlock"]) for r in bounded_7) == 0

    full = [r for r in e7 if r["method"] == "coguard2_full"]
    other = [r for r in e7 if r["method"] == "coguard2_no_redirect"]
    assert len(full) == len(other) == 80 and sum(int(r["redirects"]) for r in full) == 62
    assert [sum(int(r["certified_bursts"]) for r in group) for group in (full, other)] == [40, 42]

    def costs(rows):
        return {(r["size"], r["topology"], r["seed"]): float(r["WT"]) for r in rows}

    lhs, rhs = costs(full), costs(other)
    assert sum(int(r["redirects"]) > 0 for r in full) == 32
    assert sum(int(r["redirect_packets"]) for r in full) == 71
    assert lhs.keys() == rhs.keys() and len(lhs) == 80
    example = ("medium", "hub", "36005")
    assert round(lhs[example] - rhs[example], 1) == 6.4
    assert round(float(np.mean([lhs[k] - rhs[k] for k in lhs])), 1) == -283.8
    print(
        "[OK] Headline experimental metrics verified (29,210 ep, 5,210 reps, 75,536 contrasts, Exp 1A-7)"
    )


def verify_figures_and_reanalysis():
    expected_figs = [
        "fig01_repair.pdf",
        "fig02_runtime.pdf",
        "fig03_frontier.pdf",
        "fig04_clocks.pdf",
        "fig05_admission.pdf",
        "fig06_schedule.pdf",
        "fig07_margins.pdf",
        "fig08_compute.pdf",
        "fig09_routes.pdf",
        "figS1_wireless.pdf",
        "figS2_partition.pdf",
        "fig_training_curves.pdf",
    ]
    for name in expected_figs:
        p = REPO / "figures" / name
        assert p.exists() and p.read_bytes().startswith(b"%PDF-"), f"Invalid figure PDF: {name}"
    re_dir = REPO / "supplementary/reanalysis"
    re_lines = [
        ln.strip()
        for ln in (re_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    listed = {ln.split(None, 1)[1] for ln in re_lines}
    controlled = {"controlled_mechanisms.py", "controlled_mechanisms.csv", "controlled_mechanisms.json"}
    assert controlled <= listed and len(listed - controlled) == 32, listed
    assert len(re_lines) == len(listed)
    for ln in re_lines:
        expected, rel = ln.split(None, 1)
        p = re_dir / rel
        assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == expected, rel
    from itertools import product
    from statistics import fmean
    import math
    summary = json.loads((re_dir / "controlled_mechanisms.json").read_text())
    regimes = ("random_init", "calendar_init", "atc_calendar_init")
    arms = ("strict", "prio_only", "filter_only", "reconcile", "reconcile_guard",
            "reconcile_frontier", "immediate")
    cases = set(product(("medium", "large"), ("balanced", "hub"), range(32000, 32050)))
    with (re_dir / "controlled_mechanisms.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    assert len(episodes) == len(cases) * len(regimes) * len(arms) == summary["provenance"]["total_episodes"]
    assert set(summary["regimes"]) == set(regimes)
    for regime, arm in product(regimes, arms):
        rows = [r for r in episodes if (r["regime"], r["arm"]) == (regime, arm)]
        result = summary["regimes"][regime]["arms"][arm]
        assert len(rows) == len(cases) == result["n"]
        assert {(r["size"], r["topology"], int(r["seed"])) for r in rows} == cases
        for field in ("WT", "RT_total", "RT_selected", "RT_participant"):
            assert math.isclose(fmean(float(r[field]) for r in rows), result[field],
                                rel_tol=1e-12, abs_tol=1e-12), (regime, arm, field)
        for field in ("attempts", "commits", "aborts"):
            assert sum(int(r[field]) for r in rows) == result[field + "_sum"]
    print(f"[OK] {len(episodes)} controlled episodes verified across {len(regimes)} regimes and {len(arms)} arms")
    print(f"[OK] Publication figures ({len(expected_figs)}) and reanalysis manifest ({len(re_lines)} files) verified")


def verify_witnesses():
    for script in ("finite_witnesses.py", "executor_examples.py"):
        subprocess.run([sys.executable, "-B", str(REPO / "supplementary" / script)], check=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable validation checks.")
    verify_sha256()
    verify_checkpoint()
    verify_figures_and_reanalysis()
    verify_headline_metrics()
    from supplementary.start_counts import hub_example, start_counts

    counts = start_counts()
    for method, target in [
        ("always_guard", (607, 600, 409, 373, 147)),
        ("coguard2_g", (609, 599, 499, 384, 252)),
    ]:
        row = counts[method]
        assert (
            tuple(row[k] for k in ("attempts", "commits", "restored", "pre_install", "with_team"))
            == target
        )
    assert (counts["always_guard"]["intact"], counts["coguard2_g"]["intact"]) == (191, 100)
    assert counts["always_guard"]["started_rows"] == 859
    assert counts["always_guard"]["survivors"] == 20659
    case = hub_example()
    assert (case["edits"], case["restored"], case["kept"]) == (53, 3, 50)
    print("[OK] 1,216 classified attempts in 400 episodes and the Hub case trace")
    verify_witnesses()
    print("ALL COGUARD 2.0 ARTIFACT VERIFICATIONS PASSED!")
