"""One-command standalone artifact verifier for CoGuard 2.0.

Verifies:
  1. SHA-256 integrity of every file listed in SHA256SUMS.
  2. Frozen best checkpoint exact float32 parameter count (69,833).
  3. Core experimental counts and headline metrics directly from data/.
  4. Executable finite formal witnesses (supplementary/finite_witnesses.py).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
import sys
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
    lines = [ln.strip() for ln in (REPO / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        expected, rel = ln.split(None, 1)
        p = REPO / rel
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


def verify_headline_metrics():
    prov = json.loads((DATA / "run_provenance.json").read_text(encoding="utf-8"))
    total_ep = sum(prov["design_counts"].values())
    assert total_ep == 29210, total_ep

    hw = load_csv("exp5d_hw_profile_episodes.csv")
    zn = load_csv("exp5e_zone_profile_repetitions.csv")
    assert len(hw) == 3410 and len(zn) == 1800

    with gzip.open(DATA / "statistical_tests.json.gz", "rt", encoding="utf-8") as f:
        stats = json.load(f)["comparisons"]
    assert len(stats) == 75536, len(stats)

    # Exp 1A pooled S vs ATC-Rec (handle canonical pair orientation)
    c_1a = next(c for c in stats if c["experiment"] == "exp1_main" and c["metric"] == "WT" and c["scope"] == "pooled"
                and {c["lhs"], c["rhs"]} == {"coguard2_s", "atc_resident_rec"})
    sign = 1.0 if c_1a["lhs"] == "coguard2_s" else -1.0
    assert abs(sign * float(c_1a["paired_difference"]) - (-876.1679)) < 1e-3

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
            assert abs(float(row["commit_rate"])-commits/(commits+aborts)) < 1e-12
    assert [round(100*avg(g, "commit_rate"), 1) for g in (strict, guarded, selective)] == [17.1, 99.4, 99.1]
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
    z1k_gpu = [float(r["total_ms"]) for r in hw if r["size"] == "mega1000" and r["method"] == "coguard2_zone_g" and r["device"] == "cuda:0"]
    atc1k = [float(r["total_ms"]) for r in hw if r["size"] == "mega1000" and r["method"] == "atc_resident_rec" and r["device"] == "cpu"]
    cpu = [float(r["total_ms"]) for r in hw if r["size"] == "mega1000" and r["method"] == "coguard2_zone_g" and r["device"] == "cpu"]
    assert len(cpu) == len(z1k_gpu) == 30 and max(z1k_gpu) < 100
    assert round(float(np.median(cpu)), 2) == 52.22
    scaling = [r for r in load_csv("exp5_mega_scaling_episodes.csv")
               if r["size"] == "mega1000" and r["topology"] == "hub"]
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
    post_ms, recv_slacks = [], []
    for r in e6:
        if r["method"] != "coguard2_anytime":
            continue
        bursts = json.loads(r["bursts"]) if r["bursts"].strip().startswith("[") else []
        if not bursts:
            continue
        txs = json.loads(r["transactions"])
        tx_map = {(t["wave"], t["retry"]): t for t in txs if t.get("kind") == "INSTALL"}
        clk, org = float(r["clock"]), int(r["origin_ns"])
        for b in bursts:
            assert b["certified"] and not b["races"]
            t = tx_map[(b["wave"], b["retry"])]
            end_ms = float(b["end"]) * clk
            recv_ms = (int(t["executor_receive_ns"]) - org) / 1e6
            dead_ms = float(b["deadline"]) * clk
            post_ms.append(recv_ms - end_ms)
            recv_slacks.append(dead_ms - recv_ms)
    assert len(post_ms) == 55 and min(recv_slacks) > 1.20

    # Exp 7 coupled narrow-aisle safety & bounded-lease deadlocks
    e7 = load_csv("exp7_coupled_narrow_aisle_episodes.csv")
    assert len(e7) == 480
    assert sum(int(float(r["robot_steps"])) for r in e7) == 15477568
    assert sum(int(float(r["fixed_obstacle"])) + int(float(r["vertex"])) + int(float(r["edge_swap"])) + int(float(r["traffic_deadlocks"])) for r in e7) == 0
    bounded_7 = [r for r in e7 if r["method"] in ("atc_rec_lease", "lns_rec_lease", "coguard2_no_redirect", "coguard2_full")]
    assert len(bounded_7) == 320 and sum(is_true(r["deadlock"]) for r in bounded_7) == 0

    full = [r for r in e7 if r["method"] == "coguard2_full"]
    other = [r for r in e7 if r["method"] == "coguard2_no_redirect"]
    assert len(full) == len(other) == 80 and sum(int(r["redirects"]) for r in full) == 62
    def costs(rows):
        return {(r["size"], r["topology"], r["seed"]): float(r["WT"]) for r in rows}
    lhs, rhs = costs(full), costs(other)
    assert sum(int(r["redirects"])>0 for r in full) == 32
    assert sum(int(r["redirect_packets"]) for r in full) == 71
    assert lhs.keys() == rhs.keys() and len(lhs) == 80
    assert round(float(np.mean([lhs[k]-rhs[k] for k in lhs])), 1) == -283.8
    print("[OK] Headline experimental metrics verified (29,210 ep, 5,210 reps, 75,536 contrasts, Exp 1A-7)")


def verify_witnesses():
    subprocess.run([sys.executable, str(REPO / "supplementary/finite_witnesses.py")], check=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable validation checks.")
    verify_sha256()
    verify_checkpoint()
    verify_headline_metrics()
    verify_witnesses()
    print("ALL COGUARD 2.0 ARTIFACT VERIFICATIONS PASSED!")
