"""Post hoc standalone execution of one of the two fixed imitation teachers.

Run in the release root. Write a new CSV file and emit the JSON summary to
standard output. No training, winner selection, timing or statistical tests.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import csv
import json
import sys

import numpy as np

if not __debug__:
    sys.exit("Run with assertions enabled.")
sys.dont_write_bytecode = True
root = Path.cwd()
sys.path.insert(0, str(root / "code"))
from coguard.lns_baseline import atc_resident_rec, dynamic_rec
from coguard.simulator import simulate
from coguard_v2.instances_v2 import generate_instance, Timing
from coguard_v2.publication_design import design

GROUPS = {"exp1_main": (30000, 12), "exp3_ablation": (32000, 4)}
POLICIES = ("coguard2_g", "coguard2_s")
KEY = ("seed", "size", "topology", "disturbance")
MEASURES = ("WT", "urgent_on_time_rate", "RT_total", "commit_rate")
OUTCOMES = MEASURES + ("urgent_count", "RT_selected", "RT_participant", "makespan",
                       "commits", "aborts", "retries", "completed")
FIELDS = ("exp", *KEY, "c", "w_wait", *OUTCOMES, "one_station", "no_guard", "no_change")


def read(exp):
    with (root / "data" / (exp + "_episodes.csv")).open(newline="") as src:
        for r in csv.DictReader(src):
            assert r["exp"] == exp and r["status"] == "ok" and r["audit_pass"] == "True"
            yield (r["method"], int(r["seed"]), r["size"], r["topology"], r["disturbance"]), r


def run(case, ctrl):
    public, private = generate_instance(case.seed, case.size, case.topology, case.disturbance,
                                        tail=case.tail, held_out=True)
    timing = Timing(c=case.c, w_wait=case.w_wait)
    result = simulate(public, private, ctrl, timing, collect_pairs=False)
    m = result.metrics
    assert m["audit_pass"] and m["completed"] == len(public.tasks)
    assert all(m[x] == 0 for x in ("invalid_commits", "guard_bypasses", "occupancy_overlaps",
                                   "precedence_violations"))
    assert all(m[x] is not None for x in OUTCOMES)
    assert m["commit_rate"] == m["commits"] / (m["commits"] + m["aborts"])
    assert m["RT_total"] <= m["RT_selected"] + m["RT_participant"] + 1.e-9
    return m


def compare(rows, frozen, draws):
    keys = sorted(rows)
    n = len(keys)
    assert n > 0 and n % 50 == 0
    assert len({k[0] for k in keys}) == 50
    assert set(Counter(k[0] for k in keys).values()) == {n // 50}
    result = dict(pairs=n, calendar={x:fmean(rows[k][x] for k in keys) for x in MEASURES})
    for ctrl in POLICIES:
        baseline = {k:frozen[ctrl,*k] for k in keys}
        ans = dict(different_urgent_counts=sum(rows[k]["urgent_count"] != int(baseline[k]["urgent_count"])
                                               for k in keys))
        for x in MEASURES:
            differences = [float(baseline[k][x]) - rows[k][x] for k in keys]
            blocks = np.array([fmean(differences[i:i+n//50]) for i in range(0,n,n//50)])
            lo,hi = np.quantile(blocks[draws].mean(axis=1), [.025,.975])
            ans[x] = {"mean":fmean(float(baseline[k][x]) for k in keys),
                      "diff":fmean(blocks), "lo":float(lo), "hi":float(hi),
                      "pairs_lower":sum(v<0 for v in differences),
                      "pairs_tied":sum(v==0 for v in differences),
                      "blocks_lower":int((blocks<0).sum()), "blocks_tied":int((blocks==0).sum())}
        result[ctrl] = ans
    return result


def replay(dest):
    curves = json.loads((root / "data/exp2_rl_curves.json").read_text())
    draws = np.random.default_rng(20261210).integers(0, 50, (10000,50))
    summary = dict(training_choices=curves["history"]["teacher_winners"], draws=len(draws),
                   seed=20261210, reference="dynamic_rec", difference="policy minus reference")
    cases = [c for c in design() if c.exp in GROUPS and c.method == "coguard2_g"]
    ledger = []
    for exp,(first,width) in GROUPS.items():
        entries = list(read(exp))
        frozen = dict(entries)
        assert len(entries) == len(frozen)
        ss = {}
        matched = 0
        for c in cases:
            if c.exp != exp:
                continue
            k = tuple(getattr(c,x) for x in KEY)
            assert k not in ss and c.tail == "bounded" and c.drop == c.clock == 0.
            for policy in POLICIES:
                ref = frozen[policy, *k]
                assert ref["tail"] == c.tail
                assert all(float(ref[x]) == getattr(c,x) for x in ("c","w_wait","drop","clock"))
            # Before comparing an omitted policy, reproduce one seed of the
            # published ATC teacher on every size, layout and wave pattern.
            if exp == "exp1_main" and c.seed == first:
                atc = run(c,atc_resident_rec)
                ref = frozen["atc_resident_rec",*k]
                assert all(atc[x] == float(ref[x]) for x in OUTCOMES)
                matched += 1
            m = run(c,dynamic_rec)
            assert set(m["modes"]) <= {"selective","optimistic","none"}
            ss[k] = m
            ledger.append([exp,*k,c.c,c.w_wait,*(m[x] for x in OUTCOMES),
                           *(m["modes"].get(x,0) for x in ("selective","optimistic","none"))])
        assert len(ss) == 50 * width and set(k[0] for k in ss) == set(range(first,first+50))
        assert matched == (width if exp=="exp1_main" else 0)
        for policy in POLICIES:
            assert set(ss) == {k[1:] for k in frozen if k[0]==policy}
        selected = ("WT","urgent_count","urgent_on_time_rate","RT_total","commits","aborts")
        rows = [[*k,*(ss[k][x] for x in selected)] for k in sorted(ss)]
        by_cell = defaultdict(dict)
        for k,m in sorted(ss.items()):
            by_cell[".".join(k[1:])][k] = m
            by_cell[k[-1]][k] = m
        summary[exp] = dict(atc_check=matched,
                            audit_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
                            pooled=compare(ss,frozen,draws),
                            groups={label:compare(a,frozen,draws) for label,a in by_cell.items()})
    with dest.open("x",encoding="utf-8",newline="") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(ledger))
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: calendar_replay.py <new.csv>")
    print(json.dumps(replay(Path(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
