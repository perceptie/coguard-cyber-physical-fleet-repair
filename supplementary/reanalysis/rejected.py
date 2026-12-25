"""Replay both admission rules on the same 400 policy/workload pairs for Eq. (6).

From a disposable CPU build of the replication release, run this file with
Python -B. It imports the local replay_controls and publication_effects
helpers. Results go to stdout. It never changes a release file.

Use the frozen policy, with retries, as the first arm. At the first rejected
prepare of each affected episode, run the candidate in a state copy under
a different rule: restore the same started rows but omit the forecast veto.
This arm is diagnostic and is NOT a valid trace of the production policy.
All eligible rejections follow the last disturbance. The alternative commits
immediately after the normal two phase delays and has no further attempts.
The copied state therefore needs no later decisions. Separately, regenerate
all inputs and run both rules from time zero. Check the full event history
if the rules never disagree and the common prefix otherwise.
"""
import csv
import json
import os
from collections import defaultdict
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("Run with assertions on.")
from publication_effects import fork, wt
from replay_controls import check_frozen, root
from coguard.instances import Timing, valid_plan, EPS
from coguard.simulator import Floor, initial_snapshot
from coguard.forecast import forecast


def key(row):
    return row["method"], row["size"], row["topology"], int(row["seed"])


def check_schedule(b, state):
    """Check the alternative's realized service times and resource intervals."""
    uses = defaultdict(list)
    assert valid_plan(b.p, b.plan)
    assert tuple(b.weights) == state.weights and tuple(b.deadlines) == state.deadlines
    assert not b.pending and not b.active and not b.participant and not b.selected
    assert b.tx is None and not b.waiting and not b.queue
    for i, task in enumerate(b.p.tasks):
        t, u = b.starts[i], b.finishes[i]
        assert t is not None and u is not None and abs(t+b.durations[i]-u) < EPS
        assert all(b.finishes[j] <= t for j in task.pred)
        if state.starts[i] is not None:
            assert t == state.starts[i] and b.plan[i] == state.plan[i]
        for r in b.p.resources(i, b.plan[i]):
            uses[r].append((t,u,i))
    for entries in uses.values():
        entries.sort()
        assert all(left[1]<=right[0] for left,right in zip(entries,entries[1:]))
    starts = [e for e in b.events if e["event"] == "START"]
    assert {e["task"] for e in starts} == {i for i,s in enumerate(state.starts) if s is None}
    assert all(e["team"] == b.plan[e["task"]].team for e in starts)


def filter_only(f, prepare):
    state = f.snapshot()
    tx = f.tx
    assert tx["reconcile"] and tx["wave"] == 2 and tx["retry"] == 0
    assert not f.waiting and not any(ev[3]=="wave" for ev in f.queue)
    b = fork(f)
    b.log = True
    stage = []
    full = []
    now = b.now
    def validate():
        assert b.tx == tx and b.plan == tx["old"] and b.epoch == tx["epoch"]
        x = b.snapshot()
        rows = tuple(row if s is not None else cand
                     for row,cand,s in zip(x.plan,tx["candidate"],x.starts))
        assert valid_plan(b.p,rows) and x.plan != rows
        edits = [i for i,row in enumerate(rows) if row != x.plan[i]]
        assert all(x.starts[i] is None for i in edits)
        delta = forecast(b.p,x,rows).wt - forecast(b.p,x,x.plan).wt
        if not stage:
            assert delta > EPS and x == state
        else:
            assert b.now == now+2*tx["timing"].delta_phase
            assert rows == full[0]
            assert b.participant == {r for i in edits for plan in (x.plan,rows)
                                     for r in b.p.resources(i, plan[i])}
        stage.append((b.now,len(edits),delta))
        full.append(rows)
        return rows,True
    b.validate = validate
    prepare(b)
    b.run()
    assert len(stage) == 2 and b.epoch == state.epoch+1 and b.plan == full[0]
    assert len([e for e in b.events if e["event"]=="COMMIT"]) == 1
    assert not any(e["event"] in {"WAVE","OBSERVE","ABORT"} for e in b.events)
    check_schedule(b,state)
    assert f.snapshot() == state and f.tx == tx
    return dict(cut=stage[0][0], retained=stage[0][1], predicted_increase=stage[0][2],
                at_commit=stage[1][0], commit_forecast_difference=stage[1][2],
                filter_WT=wt(b), orders=(b.weights,b.deadlines))


def from_start(record):
    """Check the state-copy result with a second implementation, from time zero."""
    from coguard_v2 import publication_core as core
    from coguard_v2.instances_v2 import generate_instance

    class Filter(Floor):
        def validate(self):
            ob = self.tx
            assert ob["reconcile"] and ob["epoch"] == self.epoch and ob["old"] == self.plan
            assert valid_plan(self.p, ob["candidate"])
            revised = list(self.plan)
            for i in self.pending:
                revised[i] = ob["candidate"][i]
            revised = tuple(revised)
            assert valid_plan(self.p, revised)
            return revised, revised != self.plan

    method, size, layout, seed = key(record)
    p, private = generate_instance(seed, size, layout, "multi_wave", held_out=True)
    runs = []
    for impl in (Floor, Filter):
        f = impl(p, initial_snapshot(p), private.actual_durations, private.waves,
                 core.controller(method,seed), Timing())
        f.run()
        assert not any((f.pending, f.selected, f.participant, f.tx, f.queue, f.waiting, f.active))
        events = [{k:v for k,v in row.items() if k != "ms"} for row in f.events]
        assert sum(e["event"] == "START" for e in events) == len(p.tasks)
        runs.append((f, events))
    (old, ev), (alternative, other) = runs
    assert wt(old) == record["original_WT"] and wt(alternative) == record["filter_WT"]
    if record["rejections"] == 0:
        assert ev == other
        assert (old.weights,old.deadlines,old.durations,old.finishes,old.plan) == (
            alternative.weights,alternative.deadlines,alternative.durations,
            alternative.finishes,alternative.plan)
        assert not any(t["event"] == "ABORT" for t in ev)
        return len(ev)
    idx = next(i for i,(s,t) in enumerate(zip(ev,other)) if s != t)
    assert ev[idx]["event"] == other[idx]["event"] == "PREPARE"
    assert not ev[idx]["positive"] and other[idx]["positive"]
    assert ev[idx]["t"] == other[idx]["t"] == record["cut"]
    assert (old.weights,old.deadlines,old.durations) == (
        alternative.weights,alternative.deadlines,alternative.durations)
    assert sum(t["event"] == "ABORT" for t in ev) == record["rejections"]
    assert sum(t["event"] == "COMMIT" for t in other) == 3
    assert not any(t["event"] == "ABORT" for t in other)
    assert not any(t["event"] == "WAVE" for t in other[idx:])
    for event in other:
        if event["event"] == "START":
            i = event["task"]
            assert event["team"] == alternative.plan[i].team
            assert all(alternative.finishes[j] <= event["t"] for j in p.tasks[i].pred)
    return idx


def run():
    from coguard_v2 import jsa_suite as suite
    suite.environment()
    with open(root/"supplementary/start_audit.csv",newline="") as f:
        ledger = list(csv.DictReader(f))
    with open(root/"data/exp3_ablation_episodes.csv",newline="") as f:
        official = {key(r):r for r in csv.DictReader(f)}
    affected = defaultdict(list)
    for item in ledger:
        if item["outcome"] == "abort":
            assert item["wave"] == "2"
            affected[key(item)].append(int(item["retry"]))
    assert len(ledger) == 1216 and sum(map(len,affected.values())) == 17
    prepare = Floor.prepare
    out = []
    def monitor(f):
        tx = f.tx
        if not f.validate()[1]:
            if not failures:
                result.update(filter_only(f,prepare))
            failures.append(tx["retry"])
            assert (f.weights,f.deadlines) == result["orders"]
            assert f.validate()[1] is False
        prepare(f)
    with patch.object(Floor,"prepare",monitor):
        for case in suite.core_cases():
            k=case.method,case.size,case.topology,case.seed
            if case.exp != "exp3_ablation" or k not in affected:
                continue
            failures=[]
            result=dict(zip(("method","size","topology","seed"),k))
            report=json.loads(suite.episode(case)[2])
            check_frozen(report,official[k])
            assert report["audit_pass"] and not report["invalid_commits"]
            assert failures == sorted(affected.pop(k)) == list(range(len(failures)))
            result.pop("orders")
            result.update(rejections=len(failures),original_WT=report["WT"],
                          filter_minus_original=result["filter_WT"]-report["WT"],
                          original_commits=report["commits"])
            out.append(result)
    assert len(out)==8 and not affected
    changed = {key(item):item for item in out}
    trials = []
    for k in sorted(set(map(key,ledger))):
        row = official[k]
        cost = float(row["WT"])
        assert int(row["aborts"]) == (changed[k]["rejections"] if k in changed else 0)
        obs = changed.get(k, dict(method=k[0],size=k[1],topology=k[2],seed=k[3],rejections=0,
                                  original_WT=cost,filter_WT=cost))
        obs["common_events"] = from_start(obs)
        trials.append({field:obs[field] for field in (
            "method","size","topology","seed","rejections","common_events","original_WT","filter_WT")})
    assert len(trials)==400 and len(set(map(key,trials)))==len(trials)
    return dict(unit="method/workload", branches=out, from_start=trials,
                seed_count=len({r["seed"] for r in out}), original_attempts=len(ledger),
                original_rejections=sum(x["rejections"] for x in out))


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        os.environ["COGUARD_OUTPUT"]=work
        print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
