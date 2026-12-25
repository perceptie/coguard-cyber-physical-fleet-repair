"""Two local interventions in the public 3A simulator and a deterministic example.

Run from a disposable CPU copy of the pinned release. Only the original path
drives later choices. A copy at INSTALL stops on entry to PREPARE. A copy at
the last COMMIT has no further orders or decisions. No times are estimated.
"""
from contextlib import ExitStack
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not __debug__:
    raise SystemExit("Run with assertions enabled.")
from replay_controls import check_frozen, root  # sets paths and CPU environment
from coguard.forecast import forecast
from coguard.instances import EPS, Robot, Row, Task, Timing, make_public
from coguard.simulator import Floor, initial_snapshot


def wt(floor):
    assert all(t is not None for t in floor.finishes)
    return sum(w * max(0., t - d) for w, t, d in zip(floor.weights, floor.finishes, floor.deadlines))


def witness(length):
    """Two teams and two stations. The edit affects only job 6 at station B."""
    assert length > 1
    home = (0, 0, 1, 1, 0, 1, 1)
    durations = (5., 1., 1., 4., float(length), 1., 1.)
    pred = ((), (), (), (2,), (3,), (3,), (3,))
    ranks = (0, 4, 0, 3, 1, 6, 7)
    tasks = [Task(s, (0, 1), durations[i], pred[i], 1., 6. if i in (1, 6) else length + 100.)
             for i, s in enumerate(home)]
    robots = [Robot(i % 2, 1., i // 2) for i in range(4)]
    rows = [Row(k, (2*s, 2*s+1)) for k, s in zip(ranks, home)]
    p = make_public([(0., 0.), (1., 1.)], robots, tasks, rows, 1., 1.)
    snap = initial_snapshot(p)
    proposal = snap.plan[:-1] + (Row(5, (2, 3)),)
    incumbent = Floor(p, snap, durations)
    incumbent.run()
    f = Floor(p, snap, durations)
    tm = Timing(c=0., g=0., w_wait=2./p.median, delta_phase=.5)
    f.begin(proposal, "optimistic", (), tm, inst=0., prep=2.)
    cuts = []
    validate = f.validate

    def record():
        x = f.snapshot()
        before = forecast(p, x, snap.plan).wt
        after = forecast(p, x, proposal).wt
        answer = validate()
        assert answer == (proposal, True)
        assert (x.reservations, before, after) == ((1, 5), length + 1, length)
        assert not (set(f.resources[1]) & (f.selected | f.participant))
        cuts.append([x.now, list(x.reservations), before, after])
        return answer

    with patch.object(f, "validate", record):
        f.run()
    assert [c[0] for c in cuts] == [2., 3.] and f.epoch == 1
    assert wt(incumbent) == 1. and wt(f) == length
    assert incumbent.finishes[1] == 6. and f.finishes[1] == length + 6.
    return dict(length=length, checks=cuts, keep_WT=wt(incumbent), publish_WT=wt(f),
                starts_keep=incumbent.starts, starts_publish=f.starts)


def fork(f):
    """Keep the queue, event sequence, durations, calendar and reservations."""
    omit = {id(f.p): f.p, id(f.events): [], id(f.pairs): []}
    if f.hook is not None:
        omit[id(f.hook)] = None
    b = deepcopy(f, omit)
    b.log = b.collect_pairs = False
    assert b.hook is None and b.queue == f.queue and b.snapshot() == f.snapshot()
    return b


class AtPrepare(Exception):
    pass


def at_prepare(floor, mask):
    """Keep even the acquisition callbacks. Only their selected holds are masked."""
    b = fork(floor)
    grants = []

    def empty(resources, category):
        assert category == "selected"
        grants.extend(resources)

    def stop():
        raise AtPrepare

    if mask:
        b.guard = empty
    b.prepare = stop
    try:
        b.run()
    except AtPrepare:
        assert b.now == floor.tx["prep"] and b.tx == floor.tx
        assert not b.participant
        if mask:
            assert tuple(grants) == floor.tx["guards"] and not b.selected
        else:
            assert b.selected == set(floor.tx["guards"])
        return b.snapshot(), b.validate()
    raise AssertionError("PREPARE missing")


def last_wave(floor, commit, rows):
    """A publishes. B retains the current plan. C also drops reservations."""
    assert not floor.waiting and not any(e[3] == "wave" for e in floor.queue)
    state = floor.snapshot()
    predicted_old = forecast(floor.p, state, floor.plan).wt
    predicted_new = forecast(floor.p, state, rows).wt
    assert predicted_new - predicted_old <= EPS
    costs = {}
    for action in ("publish", "keep", "clear"):
        b = fork(floor)
        if action == "publish":
            commit(b)
            assert b.plan == rows and b.epoch == state.epoch + 1 and not b.reserved
        else:
            if action == "clear":
                b.reserved.clear()
            # No hook means that closing without a commit cannot cause a retry.
            b.close(False)
            assert b.plan == state.plan and b.epoch == state.epoch
        assert not b.selected and not b.participant and not b.waiting and b.tx is None
        assert tuple(b.legs) == state.legs and b.now == state.now
        b.run()
        assert tuple(b.weights) == state.weights and tuple(b.deadlines) == state.deadlines
        costs[action] = wt(b)
    return dict(at_commit=state.now, old_forecast=predicted_old,
                new_forecast=predicted_new, **costs)


def audit():
    from coguard_v2 import jsa_suite as suite
    suite.environment()
    methods = ("always_guard", "coguard2_g")

    def key(r):
        return (r["method"], int(r["seed"]), r["size"], r["topology"])

    with (root / "data/exp3_ablation_episodes.csv").open(newline="") as fh:
        frozen = {key(r): r for r in csv.DictReader(fh) if r["method"] in methods}
    with (root / "supplementary/start_audit.csv").open(newline="") as fh:
        ledger = {key(r)+(int(r["wave"]), int(r["retry"])): r for r in csv.DictReader(fh)}
    assert (len(frozen), len(ledger)) == (400, 1216)
    original_install, original_prepare, original_commit = Floor.install, Floor.prepare, Floor.commit
    records = []

    def install(f):
        nonlocal copies
        assert copies is None and f.tx["reconcile"] and f.tx["mode"] != "atomic"
        original_install(f)
        copies = at_prepare(f, False), at_prepare(f, True)

    def prepare(f):
        nonlocal copies
        (actual, decision), (masked, hypothetical) = copies
        copies = None
        tx = f.tx
        assert actual == f.snapshot() and decision == f.validate()
        edits = set(tx["changes"])
        assert actual.now == masked.now and actual.plan == masked.plan == tx["old"]
        saved = [i for i in edits if actual.starts[i] is None and masked.starts[i] is not None]
        lost = [i for i in edits if actual.starts[i] is not None and masked.starts[i] is None]
        stale = [i for i in edits if actual.starts[i] is not None]
        team = lambda i: tx["candidate"][i].team != tx["old"][i].team
        row = dict(method=case.method, seed=case.seed, size=case.size, topology=case.topology,
                   wave=tx["wave"], retry=tx["retry"], k=len(tx["guards"]),
                   edits=len(edits), stale=len(stale), stale_team=sum(map(team, stale)),
                   saved=len(saved), saved_team=sum(map(team, saved)), lost=len(lost),
                   lost_team=sum(map(team, lost)), unchanged=int(actual == masked),
                   prepare=int(decision[1]), masked_prepare=int(hypothetical[1]), committed=0)
        entry = ledger.pop(key(row)+(row["wave"], row["retry"]))
        assert (row["edits"], row["stale"], row["stale_team"]) == tuple(
            int(entry[name]) for name in ("edits", "started_at_prepare", "team_changes"))
        assert int(entry["retained"]) == (len(edits) - len(stale) if decision[1] else 0)
        assert decision[1] == (entry["outcome"] != "abort")
        if not tx["guards"]:
            assert actual == masked and decision == hypothetical
        batch.append(row)
        original_prepare(f)

    def commit(f):
        tx = f.tx
        row = batch[-1]
        assert (tx["wave"], tx["retry"]) == (row["wave"], row["retry"])
        rows, ok = f.validate()
        assert ok and row["prepare"] == 1
        row["committed"] = 1
        unedited = set(f.reserved).difference(tx["changes"])
        row["untouched"] = len(unedited)
        row["outside"] = sum(not (set(f.resources[i]) & f.participant) for i in unedited)
        if tx["wave"] == 2:
            row.update(last_wave(f, original_commit, rows))
        before = f.epoch
        original_commit(f)
        assert f.epoch == before + 1 and f.plan == rows

    copies = None
    with ExitStack() as stack:
        for name, method in (("install", install), ("prepare", prepare), ("commit", commit)):
            stack.enter_context(patch.object(Floor, name, method))
        for case in suite.core_cases():
            if case.exp != "exp3_ablation" or case.method not in methods:
                continue
            batch = []
            result = json.loads(suite.episode(case)[2])
            check_frozen(result, frozen.pop(key(result)))
            assert copies is None and len(batch) == result["commits"] + result["aborts"]
            assert sum(r["committed"] for r in batch) == result["commits"]
            assert all(r["committed"] == r["prepare"] for r in batch)
            final = [r for r in batch if "publish" in r]
            assert len(final) <= 1
            for row in final:
                assert row["publish"] == result["WT"]
            records.extend(batch)
    assert not ledger and not frozen
    return records


def summary(records):
    def compare(rows, a, b):
        diffs = [r[a] - r[b] for r in rows]
        return dict(n=len(rows), lower=sum(d < -1e-8 for d in diffs), ties=sum(abs(d) <= 1e-8 for d in diffs),
                    higher=sum(d > 1e-8 for d in diffs), mean_difference=fmean(diffs))
    data = {}
    for method in sorted({r["method"] for r in records}):
        rows = [r for r in records if r["method"] == method]
        committed = [r for r in rows if r["committed"]]
        last = [r for r in committed if r["wave"] == 2]
        partial = [r for r in last if r["stale"]]
        guarded = [r for r in rows if r["k"]]
        data[method] = dict(
            attempts=len(rows), guarded=len(guarded), max_k=max(r["k"] for r in rows),
            same_snapshot=sum(r["unchanged"] for r in guarded),
            saved_attempts=sum(r["saved"] > 0 for r in rows), saved_rows=sum(r["saved"] for r in rows),
            saved_teams=sum(r["saved_team"] for r in rows),
            lost_attempts=sum(r["lost"] > 0 for r in rows), lost_rows=sum(r["lost"] for r in rows),
            lost_teams=sum(r["lost_team"] for r in rows),
            prepare_helped=sum(r["prepare"] > r["masked_prepare"] for r in rows),
            prepare_hurt=sum(r["prepare"] < r["masked_prepare"] for r in rows),
            commits=len(committed), unedited_reserved=sum(r["untouched"] > 0 for r in committed),
            unedited_outside=sum(r["outside"] > 0 for r in committed),
            publish_keep=compare(last, "publish", "keep"), partial_keep=compare(partial, "publish", "keep"),
            clear_keep=compare(last, "clear", "keep"), publish_clear=compare(last, "publish", "clear"))
    return data


if __name__ == "__main__":
    examples = [witness(x) for x in (10, 1000)]
    with TemporaryDirectory() as scratch:
        os.environ["COGUARD_OUTPUT"] = scratch
        rows = audit()
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", newline="") as fh:
            columns = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(witnesses=examples, paths=summary(rows)), indent=2, allow_nan=False))
