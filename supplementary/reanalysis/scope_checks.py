"""Measure edit scope, participant holds, rollout actions and search gates.

Run from a disposable CPU build of the released tree. This script does not
change decisions or clocks. The all-pending gate is tested only at logged
starts. Search entry clocks are not present for the skipped decisions.
"""
import csv
import json
import os
from collections import Counter
from math import isclose, ceil
from tempfile import TemporaryDirectory
from unittest.mock import patch
import replay_controls as rc
from coguard import simulator
from coguard.simulator import Floor
from coguard.formal import compute_active_race_set, solve_direct_cover
from clock_checks import clock_checks

if not __debug__:
    raise RuntimeError("Enable assertions")


def cases(suite, exp, methods, on_case=None):
    def key(x):
        return x["method"], x["size"], x["topology"], int(x["seed"])
    with (rc.root / "data" / (exp+"_episodes.csv")).open(newline="") as f:
        rows = [x for x in csv.DictReader(f) if x["method"] in methods]
    expected = {key(x): x for x in rows}
    assert len(rows) == len(expected)
    for case in suite.core_cases():
        if case.exp == exp and case.method in methods:
            if on_case is not None:
                on_case(case.method)
            row = json.loads(suite.episode(case)[2])
            rc.check_frozen(row, expected.pop(key(row)))
            yield row
    assert not expected


def cover_at_observation(f, snap, tx):
    """Hold time and old teams fixed. Never feed a new count back into prepare."""
    p, h = f.p, tx["prep"]
    assert snap.plan == tx["old"] and snap.now <= tx["inst"] <= h
    early, slack = compute_active_race_set(p, snap, None, h)
    edits = set(tx["changes"])
    frontier, _ = compute_active_race_set(p, snap, tx["candidate"], h)
    assert set(slack) == {i for i,t in enumerate(snap.starts) if t is None} and frontier == early & edits
    edges = {i:p.resources(i, snap.plan[i]) for i in edits | early}
    def masks(ids):
        return [sum(1 << r for r in edges[i]) for i in sorted(ids)]
    def optimal(ids):
        family = [edges[i] for i in sorted(ids)]
        answer = solve_direct_cover(family, method="exact")
        assert all(set(answer).intersection(edge) for edge in family)
        return list(answer)
    assert all(set(tx["guards"]).intersection(edges[i]) for i in frontier)
    return dict(h=h, issued=list(tx["guards"]), both=masks(frontier),
                edits_only=masks(edits-early), early_only=masks(early-edits),
                covers={name:optimal(ids) for name,ids in
                        (("frontier",frontier), ("all_edits",edits), ("all_early",early))})


def edit_scope(suite):
    records, batch = [], []
    begin, prepare = Floor.begin, Floor.prepare
    method = None
    def select(label):
        nonlocal method
        method = label
    def log_start(f, *args, **kwargs):
        before = f.snapshot()
        free = set(f.pending)
        assert free == {i for i,t in enumerate(f.starts) if t is None}
        begin(f,*args,**kwargs)
        t = f.tx
        edits = set(t["changes"])
        assert edits and edits <= free
        if t["wave"] == t["retry"] == 0:
            assert f.epoch == 0 and f.plan == f.p.initial_plan
            assert all(x.priority == 8 for x in f.plan)
        batch.append(dict(wave=t["wave"], retry=t["retry"], pending=len(free), edits=len(edits),
                          team_edits=sum(f.plan[i].team != t["candidate"][i].team for i in edits)))
        batch[-1].update(robots=len(f.p.robots),station_count=len(f.p.stations))
        if method == "always_guard":
            batch[-1]["cover"] = cover_at_observation(f, before, t)
    def log_fence(f):
        item = batch[-1]
        t = f.tx
        edits = set(t["changes"])
        keep = edits & f.pending
        rows, ok = f.validate()
        assert not f.participant
        if ok:
            a = {r for i in keep for plan in (f.plan,rows) for r in f.p.resources(i,plan[i])}
            u = {len(f.p.robots)+f.p.tasks[i].station for i in keep}
            assert all(u.intersection(f.p.resources(i,f.plan[i])) for i in keep)
            assert {r for r in a if r >= len(f.p.robots)} == u
        prepare(f)
        assert f.participant == (a if ok else set())
        item.update(positive=bool(ok), participants=len(f.participant), stations=len(u) if ok else 0,
                    modeled_hold=len(f.participant)*2*t["timing"].delta_phase)
    # At reliable-link G decisions, reconstruct the mode and resource from
    # the incumbent teams, current job weights, lower bounds and raw scores.
    import numpy as np
    from coguard_v2 import hgat_v2 as model
    from coguard.instances import EPS
    admit = model.admit
    choices = []
    def verify_gate(p,snap,tm,g,plan,out,rng,ablation,teacher=None,lease=None):
        action, gate = admit(p,snap,tm,g,plan,out,rng,ablation,teacher,lease)
        if method!="coguard2_g":
            return action,gate
        assert ablation=="full" and teacher is None and rng is None and g.context[10]==0
        feats, legal, mode, allowed, chosen, penalty = gate
        pending = {i for i,t in enumerate(snap.starts) if t is None}
        edited = {i for i in pending if snap.plan[i]!=plan[i]}
        h = tm.prep(p,snap.now+tm.c*p.median,1)-snap.now
        early = {i for i in pending if g.lower[i]<=h+EPS}
        q = edited & early
        urgent = {i for i in pending if snap.weights[i]>=10}
        ancestors = set(urgent)
        frontier = list(urgent)
        while frontier:
            task = frontier.pop()
            for pred in p.tasks[task].pred:
                if pred in pending and pred not in ancestors:
                    ancestors.add(pred)
                    frontier.append(pred)
        assert set(np.flatnonzero(g.task[:,14]))==ancestors
        nr = len(p.robots)+len(p.stations)
        denom = max(1,len(pending))
        def singleton_pool(tasks):
            return {r for i in tasks-urgent for r in p.resources(i,snap.plan[i])}
        def scores(pool):
            v = np.array([1,len(edited)/denom,len(q)/denom,len(q & ancestors)/denom,
                          len(pool)/nr],dtype=np.float32)
            flags = [True,bool(pool),bool(q)]
            raw = out[2] @ v
            winner = max((i for i,ok in enumerate(flags) if ok),key=lambda i:raw[i])
            return v,flags,winner
        pool = singleton_pool(q)
        features, flags, winner = scores(pool)
        assert np.array_equal(features,feats) and np.array_equal(flags,legal)
        assert set(np.flatnonzero(allowed))==pool and winner==mode and not np.any(penalty)
        if mode==1:
            assert chosen==max(sorted(pool),key=lambda i:out[3][i])
            assert action[2]==(chosen,)
        elif mode==0:
            assert chosen==-1 and not action[2]
        # Sensitivity only: enlarge the singleton pool, retaining q in the
        # other features. No altered action enters either simulator.
        wide = singleton_pool(early)
        assert pool<=wide
        choices.append(dict(mode=int(mode),pool=sorted(pool),selected=list(map(int,action[2])),
                            extra=sorted(wide-pool),wide_mode=scores(wide)[-1]))
        return action,gate
    with (patch.object(Floor,"begin",log_start), patch.object(Floor,"prepare",log_fence),
          patch.object(model,"admit",verify_gate)):
        for r in cases(suite, "exp3_ablation", {"coguard2_g","always_guard"}, select):
            assert len(batch) == r["commits"]+r["aborts"]
            assert sum(x["positive"] for x in batch)==r["commits"]
            assert isclose(sum(x["modeled_hold"] for x in batch),r["RT_participant"],abs_tol=1e-8)
            assert [x["wave"] for x in batch if not x["retry"]] == [0,1,2]
            if method=="coguard2_g":
                assert len(choices)==len(batch)
                for obs,gate in zip(batch,choices):
                    obs["gate"]=gate
                choices.clear()
            else:
                assert not choices
            for item in batch:
                item.update({k:r[k] for k in ("method","size","topology","seed")})
                records.append(item)
            batch.clear()
    return records


def rollout_scope(suite):
    original = simulator.rollout_costs
    sizes = Counter()
    def count(p,s,actions,rng,k):
        signatures = {(a[0],a[1],tuple(a[2])) for a in actions}
        assert len(signatures) == len(actions)
        sizes[len(actions),len({a[0] for a in actions}),k] += 1
        return original(p,s,actions,rng,k=k)
    with patch.object(simulator,"rollout_costs",count):
        done = list(cases(suite,"exp1_main",{"rollout_mpc"}))
    return dict(episodes=len(done),scores=[dict(actions=a,plans=p,draws=k,count=n)
                                           for (a,p,k),n in sorted(sizes.items())])


def route_scope(suite):
    """Compare the complete old path through ceil(receipt / tick) on every accepted turn."""
    from coguard_v2.coupled_motion import Traffic
    original = Traffic.redirect
    records, batch = [], []
    def inspect(traffic, r, dest, task, epoch, now):
        old = traffic.legs[r]
        prefix = list(old.cells)
        j = ceil(now/traffic.dt)
        end = original(traffic, r, dest, task, epoch, now)
        if end is not None:
            new = traffic.legs[r]
            assert old.end == new.begin == j
            assert old.cells == prefix[:j-old.begin+1] and old.cells[-1] == new.cells[0]
            batch.append(dict(robot=r,task=task,epoch=epoch,received=now,dt=traffic.dt,
                              tick=j,cell=new.cells[0]))
        return end
    with patch.object(Traffic,"redirect",inspect):
        for row in cases(suite,"exp7_coupled_narrow_aisle",{"coguard2_full"}):
            assert len(batch)==row["redirects"]
            records.append(dict(size=row["size"],topology=row["topology"],seed=row["seed"],
                                packets=row["redirect_packets"],dropped=row["redirect_drops"],
                                accepted=list(batch)))
            batch.clear()
    return records


def clock_scope():
    rows = []
    def record(seed,topology,clock,event,b,pending,edited,all_bound,edited_bound,receipt):
        assert 0 < edited <= pending and all_bound <= edited_bound
        r = dict(seed=seed,topology=topology,clock=clock,wave=event[0],retry=event[1],
                 pending=pending,edited=edited,all_bound=all_bound,edited_bound=edited_bound)
        if b is not None:
            assert (edited_bound-b["start"])*clock>5.5
            r.update(start=b["start"],receipt=receipt,union_bound=b["deadline"],
                     admits_all_pending=(all_bound-b["start"])*clock>5.5)
        rows.append(r)
    runs = clock_checks(record)
    assert len(rows)==runs["installs"]
    assert len(runs["searches"])==sum("start" in r for r in rows)
    return rows


def matched_orders(suite):
    """Fix first-wave membership and deadlines. Keep all later events in both runs."""
    from coguard.instances import EPS,Timing
    from coguard.lns_baseline import dynamic_rec
    from coguard_v2 import publication_core as core
    from coguard_v2.instances_v2 import generate_instance
    results=[]
    for case in suite.core_cases():
        if case.exp!="exp3_ablation" or case.method!="coguard2_g":
            continue
        p,private=generate_instance(case.seed,case.size,case.topology,case.disturbance,
                                    tail=case.tail,held_out=True)
        tm=Timing(c=case.c,w_wait=case.w_wait)
        condition=None
        for name in ("G","calendar"):
            plan0=None
            for rule in ("default","staged","immediate"):
                policy=core.controller(case.method,case.seed) if name=="G" else dynamic_rec
                first=[]
                def act(public,snap,timing):
                    proposal=policy(public,snap,timing)
                    plan,mode,_,out=proposal
                    if not first:
                        first.append((snap,plan,out))
                    if rule=="default" or mode=="none":
                        return proposal
                    assert plan!=snap.plan and mode in ("selective","optimistic")
                    return plan,"optimistic" if rule=="staged" else "atomic",(),out
                f=Floor(p,simulator.initial_snapshot(p),private.actual_durations,
                        private.waves,act,tm,collect_pairs=False)
                f.run()
                row=simulator.audit_trace(p,simulator.Result(f.events,{},f.pairs),require_pairs=False)
                assert row["audit_pass"] and row["completed"]==len(p.tasks)
                assert all(row[k]==0 for k in ("guard_bypasses","occupancy_overlaps",
                                               "precedence_violations","invalid_commits"))
                ((snap,plan,timing),)=first
                if plan0 is None:
                    plan0=plan
                if condition is None:
                    condition=snap,timing
                assert (snap,timing)==condition and plan==plan0
                early=[i for i,w in enumerate(snap.weights) if w>=10]
                urgent=[i for i,w in enumerate(f.weights) if w>=10]
                assert early and set(early)<=set(urgent) and all(snap.starts[i] is None for i in early)
                on_time=[i for i in urgent if f.finishes[i]<=f.deadlines[i]+EPS]
                assert len(urgent)==row["urgent_count"] and len(on_time)/len(urgent)==row["urgent_on_time_rate"]
                assert all(f.deadlines[i]<=snap.deadlines[i] for i in early)
                fixed=[i for i in early if f.finishes[i]<=snap.deadlines[i]+EPS]
                results.append(dict(seed=case.seed,size=case.size,topology=case.topology,
                                    planner=name,rule=rule,first=early,urgent=urgent,
                                    first_due=[snap.deadlines[i] for i in early],
                                    first_finish=[f.finishes[i] for i in early],
                                    revised_due=[f.deadlines[i] for i in early],
                                    first_on_time=fixed,on_time=on_time,
                                    WT=row["WT"],RT_total=row["RT_total"],commit_rate=row["commit_rate"]))
    assert len(results)==1200
    return results


if __name__=="__main__":
    with TemporaryDirectory() as scratch:
        os.environ["COGUARD_OUTPUT"] = scratch
        from coguard_v2 import jsa_suite as suite
        suite.environment()
        result = dict(attempts=edit_scope(suite), rollout=rollout_scope(suite), clocks=clock_scope(),
                      paths=route_scope(suite), orders=matched_orders(suite))
    print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2))
