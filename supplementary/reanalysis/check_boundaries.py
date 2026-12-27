"""Post hoc checks. Run from a clean CPU replica with the release's C++17 library.
The published policy always controls the simulator. Secondary checks inspect copies.
"""
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from math import inf, nextafter
from pathlib import Path
import csv
import json
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not __debug__:
    raise SystemExit("Do not disable assertions.")
root = Path.cwd()
sys.path[:0] = [str(root/"code"), str(root/"supplementary")]
if not (root/"code/coguard_v2/lib_coguard_v2.so").is_file():
    raise SystemExit("Run the CPU build from the root of a copy of the release.")
os.environ.update(COGUARD_TRAINING=str(root/"checkpoints"), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                  CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
import checked_cover as cc
from coguard.forecast import forecast
from coguard.instances import EPS, Robot, Row, Task, Timing, make_public, valid_plan
from coguard.simulator import Floor, initial_snapshot
from coguard_v2 import hgat_v2, lease_channel as lc
from coguard_v2.arrays import Static


def small():
    from coguard_v2.publication_statistics import pratt
    v = ((0, 0, 0), (0, 1, 1, -3), (-2, 1, 2, 0, -1), (1,)*10)
    for data in v:
        mags = list(map(abs, data))
        ranks = [sum(k <= n for k in mags)+sum(k < n for k in mags)+1 for n in mags]
        vals = [r for n, r in zip(data, ranks) if n]
        score = abs(sum(int(np.sign(n))*r for n,r in zip(data,ranks)))
        p = sum(abs(sum(a*b for a,b in zip(s,vals))) >= score
                for s in product([-1,1],repeat=len(vals))) / 2**len(vals)
        assert p == pratt(np.array(data,dtype=float))
        print("Pratt exact enumeration", data, p)
    from coguard.formal import reconcile_suffix
    # Two ready jobs, identical team and location. The only change is the priority.
    p=make_public([(0,0)],[Robot(i,1.,0) for i in (0,1)],
        [Task(0,(0,1),duration,(),1.,due) for duration,due in ((1.,1.),(10.,100.))],
        [Row(prio,(0,1)) for prio in (1,4)])
    at=initial_snapshot(p)
    assert forecast(p,at,at.plan).wt==0.
    for a,b,expected in [(3,4,0.),(1,2,0.),(3,2,10.)]:
        target=tuple(Row(prio,(0,1)) for prio in (a,b))
        rows,ok,stats=reconcile_suffix(p,at,at.plan,target,set())
        assert stats["forecast_delta"]==expected and ok==(expected==0.)
        assert rows==(target if ok else at.plan)
        print("Priority edits",(a,b),"WT increase",expected,"admitted",ok)
    base = 1e7
    adj = nextafter(base, inf)
    assert adj - base > EPS and adj <= base+EPS
    print("Next binary64 value", base, adj, adj-base, "two threshold expressions differ")
    for roles in ((0,1), (0,0)):
        p = make_public([(0,0)], [Robot(role,1.,0) for role in roles],
                        [Task(0,roles,10.,(),1.,40.)],[Row(8,(0,1))])
        static = Static(p)
        for team, ok in (((0,1),True), ((1,0),True), ((0,0),False)):
            candidate = (Row(8,team),)
            assert valid_plan(p,candidate) == ok
            assert static.legal(*static.pack(candidate)) == ok
        print("Team equality and role multiset verified",roles)
    p=make_public([(0,0),(1,0)],[Robot(0,1.,i) for i in range(2)],
                  [Task(i,(0,),10.,(),1.,40.) for i in range(2)],[Row(8,(i,)) for i in range(2)])
    snap=replace(initial_snapshot(p),unavailable_until=(10.,30.66032861))
    tm = Timing()
    estimate=lc.Channel().p
    graph=hgat_v2.build_repair_graph(p,snap,tm,pd=estimate)
    pd=float(graph.context[10])
    inputs = p,snap,tm,graph,np.array([True,True])
    scores=np.zeros(len(p.robots)+len(p.stations))
    guards=hgat_v2.fixed_cover(*inputs,scores,lease="adaptive",pd=pd)
    x,y = [cc.horizon(p,snap,tm,len(guards),q) for q in (pd,estimate)]
    assert len(guards)==1 and x+EPS<graph.lower[1]<=y
    assert not cc.uncovered(*inputs,guards,pd) and cc.uncovered(*inputs,guards,estimate)==(1,)
    assert len(cc.checked_cover(*inputs,scores,guards,estimate))==2
    print("Hypothetical screen",x,"<",graph.lower[1],"<=",y,"completion with issuance estimate verified")


def starts():
    import audit_starts
    from coguard_v2 import jsa_suite
    actual = Floor.validate
    original = jsa_suite.episode
    counters = {"always_guard":Counter(), "coguard2_g":Counter()}
    current = active_case = None
    refusals = []
    by_attempt = {}
    def track(case,*a,**kw):
        nonlocal current, active_case
        active_case = case
        assert not by_attempt
        current = counters[case.method]
        return original(case,*a,**kw)
    def check(self):
        snap,tx = self.snapshot(),self.tx
        old,proposed = tx["old"],tx["candidate"]
        assert tx["epoch"]==snap.epoch and old==snap.plan and valid_plan(self.p,proposed)
        rows=tuple(b if s is None else a for a,b,s in zip(old,proposed,snap.starts))
        assert valid_plan(self.p,rows)
        active=rows!=old
        old_wt=forecast(self.p,snap,old).wt
        new_wt=forecast(self.p,snap,rows).wt
        table=actual(self)
        admit=active and new_wt-old_wt<=EPS
        assert table==(rows if admit else old,admit)
        if not admit:
            index=(tx["wave"],tx["retry"])
            refusals.append(dict(method=active_case.method,size=active_case.size,topology=active_case.topology,
                                 seed=active_case.seed,wave=index[0],retry=index[1],
                                 cut="commit" if index in by_attempt else "prepare",
                                 remaining=sum(x!=y for x,y in zip(rows,old)),
                                 prior_forecast=old_wt,revised_forecast=new_wt,
                                 reason="cost" if active else "no edits"))
        # A started job with a changed team vetoes the whole proposal.
        # All other conditions, including a nonempty residual set and the gain test, remain.
        may_restore = all(s is None or x.team == y.team for s,x,y in zip(snap.starts,old,proposed))
        by_attempt.setdefault((tx["wave"],tx["retry"]),[]).append(bool(may_restore and admit))
        current["validation_cuts"]+=1
        current["threshold_disagreements"]+=int(active and (new_wt<=old_wt+EPS)!=admit)
        return table
    classify=audit_starts.classify
    def check_events(events):
        started=set()
        for e in events:
            if e["event"]=="START":
                started.add(e["task"])
            if e["event"]=="OBSERVE":
                tx=e
            if e["event"]=="COMMIT":
                edits=[i for i in tx["changes"] if i in started]
                teams=[i for i in edits if tx["old"][i].team!=tx["candidate"][i].team]
                flips=[i for i in teams if set(tx["old"][i].team)==set(tx["candidate"][i].team)]
                changed=[i for i in tx["changes"] if i not in started]
                operational=[i for i in changed if tx["old"][i].priority!=tx["candidate"][i].priority or
                             set(tx["old"][i].team)!=set(tx["candidate"][i].team)]
                current["commits"]+=1
                current["restored_team_tuples"]+=len(teams)
                current["same_members_restored"]+=len(flips)
                current["restored_membership_changes"]+=len(teams)-len(flips)
                current["commits_with_restored_membership_changes"]+=int(len(teams)>len(flips))
                current["retained_order_only"]+=len(changed)-len(operational)
                current["order_only_commits"]+=int(not operational)
        for record in classify(events):
            cuts=by_attempt.pop((record["wave"],record["retry"]))
            yes=len(cuts)==2 and all(cuts)
            assert yes==(record["outcome"]!="abort" and record["team_changes"]==0)
            current["priority_only_commits"]+=int(yes)
            yield record
        assert not by_attempt
    with patch.object(Floor,"validate",check),patch.object(jsa_suite,"episode",track),patch.object(audit_starts,"classify",check_events):
        ledger=audit_starts.replay()
    expected=list(csv.DictReader((root/"supplementary/start_audit.csv").open()))
    assert [{k:str(v) for k,v in e.items()} for e in ledger]==expected
    print("Starts and costs",json.dumps(counters,sort_keys=True))
    print("Refusals",json.dumps(refusals,sort_keys=True,allow_nan=False))


def adaptive():
    import audit_adaptive as base
    from coguard_v2.jsa_suite import core_cases, environment, episode
    from coguard_v2.jsa_design import extension_cases
    environment()
    refs=base.reference_rows()
    original=hgat_v2.admit
    fixed=hgat_v2.fixed_cover
    total=Counter()
    decisions=[]
    def check(*args, **kwargs):
        pending=[]
        record=admissions.pop(0)
        def inspect(p,snap,tm,graph,changed,scores,all_changes=False,lease=None,pd=0.):
            assert not all_changes and lease=="adaptive" and tm.ms_per_unit is None
            params=p,snap,tm,graph,changed
            guards=fixed(*params,scores,lease=lease,pd=pd)
            raw=record["p"]
            assert snap.now==record["at"] and pd==float(np.float32(raw))
            # Also catch a changed screen for a fixed candidate covering set.
            short=cc.uncovered(*params,guards,pd)
            full=cc.uncovered(*params,guards,raw)
            limit=[cc.horizon(p,snap,tm,len(guards),q) for q in (pd,raw)]
            total["different_limits"]+=int(limit[0]!=limit[1])
            total["different_membership"]+=int(not np.array_equal(
                changed & (graph.lower<=limit[0]+EPS), changed & (graph.lower<=limit[1]+EPS)))
            total["different_uncovered"]+=int(short!=full)
            extra=cc.checked_cover(*params,scores,guards,raw)
            assert not cc.uncovered(*params,extra,raw)
            pending.append((guards,short,full,extra,pd,limit))
            return guards
        with patch.object(hgat_v2,"fixed_cover",inspect):
            action, gate = original(*args,**kwargs)
        (guards,short,full,extra,pd,limit),=pending
        issued=() if case.method=="coguard2_lease_opt" else action[2]
        assert len(issued)==record["k"]
        assert lc.risk_lease(record["p"],len(issued),args[2],args[0].median)[1]==record["lease"]
        total["candidates"]+=1
        total["gate_cover"]+=int(int(gate[2])==2)
        total["issued_positive_count"]+=int(bool(issued))
        total["issued_cover_mode"]+=int(int(gate[2])==2 and case.method!="coguard2_lease_opt")
        other,other_gate=action,gate
        if full:
            total["incomplete_at_full_precision"]+=1
            total["missed_rows"]+=len(full)
            total["incomplete_cover_chosen"]+=int(int(gate[2])==2)
            total["positive_guard_count_on_miss"]+=int(bool(issued))
            with patch.object(hgat_v2,"fixed_cover",return_value=extra):
                other,other_gate=original(*args,**kwargs)
            total["action_changes"]+=int(action!=other or int(gate[2])!=int(other_gate[2]))
        def ids(x):return list(map(int,x))
        decisions.append(dict(key=base.case_key(ref), index=original_count-len(admissions)-1,
                              at=record["at"], p_policy=pd,p_issue=record["p"],lease=record["lease"],
                              h_policy=limit[0],h_issue=limit[1],guards=ids(guards),
                              missing_policy=ids(short),missing_issue=ids(full),completed=ids(extra),
                              mode=int(gate[2]), request=ids(action[2]), issued=ids(issued),
                              mode_after=int(other_gate[2]), request_after=ids(other[2]),
                              action_changed=(action!=other or int(gate[2])!=int(other_gate[2]))))
        return action,gate
    with patch.object(hgat_v2,"admit",check):
        for it in (core_cases(),extension_cases()):
            for case in it:
                if case.method not in base.COHORTS.get(case.exp,()): continue
                ref=refs.pop(base.case_key(asdict(case)))
                admissions=json.loads(ref["admissions"])
                original_count=len(admissions)
                got=json.loads(episode(case)[2])
                base.validate_episode(got,ref)
                assert not admissions
                total["episodes"]+=1
    assert not refs and total["episodes"]==1240 and total["candidates"]==5700
    assert len(decisions)==total["candidates"]
    if len(sys.argv)>2:
        with Path(sys.argv[2]).open("x") as f:
            for d in decisions:
                print(json.dumps(d,allow_nan=False,separators=(",",":")),file=f)
    print("Adaptive candidates",json.dumps(total,sort_keys=True))


if __name__=='__main__':
    with TemporaryDirectory() as scratch:
        os.environ["COGUARD_OUTPUT"]=scratch
        {"small":small,"starts":starts,"adaptive":adaptive}[sys.argv[1]]()
