"""Synthetic boundary checks on the unchanged release.

Run from a disposable replication tree after bash code/coguard_v2/build.sh.
The constructed inputs are not part of any experimental population.
"""
from math import inf, nextafter, ulp, ceil
from unittest.mock import patch
from pathlib import Path
import os
import sys
import json

if not __debug__:
    raise SystemExit("Do not disable assertions.")
base=Path.cwd()
sys.path[0:0] = [str(base/"code"),str(base/"supplementary")]
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from coguard.instances import EPS, Robot, Row, Task, Timing, Private, Wave, make_public
from coguard.simulator import Floor, initial_snapshot
from coguard.formal import reconcile_suffix
from coguard.forecast import forecast
from coguard.audit import audit_trace, TraceViolation
from coguard_v2.arrays import Static, fast_reconcile
from coguard_v2 import coupled_motion as motion
from coguard_v2.lease_channel import Channel
import checked_cover as cover


def travel_case():
    durations=[6.00000000075,4.781391688102638]
    p=make_public([(0,0),(1,0)],
                  [Robot(0,10.,0),Robot(1,10.,0),Robot(1,10.,1)],
                  [Task(0,(0,1),durations[0],(),1.,40.),Task(1,(0,1),durations[1],(0,),1.,40.)],
                  [Row(1,(0,1)),Row(2,(0,2))])
    q=Private(durations,(Wave(1.5e-9,(),0.,((0,6.),)),Wave(durations[0],(),0.)))
    audit={}
    def inspect(public,snap,tm):
        if snap.now == durations[0]:
            assert snap.finishes[0]==snap.now and snap.starts[1] is None
            observed=motion.certified_bounds(f)
            estimate=Channel().p
            g=cover.build_repair_graph(public,snap,tm,pd=estimate,bounds=observed)
            changed = np.array([False,True])
            score = np.zeros(len(public.stations)+len(public.robots))
            plan = cover.fixed_cover(public,snap,tm,g,changed,score,lease="adaptive",pd=estimate)
            checked=cover.checked_cover(public,snap,tm,g,changed,score,plan,estimate)
            assert not plan and not checked
            edge=cover.horizon(public,snap,tm,0,estimate)
            audit.update(observation=snap.now,outage_end=snap.unavailable_until[0],
                         computed_lower=observed[1],horizon=edge+snap.now,nominal_cover=list(plan),
                         departure_tick=ceil((snap.now-EPS)/f.traffic.dt),
                         rounded_horizon_plus_tolerance=nextafter(edge+snap.now,inf)+EPS)
        # No attempted publication. Observe the installed schedule throughout.
        return snap.plan,"none",(),tm
    f=motion.make_floor(p,q,inspect,Timing(),("balanced","narrow",True))
    f.arm_channel(0,0.,"adaptive",Channel())
    f.run()
    audit.update(real_start=f.starts[1],shortfall=audit["computed_lower"]-f.starts[1])
    assert not any(x["event"]=="COMMIT" for x in f.events)
    assert audit["real_start"] < audit["horizon"] < audit["rounded_horizon_plus_tolerance"] < audit["computed_lower"]
    assert EPS < audit["shortfall"] < 1e-8
    return audit


def cost_case(scale,mode):
    tasks=[Task(0,(0,),3.,(),1.,4.-ulp(scale)), Task(0,(0,),1.,(),1.,12.),
           Task(1,(0,),scale,(),1.,0.)]
    p=make_public([(0,0),(1,0)],[Robot(0,1.,i) for i in (0,1)],tasks,
                  [Row(1,(0,)),Row(2,(0,)),Row(1,(1,))])
    old=p.initial_plan
    new=(Row(3,(0,)),)+old[1:]
    snap=initial_snapshot(p)
    a=forecast(p,snap,old).wt
    b=forecast(p,snap,new).wt
    assert a==scale and b==nextafter(a,inf)
    py=reconcile_suffix(p,snap,old,new,set())
    native=fast_reconcile(Static(p),snap,old,new,set())
    assert py[:2]==native[:2] and py[1]==(b-a<=EPS)
    tm=Timing(c=0.,g=0.,delta_phase=0.,w_wait=0.,max_retries=0)
    def proposal(p,s,t):
        return new,mode,(),t
    live=Floor(p,snap,[t.nominal for t in tasks],(Wave(0.,(),0.),),proposal,tm)
    live.run()
    accepted=any(x["event"]=="COMMIT" for x in live.events)
    assert accepted==py[1]
    failure=None
    try:
        audit_trace(p,live.events,require_pairs=False)
    except TraceViolation as exc:
        failure=str(exc)
    assert (failure is not None) == ((b<=a+EPS) != accepted)
    if scale==1e7:
        assert not accepted and failure and ("spurious abort" in failure or "incorrect PREPARE" in failure)
    else:
        assert accepted and not failure
    return dict(old=a,new=b,delta=b-a,mode=mode,admitted=accepted,
                native_check=bool(native[1]),legacy_audit_issue=failure)



def redirect_boundary(strict):
    """One valid priority change with delivery just after a cell boundary."""
    p=make_public([(0,0),(1,0)],[Robot(0,10.,0)],
        [Task(s,(0,),1.,(),1.,100.) for s in (1,0)], [Row(i,(0,)) for i in (1,2)])
    q=Private([1.,1.],(Wave(1.45295445730128,(1,),0.),))
    def change(p,snap,tm):
        return (snap.plan[0],Row(0,(0,))),"optimistic",(),tm
    f=motion.make_floor(p,q,change,Timing(c=0,g=0,w_wait=0),("balanced","narrow",True))
    f.arm_channel(4,0.,4.,Channel())
    points={}
    redirect=motion.Traffic.redirect
    def trace(traffic,r,dst,job,epoch,now):
        old=traffic.legs[r]
        before=list(old.cells)
        exact=ceil(now/traffic.dt)
        # The original routine reads EPS only for the first replaceable tick.
        with patch.object(motion,"EPS",0. if strict else EPS):
            end=redirect(traffic,r,dst,job,epoch,now)
        assert end is not None
        new=traffic.legs[r]
        points.update(receipt=now,strict_tick=exact,boundary=new.begin,
                      retained=old.cells[-1],authorized=before[exact-old.begin],
                      next_cell=new.cells[1],previous=before[exact-old.begin-1])
        return end
    with patch.object(motion.Traffic,"redirect",trace):
        f.run()
    result=f.traffic.audit(f.now)
    assert not any(result[k] for k in ("fixed_obstacle","vertex","edge_swap","deadlocks"))
    points.update(start=f.starts[1],WT=sum(w*max(0.,t-d) for w,t,d in zip(f.weights,f.finishes,f.deadlines)))
    return points

def calendar_case():
    """A job behind an unfinished predecessor advances the whole resource calendar."""
    from dataclasses import replace
    old=(Row(1,(0,)),Row(4,(1,)),Row(2,(1,)))
    new=(old[0],Row(1,(1,)),old[2])
    p=make_public([(0,0),(1,0)],[Robot(0,10.,0),Robot(0,10.,1)],
        [Task(0,(0,),5.,(),1.,100.),Task(1,(0,),1.,(0,),1.,100.),
         Task(1,(0,),1.,(),1.,1.)], list(old))
    snap=replace(initial_snapshot(p),starts=(0.,None,None))
    a,b=(forecast(p,snap,plan) for plan in (old,new))
    assert a.order==[2,1] and b.order==[1,2] and a.ends[2]==1. and b.ends[2]==7.
    assert a.wt==0. and b.wt==6.
    py=reconcile_suffix(p,snap,old,new,{0})
    native=fast_reconcile(Static(p),snap,old,new,{0})
    assert not py[1] and not native[1]
    return dict(old=a.wt,new=b.wt,order=[a.order,b.order],ends=[a.ends,b.ends],
                admitted=bool(py[1]),native_check=bool(native[1]))


def check_redirect():
    rounded, strict = redirect_boundary(False), redirect_boundary(True)
    assert rounded["receipt"]==strict["receipt"] and strict["boundary"]==rounded["boundary"]+1
    assert rounded["retained"]==strict["previous"] and rounded["next_cell"]!=strict["retained"]
    assert rounded["authorized"]==strict["authorized"]==strict["retained"]
    assert rounded["start"]<strict["start"] and rounded["WT"]<strict["WT"]
    return dict(frozen_rule=rounded,exact_cut=strict)


if __name__=="__main__":
    print(json.dumps({"travel":travel_case(),"redirect":check_redirect(),"calendar":calendar_case(),
                      "cost":[cost_case(scale,mode) for scale in (1e6,1e7) for mode in ("atomic","optimistic")]},
                     indent=2,allow_nan=False))
