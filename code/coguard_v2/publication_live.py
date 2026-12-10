"""Two persistent CPU coordinators, one forked real-clock executor per active coordinator."""
from dataclasses import replace
import hashlib
import multiprocessing as mp
import os
import sys
import time
import traceback
import numpy as np
import torch
from coguard.hgat_repair import host_scores
from coguard.kinematic_2d import make_kinematic_instance, extract_2d_trajectories
from coguard.live_multiprocess import _LiveFloor, replay_recorded_arrivals
from coguard.simulator import initial_snapshot
from .instances_v2 import Timing
from .hgat_v2 import build_repair_graph, admit
from .batch_decoder import greedy_plan, focused_burst
from .publication_core import controller, network
from .publication_suite import db_open, pending, evaluate, initialize, resource, store_row

class OriginPipe:
    def __init__(self, pipe):
        self.pipe=pipe
    def send(self, item):
        self.pipe.send((*item,self.origin) if item[0]=="SNAPSHOT" else item)
    def __getattr__(self, name):
        return getattr(self.pipe,name)

def executor(child, p, q, fmap, tm):
    try:
        initialize()
        link=OriginPipe(child)
        f=_LiveFloor(p,q,fmap,tm,link,90.)
        link.origin=f.origin
        f.run()
        poses=f.sampler.finish(f.events[-1]["t"])
        child.send(("DONE",os.getpid(),f.origin,f.events,f.receipts,poses))
    except Exception:
        child.send(("ERROR",traceback.format_exc()))
    finally:
        child.close()

@torch.inference_mode()
def anytime(p,snap,tm,model,rng,now,unconditional=False):
    g=build_repair_graph(p,snap,tm)
    if not len(g.pending):
        return (snap.plan,"none",(),tm), None
    heads=host_scores(model([g])[0])
    greedy=greedy_plan(g,heads)
    def scope(plan):
        return [i for i in g.pending.tolist() if plan[i]!=snap.plan[i]]
    def deadline(ids):
        return min((snap.now+float(g.lower[i]) for i in ids),default=-float("inf"))
    base=scope(greedy)
    plan=greedy
    rec=None
    start=now()
    if unconditional or (base and (deadline(base)-start)*tm.ms_per_unit>5.5):
        burst=focused_burst(p,snap,g,heads,greedy,rng)
        if unconditional:
            plan=burst.plan(int(np.argmin(burst.costs)))
            end=now()
            return admit(p,snap,tm,g,plan,heads,None,"full")[0],dict(burst_ms=(end-start)*tm.ms_per_unit)
        chosen=base
        for k in np.argsort(burst.costs,kind="stable"):
            if k==0:
                break
            candidate=burst.plan(k)
            ids=scope(candidate)
            if ids and (deadline(ids)-now())*tm.ms_per_unit>2.:
                plan,chosen=candidate,ids
                break
        end=now()
        union=sorted(set(base)|set(chosen))
        limit=deadline(union)
        rec=dict(start=start,end=end,scope=union,deadline=limit,certified=end<limit,
                 burst_ms=(end-start)*tm.ms_per_unit)
    return admit(p,snap,tm,g,plan,heads,None,"full")[0],rec

def live(case):
    assert 35000<=case.seed<=35029 and case.clock in (4.,12.)
    assert not torch.cuda.is_initialized() and len(os.listdir("/proc/self/task"))==1
    p,q,fmap=make_kinematic_instance(case.seed,case.topology,case.size)
    tm=Timing(ms_per_unit=case.clock)
    measured_anytime=case.method=="coguard2_anytime"
    hook=controller(case.method,case.seed)
    measured_s=case.method=="coguard2_s"
    model=network("coguard_v2_best.pt","cpu") if measured_anytime or measured_s else None
    rng=np.random.default_rng(case.seed+4321)
    # Warm the kernels on this case's public initial snapshot before the executor clock starts.
    snap=initial_snapshot(p)
    controller("coguard2_s" if measured_anytime else case.method,case.seed)(p,snap,tm)
    ctx=mp.get_context("fork")
    parent,child=ctx.Pipe()
    proc=ctx.Process(target=executor,args=(child,p,q,fmap,tm))
    proc.start()
    child.close()
    bursts=[]
    full_burst_ms=[]
    waves=[]
    finished=False
    try:
        while parent.poll(95.):
            msg,*data=parent.recv()
            if msg=="DONE":
                pid,origin,events,receipts,poses=data
                finished=True
                break
            if msg=="ERROR":
                raise RuntimeError(data[0])
            if msg=="WAVE":
                waves.append(data[0])
                continue
            assert msg=="SNAPSHOT"
            wave,retry,snap,origin=data
            def now():
                return (time.perf_counter_ns()-origin)/(case.clock*1e6)
            start=time.perf_counter_ns()
            if measured_anytime or measured_s:
                action,rec=anytime(p,snap,tm,model,rng,now,unconditional=measured_s)
                if rec:
                    if measured_s:
                        full_burst_ms.append(rec["burst_ms"])
                    else:
                        bursts.append(dict(wave=wave,retry=retry,**rec))
            else:
                action=hook(p,snap,tm)
            stop=time.perf_counter_ns()
            plan,mode,guards,action_timing=action
            kind="INSTALL" if mode!="none" and plan!=snap.plan else "NOOP"
            parent.send((kind,wave,retry,(plan,mode,tuple(guards),action_timing),start,stop))
        if not finished:
            raise TimeoutError("executor timed out")
    finally:
        parent.close()
        if not finished and proc.is_alive():
            proc.terminate()
        proc.join()
        proc.close()
    assert os.getpid()!=pid and waves==[e for e in events if e["event"]=="WAVE"]
    m=replay_recorded_arrivals(p,q,receipts,events)
    assert poses==extract_2d_trajectories(fmap,events)
    starts=[(e["t"],e["task"]) for e in events if e["event"]=="START"]
    for burst in bursts:
        burst["races"]=[i for t,i in starts if burst["start"]<=t<=burst["end"] and i in burst["scope"]]
    m.update(coordinator_pid=os.getpid(),executor_pid=pid,origin_ns=origin,replay_pass=True,pose_replay_pass=True,
             pose_samples=sum(map(len,poses.values())),obstacle_collisions=0,event_count=len(events),
             certified_bursts=sum(b["certified"] for b in bursts),attempted_bursts=len(bursts),
             certified_races=sum(len(b["races"]) for b in bursts if b["certified"]),bursts=bursts,
             full_search_burst_ms=full_burst_ms)
    for k in ("decision_ms","obs_to_install_ms","ipc_overhead_ms","executor_lag_ms"):
        m[k]=[r[k] for r in receipts if r[k] is not None]
    return m

def shard(index):
    initialize()
    with db_open() as db:
        todo=[c for c in pending(db,"live") if (c.seed-35000)%2==index]
        for i,c in enumerate(todo,1):
            record=evaluate(c)
            store_row(db,record)
            db.commit()
            if '"status": "error"' in record[2]:
                raise RuntimeError(record[2])
            if i%25==0:
                print("live",index,i,len(todo),resource()["uptime"],flush=True)

def run_all():
    proc=mp.get_context("fork").Process(target=shard,args=(1,))
    proc.start()
    try:
        shard(0)
    finally:
        proc.join()
    if proc.exitcode:
        raise RuntimeError(f"coordinator shard 1 exited with {proc.exitcode}")
