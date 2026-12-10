"""Focused, synchronized timings and public candidate-score equivalence."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
from coguard.forecast import forecast
from coguard.hgat_repair import host_scores,decode_teams,SIGMA,TEMPERATURE
from coguard.simulator import initial_snapshot
from coguard.runtime_limits import torch_threads
from .instances_v2 import generate_instance,Timing
from .hgat_v2 import CoGuard2Policy,build_repair_graph
from .train_coguard_v2 import gpu,atomic_json
from .fast_forecast import fast_batch_forecast_wt
from .batch_decoder import focused_burst
from .zone_graph import ZoneTopology,build_zone_graphs
from .arrays import View,fast_reconcile
from coguard.instances import Row
from coguard.formal import reconcile_suffix

def timed(fn):
    t=perf_counter_ns()
    value=fn()
    return value,(perf_counter_ns()-t)/1e6

@torch.inference_mode()
def profile(out):
    gpu()
    ck=out/"coguard_v2_best.pt"
    raw=[]
    for seed in range(20000,20005):
        for size in ("medium","xxl"):
            p,_=generate_instance(seed,size,("balanced","hub")[seed%2])
            snap=initial_snapshot(p)
            tm=Timing()
            for variant,device in (("coguard2_g","cuda:0"),("coguard2_s","cpu")):
                if size!="medium" and device=="cpu":
                    continue
                hook=CoGuard2Policy(ck,variant,device,seed=seed)
                hook(p,snap,tm)
                for rep in range(5):
                    _,ms=timed(lambda:hook(p,snap,tm))
                    raw.append(dict(metric=variant,device=device,size=size,seed=seed,rep=rep,ms=ms))
                if variant=="coguard2_s":
                    g=build_repair_graph(p,snap,tm)
                    heads=host_scores(hook.model([g])[0])
                    greedy=decode_teams(g,heads,None)[0][0]
                    for rep in range(5):
                        rng=np.random.default_rng(seed+rep)
                        def burst():
                            batch=focused_burst(p,snap,g,heads,greedy,rng)
                            batch.plan(int(np.argmin(batch.costs)))
                            return batch
                        batch,ms=timed(burst)
                        plans=[batch.plan(j) for j in range(6)]
                        cost=batch.costs
                        ref=decode_teams(g,heads,np.random.default_rng(seed+rep),samples=5,
                                         sigma=.3*SIGMA,temperature=.3*TEMPERATURE)[0]
                        diff=float(max(abs(cost-[forecast(p,snap,v).wt for v in plans])))
                        if plans[1:]!=ref or diff>=1e-9:
                            raise AssertionError((seed,rep,diff))
                        raw.append(dict(metric="burst",device="cpu",size=size,seed=seed,rep=rep,ms=ms,max_diff=diff))
    for seed in (25000,25009):
        for topo in ("balanced","hub"):
            p,_=generate_instance(seed,"mega1000",topo)
            snap=initial_snapshot(p)
            a=ZoneTopology(p,topo)
            cand=tuple(Row(i%16,r.team) for i,r in enumerate(snap.plan))
            fixed=set(range(0,len(p.tasks),3))
            ref=reconcile_suffix(p,snap,snap.plan,cand,fixed)
            for rep in range(6):
                _,e=timed(lambda:build_zone_graphs(a,View(a,snap),snap,Timing(),True,compact=True))
                result,r=timed(lambda:fast_reconcile(a,snap,snap.plan,cand,fixed))
                if ref!=result:
                    raise AssertionError("global suffix mismatch")
                if rep:
                    for metric,ms in (("zone_graph",e),("reconcile",r)):
                        raw.append(dict(metric=metric,device="cpu",size="mega1000",seed=seed,
                                        topology=topo,rep=rep,ms=ms))
    atomic_json(out/"profile.json",raw)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    torch_threads()
    profile(args.output)
