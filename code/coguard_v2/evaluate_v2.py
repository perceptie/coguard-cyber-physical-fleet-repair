"""Fixed predeclared development panels, per-episode restart and independent replay."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from itertools import product
from time import perf_counter
import numpy as np
import torch
from coguard.audit import audit_trace
from coguard.hgat_repair import CoGuardRepairPolicy
from coguard.lns_baseline import atc_resident_rec, greedy_rec, lns_rec
from coguard.simulator import Result,initial_snapshot
from coguard.runtime_limits import torch_threads
from .instances_v2 import generate_instance, SPLITS, validate_seed, Timing
from .hgat_v2 import CoGuard2Policy,HGATRepairNetV2
from .indexed_floor import IndexedFloor
from .zone_policy import ZoneFloor,ZonePolicy
from .sim_v2 import run
from .teachers import worker_count
from .train_coguard_v2 import gpu,atomic_json

TOPOS=("balanced","hub")
MODELS={}
CONTROLLERS={"atc_resident_rec":atc_resident_rec,"atc_rec_lease":atc_resident_rec,
             "lns_rec":lns_rec,"lns_rec_lease":lns_rec,"greedy_rec":greedy_rec}

def panel():
    for size,topo,seed,method in product(("medium","large"),TOPOS,SPLITS["dev"],
              ("atc_resident_rec","lns_rec","v1_g","v1_s","coguard2_g","coguard2_s")):
        yield 1,size,topo,seed,method,None
    for size,topo,seed,method in product(("xxl","mega250","mega500","mega1000"),TOPOS,
              (*range(25000,25005),25009),("atc_resident_rec","greedy_rec","coguard2_zone_g")):
        yield 2,size,topo,seed,method,None
    for topo,seed,drop,method in product(TOPOS,SPLITS["mega_dev"],(0.,.05,.15,.25),
              ("fixed_1.5","fixed_2.5","fixed_4.0","coguard2_lease","naive_unbounded_archive")):
        yield 3,"medium",topo,seed,method,drop
    for size,topo,seed,method in product(("medium","large"),TOPOS,SPLITS["mega_dev"],
              ("atc_rec_lease","lns_rec_lease","coguard2_full")):
        yield 4,size,topo,seed,method,.1

def net(out,device):
    if device not in MODELS:
        m=HGATRepairNetV2()
        m.load_state_dict(torch.load(out/"coguard_v2_best.pt",map_location="cpu",weights_only=True)["model"])
        MODELS[device]=m.to(device).eval()
    return MODELS[device]

def row(out, case):
    gate,size,topo,seed,method,drop=case
    validate_seed(seed,"dev" if gate==1 else "mega_dev")
    p,q=generate_instance(seed,size,topo,speed_range=(10,10) if gate==4 else (24,34))
    key=dict(gate=gate,size=size,topology=topo,seed=seed,method=method,drop=drop)
    if method=="naive_unbounded_archive":
        source=run(p,q,"naive_unbounded",Timing(),seed,drop=drop,lease="naive_unbounded",topology=topo,
                   reference_directory=out.parent/"v2_probes"/"p3"/"rows"/"A")
        return dict(**key,**{k:source[k] for k in ("WT","deadlock","hang","audit_pass","completed","source","source_sha256","trace_sha256")})
    device="cuda:0" if method=="coguard2_zone_g" else "cpu"
    if method.startswith("v1_"):
        checkpoint=out.parent/"hgat_repair_v1"/"hgat_repair_best.pt"
        ctrl=CoGuardRepairPolicy(checkpoint=str(checkpoint),variant="coguard_"+method[-1],seed=seed+4321)
    elif method in CONTROLLERS:
        ctrl=CONTROLLERS[method]
    elif gate==2:
        ctrl=ZonePolicy(p,topo,net(out,device),method,device,seed)
    else:
        ctrl=CoGuard2Policy(model=net(out,device),variant="coguard2_lease" if method.startswith("fixed") else method,
                            seed=seed+4321)
    if gate==2:
        snap=initial_snapshot(p)
        tm=Timing()
        if method=="coguard2_zone_g":
            ctrl.warm(snap,tm)
            f=ZoneFloor(p,snap,q.actual_durations,q.waves,ctrl,tm,compare=seed==25000)
        else:
            f=IndexedFloor(p,snap,q.actual_durations,q.waves,ctrl,tm)
        f.run()
        result=audit_trace(p,Result(f.events,{},[]),require_pairs=False)
        if method=="coguard2_zone_g":
            for ms,rec in zip(result["decision_ms"],ctrl.decisions,strict=True):
                rec["hook_ms"]=ms
                rec["total_ms"]=rec["issue_ms"]+sum(rec["fast_global_reconcile_ms"])
            result.update(decisions=ctrl.decisions,topology_ms=ctrl.topology_ms,validator_matches=f.equivalence)
    else:
        lease=float(method[6:]) if method.startswith("fixed_") else (2.5 if method in ("atc_rec_lease","lns_rec_lease") else "adaptive")
        motion=(topo,"narrow",method=="coguard2_full") if gate==4 else None
        result=run(p,q,ctrl,Timing(),seed,drop=drop,lease=lease,motion=motion,audit_bounds=gate in (3,4))
    result.pop("admissions",None)
    result.pop("redirect_receipts",None)
    if result.get("completed")!=len(p.tasks) or not result.get("audit_pass"):
        raise ValueError("incomplete audited bounded episode")
    return dict(**key,**result)

def evaluate(job):
    out,case=job
    path=out/"dev"/("_".join(str(v) for v in case)+".json")
    if path.exists() and json.loads(path.read_text()).get("status")=="ok":
        return
    before=perf_counter()
    try:
        data=row(out,case)
        data.update(status="ok",seconds=perf_counter()-before)
    except Exception as exc:
        import traceback
        data=dict(zip(("gate","size","topology","seed","method","drop"),case))
        data.update(status="error",error=repr(exc),traceback=traceback.format_exc(),seconds=perf_counter()-before)
    atomic_json(path,data)

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--stage",choices=("baseline","learned","all"),default="all")
    args=ap.parse_args()
    out=args.output.resolve()
    (out/"dev").mkdir(parents=True,exist_ok=True)
    torch_threads()
    jobs=[c for c in panel() if args.stage=="all" or
          (args.stage=="baseline")== (c[4] in CONTROLLERS or c[4].startswith(("v1_","naive_")))]
    cpu=[(out,c) for c in jobs if c[4]!="coguard2_zone_g"]
    with mp.get_context("spawn").Pool(worker_count(args.workers),initializer=torch_threads) as pool:
        for _ in pool.imap_unordered(evaluate,cpu):
            pass
    cuda=[c for c in jobs if c[4]=="coguard2_zone_g"]
    if cuda:
        gpu()
        for c in cuda:
            evaluate((out,c))

if __name__=="__main__":
    main()
