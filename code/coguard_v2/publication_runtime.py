"""Sequential first-disturbance microbenchmarks using the same controllers and validators."""
import json
import time
import torch
from coguard.formal import reconcile_suffix
from coguard.simulator import initial_snapshot
from .arrays import fast_reconcile
from . import hgat_v2
from .publication_core import controller, network
from .publication_design import SCALES, REC, HG, ZONE
from .publication_suite import OUT, resource, dump
from .indexed_floor import IndexedFloor
from .instances_v2 import Timing, generate_instance
from .zone_policy import ZonePolicy

class Captured(Exception):
    pass

def first_observation(p,q,tm):
    visits=[]
    def observe(_,snap,__):
        visits.append(snap)
        raise Captured()
    floor=IndexedFloor(p,initial_snapshot(p),q.actual_durations,q.waves,observe,tm)
    try:
        floor.run()
    except Captured:
        return visits[0]
    raise RuntimeError("instance had no public observation")

def methods(scale):
    i=SCALES.index(scale)
    yield REC[0],"cpu"
    yield REC[1],"cpu"
    if i<=4:
        yield REC[2],"cpu"
    if i<=5:
        for name in (HG if i<=4 else HG[:1]):
            for device in ("cpu","cuda:0"):
                yield name,device
    if i>=4:
        yield ZONE[0],"cpu"
        for name in ZONE:
            yield name,"cuda:0"

def now():
    return time.perf_counter_ns()

def ms(begin,end):
    return (end-begin)/1e6

@torch.inference_mode()
def timings(p,snap,tm,name,device,ctrl):
    cuda=device=="cuda:0"
    marks={}
    handle=None
    if name in HG:
        original=hgat_v2.build_repair_graph
        def profile_graph(*args,**kwargs):
            g=original(*args,**kwargs)
            marks["extracted"]=now()
            return g
        def encoded(_, inputs, outputs):
            if cuda:
                torch.cuda.synchronize(0)
            marks["encoded"]=now()
        handle=ctrl.model.register_forward_hook(encoded)
        hgat_v2.build_repair_graph=profile_graph
    if cuda:
        torch.cuda.synchronize(0)
    start=now()
    extract=encode=None
    try:
        plan=ctrl(p,snap,tm)[0]
        if cuda:
            torch.cuda.synchronize(0)
        decision=now()
    finally:
        if handle is not None:
            handle.remove()
            hgat_v2.build_repair_graph=original
    if name in ZONE:
        row=ctrl.decisions[-1]
        extract,encode=row["zone_extract_ms"],row["batched_encoder_ms"]
        decode=row["decode_compose_ms"]
    elif name in HG:
        extract=ms(start,marks["extracted"])
        encode=ms(marks["extracted"],marks["encoded"])
        decode=ms(marks["encoded"],decision)
    else:
        decode=ms(start,decision)
    reconcile_start=now()
    fixed={i for i,t in enumerate(snap.starts) if t is not None}
    if name in ZONE:
        fast_reconcile(ctrl.a,snap,snap.plan,plan,fixed)
    else:
        reconcile_suffix(p,snap,snap.plan,plan,fixed)
    if cuda:
        torch.cuda.synchronize(0)
    end=now()
    return dict(extract_ms=extract,encode_ms=encode,gpu_encode_ms=encode if cuda else None,decode_ms=decode,
                global_reconcile_ms=ms(reconcile_start,end),decision_ms=ms(start,decision),
                total_ms=ms(start,decision)+ms(reconcile_start,end))

def run():
    assert torch.cuda.device_count()==1 and "2080 Ti" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.30,0)
    file=OUT/"runtime_observations.jsonl"
    prior=[json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
    def key(r):
        return r["size"],r["seed"],r["method"],r["device"],r["rep"]
    done={key(r) for r in prior}
    logs=[]
    tm=Timing()
    for size in SCALES:
        logs.append(dict(size=size,before=resource()))
        for seed in range(34300,34300+(6 if size=="mega1000" else 10)):
            assert 30000<=seed<=39999
            topo=("balanced","hub")[seed%2]
            p,q=generate_instance(seed,size,topo,held_out=True)
            snap=first_observation(p,q,tm)
            for method,device in methods(size):
                if all((size,seed,method,device,i) in done for i in range(3)):
                    continue
                ctrl=(ZonePolicy(p,topo,network("coguard_v2_best.pt",device),method,device,seed+4321)
                      if method in ZONE else controller(method,seed,device))
                raw=[]
                try:
                    if method in ZONE:
                        ctrl.warm(snap,tm)
                    timings(p,snap,tm,method,device,ctrl)
                    for i in range(3):
                        raw.append(dict(status="ok",**timings(p,snap,tm,method,device,ctrl)))
                except torch.OutOfMemoryError as exc:
                    raw.extend(dict(status="oom",error=str(exc)) for _ in range(3-len(raw)))
                    torch.cuda.empty_cache()
                with file.open("a") as fp:
                    for i,r in enumerate(raw):
                        row=dict(size=size,seed=seed,topology=topo,method=method,device=device,rep=i,**r)
                        if key(row) not in done:
                            fp.write(json.dumps(row,allow_nan=False)+"\n")
        logs[-1]["after"]=resource()
        dump(OUT/"exp5_runtime_uptime.json",logs)
        print("profiled",size,logs[-1]["after"]["uptime"],flush=True)
