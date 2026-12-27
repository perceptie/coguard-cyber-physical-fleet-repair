"""Synchronous decision/validation timing on GPU 0 or CPU in isolated serial cells."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
from coguard.formal import reconcile_suffix
from coguard.instances import Row
from . import hgat_v2, zone_policy
from .arrays import Static, fast_reconcile
from .instances_v2 import Timing, generate_instance
from .jsa_design import ZONE_COUNTS, extension_cases
from .jsa_suite import core_cases, heldout
from .publication_core import controller, network
from .publication_design import HG, SCALES, ZONE
from .publication_runtime import first_observation, methods
from .publication_suite import OUT, db_open, dump, resource
from .zone_policy import ZonePolicy

STAGES = ("feature_extract_ms","h2d_transfer_ms","hgat_encode_ms","decode_ms","reconcile_ms","total_ms")
VALIDATORS = ("validator_python", "validator_cpp17")


def peak_rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("VmHWM unavailable")


def jobs():
    for scale in SCALES:
        seeds = range(34300,34300+(6 if scale=="mega1000" else 10))
        for name,device in (*methods(scale), *((m,"cpu") for m in VALIDATORS)):
            yield scale,name,device,0,[(s,("balanced","hub")[s%2]) for s in seeds]
    for z in ZONE_COUNTS:
        for device in ("cpu","cuda:0"):
            yield "mega250","coguard2_zone_g",device,z,[(s,t) for s in range(34300,34315)
                                                        for t in ("balanced","hub")]


@torch.inference_mode()
def measure(p, snap, tm, ctrl, static, name, device, proposal, fixed):
    cuda = device == "cuda:0"
    if cuda:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    Path("/proc/self/clear_refs").write_text("5")
    marks, copies = {}, []
    with ExitStack() as stack:
        if name in (*HG,*ZONE):
            module, fn = ((zone_policy,"build_zone_graphs") if name in ZONE else (hgat_v2,"build_repair_graph"))
            original = getattr(module,fn)
            def build(*args, **kwargs):
                result = original(*args,**kwargs)
                marks["features"] = perf_counter_ns()
                return result
            stack.enter_context(patch.object(module,fn,build))
            def encoded(*unused):
                if cuda:
                    torch.cuda.synchronize(0)
                marks["encoded"] = perf_counter_ns()
            stack.callback(ctrl.model.register_forward_hook(encoded).remove)
            if cuda:
                transfer = torch.Tensor.to
                def measured_to(tensor, *args, **kwargs):
                    dest = args[0] if args else kwargs.get("device")
                    if tensor.device.type != "cpu" or not isinstance(dest,(str,torch.device)) or torch.device(dest).type != "cuda":
                        return transfer(tensor,*args,**kwargs)
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    result = transfer(tensor,*args,**kwargs)
                    end.record()
                    copies.append((begin,end))
                    return result
                stack.enter_context(patch.object(torch.Tensor,"to",measured_to))
        start = perf_counter_ns()
        if name in VALIDATORS:
            plan, decision = proposal, start
        else:
            plan = ctrl(p,snap,tm)[0]
            if cuda:
                torch.cuda.synchronize(0)
            decision = perf_counter_ns()
        if name == "validator_cpp17" or name in ZONE:
            outcome = fast_reconcile(static,snap,snap.plan,plan,fixed)
        else:
            outcome = reconcile_suffix(p,snap,snap.plan,plan,fixed)
        end = perf_counter_ns()
    transfer_ms = sum(a.elapsed_time(b) for a,b in copies)
    features = (marks.get("features",start)-start)/1e6
    forward = (marks["encoded"]-marks["features"])/1e6 if marks else 0.
    decode = (decision-marks.get("encoded",start))/1e6
    row = dict(feature_extract_ms=features,h2d_transfer_ms=transfer_ms,hgat_encode_ms=forward-transfer_ms,
               decode_ms=decode,reconcile_ms=(end-decision)/1e6,total_ms=(end-start)/1e6,
               peak_rss_mb=peak_rss(),peak_gpu_allocated_mb=torch.cuda.max_memory_allocated(0)/2**20 if cuda else 0.,
               h2d_copies=len(copies),validator_accepted=outcome[1])
    assert min(row[s] for s in STAGES) >= 0 and abs(sum(row[s] for s in STAGES[:-1])-row["total_ms"]) < 1e-5
    return row, outcome


def cell(job, path):
    scale,name,device,z,seeds = job
    tm = Timing()
    if device=="cuda:0":
        assert torch.cuda.device_count()==1 and "2080 Ti" in torch.cuda.get_device_name(0)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fp:
        for seed,topo in seeds:
            heldout(seed)
            p,q = generate_instance(seed,scale,topo,held_out=True)
            snap = first_observation(p,q,tm)
            fixed = {i for i,t in enumerate(snap.starts) if t is not None}
            # Nontrivial identical paired request exercises both global forecasts.
            proposal = tuple(Row(i%16, row.team) for i,row in enumerate(snap.plan))
            ctrl = None
            if name in ZONE:
                ctrl = ZonePolicy(p,topo,network("coguard_v2_best.pt",device),name,device,seed+4321,z or None)
                static = ctrl.a
                ctrl.warm(snap,tm)
            else:
                static = Static(p)
                if name not in VALIDATORS:
                    ctrl = controller(name,seed,device)
            ref = reconcile_suffix(p,snap,snap.plan,proposal,fixed) if name in VALIDATORS else None
            for rep in range(-1,5):
                row,outcome = measure(p,snap,tm,ctrl,static,name,device,proposal,fixed)
                if ref is not None:
                    assert ref == outcome, (scale,seed,name)
                if rep >= 0:
                    fp.write(json.dumps(dict(size=scale,method=name,device=device,zones=z,seed=seed,
                             topology=topo,rep=rep,**row), allow_nan=False)+"\n")
    tmp.replace(path)


def run():
    # A fresh process owns one configuration. Its parent waits until it exits
    # before starting another; no pool, CUDA context or inference runs in parent.
    with db_open() as db:
        observed = Counter(dict(db.execute("SELECT exp,count(*) FROM episodes GROUP BY exp")))
    expected = Counter(c.exp for c in (*core_cases(),*extension_cases()))
    assert all(observed[k] == v for k,v in expected.items())
    scratch = OUT.parent.parent / "profile_cells"
    scratch.mkdir(exist_ok=True)
    logs = []
    jobs_by_scale = list(jobs())
    for size in (*SCALES,"zone_granularity"):
        logs.append(dict(size=size,before=resource()))
        for job in jobs_by_scale:
            s,name,device,z,seeds = job
            if size != ("zone_granularity" if z else s):
                continue
            path = scratch / f"{s}-{name}-{device}-{z}.jsonl"
            if path.exists():
                assert sum(1 for _ in path.open()) == len(seeds)*5
                continue
            proc = mp.get_context("fork").Process(target=cell,args=(job,path))
            proc.start()
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f"profile failed for {path.name}, exit {proc.exitcode}")
        logs[-1]["after"] = resource()
        dump(OUT/"exp5d_hardware_status.json",logs)
        print(f"profiled {size}",flush=True)
    total = 0
    with (OUT/"profile_observations.jsonl").open("w") as out:
        for path in sorted(scratch.glob("*.jsonl")):
            for line in path.open():
                out.write(line)
                total += 1
    assert total == sum(5*len(job[-1]) for job in jobs_by_scale)
    dump(OUT/"profile_complete.json",dict(measurements=total))
