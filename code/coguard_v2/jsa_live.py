"""Two single-threaded OS coordinators, each owning at most one live executor."""
import multiprocessing as mp
import os
import time

import numpy as np
import torch
from coguard.kinematic_2d import extract_2d_trajectories, make_kinematic_instance
from coguard.live_multiprocess import replay_recorded_arrivals
from coguard.simulator import initial_snapshot
from .instances_v2 import Timing
from .jsa_design import CLOCKS, live_cases
from .publication_core import controller, network
from .publication_live import anytime, executor
from .publication_suite import db_open, store_row


def burst_record(b, starts, clock):
    tau = (b["deadline"]-b["start"]) * clock
    slack = tau-b["burst_ms"]
    assert b["certified"] == (slack > 0)
    races = [i for at,i in starts if b["start"] <= at <= b["end"] and i in b["scope"]]
    return dict(**b, tau_safe_ms=tau, slack_ms=slack, races=races)


@torch.inference_mode()
def live(case):
    assert 35000 <= case.seed <= 35029 and case.clock in CLOCKS
    assert not torch.cuda.is_initialized() and len(os.listdir("/proc/self/task")) == 1
    p,q,fmap = make_kinematic_instance(case.seed, case.topology, case.size)
    tm = Timing(ms_per_unit=case.clock)
    hook = controller(case.method, case.seed)
    smart, full = case.method == "coguard2_anytime", case.method == "coguard2_s"
    model = network("coguard_v2_best.pt", "cpu") if smart or full else None
    rng = np.random.default_rng(case.seed+4321)
    controller("coguard2_s" if smart else case.method, case.seed)(p, initial_snapshot(p), tm)
    ctx = mp.get_context("fork")
    pipe, child = ctx.Pipe()
    proc = ctx.Process(target=executor, args=(child,p,q,fmap,tm))
    proc.start()
    child.close()
    bursts, full_search, waves = {}, {}, []
    completed = False
    try:
        while pipe.poll(95.):
            kind, *fields = pipe.recv()
            if kind == "DONE":
                pid, origin, events, receipts, poses = fields
                completed = True
                break
            if kind == "ERROR":
                raise RuntimeError(fields[0])
            if kind == "WAVE":
                waves.append(fields[0])
                continue
            assert kind == "SNAPSHOT"
            wave, retry, snap, origin = fields
            def now():
                return (time.perf_counter_ns()-origin)/(case.clock*1e6)
            start = time.perf_counter_ns()
            if smart or full:
                action, rec = anytime(p,snap,tm,model,rng,now,unconditional=full)
                if rec:
                    (full_search if full else bursts)[wave,retry] = rec
            else:
                action = hook(p,snap,tm)
            stop = time.perf_counter_ns()
            plan, mode, guards, timing = action
            msg = "INSTALL" if mode != "none" and plan != snap.plan else "NOOP"
            pipe.send((msg,wave,retry,(plan,mode,tuple(guards),timing),start,stop))
        if not completed:
            raise TimeoutError("no executor report")
    finally:
        pipe.close()
        if not completed and proc.is_alive():
            proc.terminate()
        proc.join()
        proc.close()
    assert pid != os.getpid() and waves == [e for e in events if e["event"] == "WAVE"]
    metrics = replay_recorded_arrivals(p,q,receipts,events)
    assert poses == extract_2d_trajectories(fmap,events)
    starts = [(e["t"], e["task"]) for e in events if e["event"] == "START"]
    audit = [dict(wave=w,retry=r,**burst_record(b,starts,case.clock)) for (w,r),b in bursts.items()]
    phases = []
    for r in receipts:
        k = r["wave"],r["retry"]
        row = {s:r[s] for s in ("wave","retry","kind","decision_ms","ipc_overhead_ms","executor_lag_ms",
               "obs_to_install_ms","snapshot_send_ns","decision_start_ns","decision_end_ns","executor_receive_ns")}
        b = bursts.get(k, full_search.get(k))
        row["burst_ms"] = b["burst_ms"] if b else None
        if r["kind"] == "INSTALL":
            assert abs(sum(r[x] for x in ("decision_ms","ipc_overhead_ms","executor_lag_ms"))-r["obs_to_install_ms"]) < 1e-5
        phases.append(row)
    metrics.update(coordinator_pid=os.getpid(), executor_pid=pid, origin_ns=origin, replay_pass=True,
                   pose_replay_pass=True, pose_samples=sum(map(len,poses.values())), obstacle_collisions=0,
                   event_count=len(events), certified_bursts=sum(b["certified"] for b in audit),
                   attempted_bursts=len(audit), certified_races=sum(len(b["races"]) for b in audit if b["certified"]),
                   bursts=audit, transactions=phases)
    for k in ("decision_ms","ipc_overhead_ms","executor_lag_ms","obs_to_install_ms","burst_ms"):
        metrics[k] = [r[k] for r in phases if r[k] is not None]
    return metrics


def shard(index):
    from .jsa_suite import episode, key
    with db_open() as db:
        done = {r[0] for r in db.execute("SELECT id FROM episodes WHERE exp='exp6_live_clock_jsa'")}
        todo = [c for c in live_cases() if c.seed % 2 == index and key(c) not in done]
        for i,c in enumerate(todo,1):
            store_row(db, episode(c))
            db.commit()
            if i % 100 == 0:
                print(f"shard {index}: {i}/{len(todo)}", flush=True)


def run():
    from .jsa_suite import OUT
    assert (OUT / "profile_complete.json").is_file()
    child = mp.get_context("fork").Process(target=shard,args=(1,))
    child.start()
    try:
        shard(0)
    finally:
        child.join()
    if child.exitcode:
        raise RuntimeError(f"coordinator 1 exited with {child.exitcode}")
