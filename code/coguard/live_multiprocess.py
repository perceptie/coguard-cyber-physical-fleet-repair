"""Wall-clock factory executor, public-only IPC coordinator, and deterministic replay."""
from __future__ import annotations

import math
import multiprocessing
import os
import time
import traceback
from dataclasses import dataclass, replace

from .audit import audit_trace
from .baselines import policy
from .instances import Timing
from .kinematic_2d import TrajectorySampler, extract_2d_trajectories
from .simulator import Floor, Result, initial_snapshot


@dataclass(slots=True)
class LiveResult:
    events: list
    metrics: dict
    receipts: list
    trajectories: dict
    gantt: list
    clock_origin_ns: int


def _decision_event(receipt):
    # W1 verifies OBSERVE.t + DECISION.ms/scale == INSTALL.t. Keep the total
    # exposure in its wire field; preserve the isolated policy measurement too.
    return dict(t=receipt["obs_sim_time"], event="DECISION", wave=receipt["wave"],
                retry=receipt["retry"], mode=receipt["mode"], ms=receipt["exposure_ms"],
                decision_ms=receipt["decision_ms"])


class _LiveFloor(Floor):
    def __init__(self, public, private, floor_map, timing, pipe, max_wall_sec):
        super().__init__(public, initial_snapshot(public), private.actual_durations,
                         private.waves, hook=True, timing=timing)
        self.pipe = pipe
        self.sampler = TrajectorySampler(floor_map)
        self.outstanding = None
        self.resume_at = 0.
        self.receipts = []
        self.ns_per_unit = timing.ms_per_unit*1e6
        self.origin = time.perf_counter_ns()
        self.deadline = self.origin+max_wall_sec*1e9

    def emit(self, kind, **fields):
        super().emit(kind, **fields)
        self.sampler.event(self.events[-1])
        if kind == "WAVE":
            self.pipe.send(("WAVE", self.events[-1]))

    def observe(self):
        if self.outstanding is not None or self.now < self.resume_at:
            return
        wave, retry = self.waiting.popleft()
        snap = self.snapshot()
        sent = time.perf_counter_ns()
        self.outstanding = (wave, retry, snap, len(self.events), sent)
        self.pipe.send(("SNAPSHOT", wave, retry, snap))

    def receive(self):
        kind, wave, retry, action, start, stop = self.pipe.recv()
        arrived = time.perf_counter_ns()
        if self.outstanding is None:
            raise RuntimeError("unsolicited coordinator reply")
        j, attempt, snap, insertion, sent = self.outstanding
        if (wave, retry) != (j, attempt):
            raise RuntimeError("response does not match outstanding snapshot")
        plan, mode, guards, timing = action
        install = mode != "none" and plan != snap.plan
        if kind != ("INSTALL" if install else "NOOP"):
            raise RuntimeError("wrong coordinator message type")
        t = (arrived-self.origin)/self.ns_per_unit
        if not (sent <= start <= stop <= arrived and t >= self.now):
            raise RuntimeError("inconsistent IPC clocks")
        decision = (stop-start)/1e6
        exposure = (t-snap.now)*self.timing.ms_per_unit
        ipc = ((start-sent)+(arrived-stop))/1e6
        receipt = dict(wave=wave, retry=retry, kind=kind, obs_sim_time=snap.now,
                       arrival_sim_time=t, obs_to_install_sim=t-snap.now if install else None,
                       obs_to_install_ms=exposure if install else None, decision_ms=decision,
                       exposure_ms=exposure, ipc_overhead_ms=ipc,
                       executor_lag_ms=(sent-self.origin-snap.now*self.ns_per_unit)/1e6,
                       snapshot_send_ns=sent, decision_start_ns=start, decision_end_ns=stop,
                       executor_receive_ns=arrived, plan=plan, mode=mode, guards=tuple(guards),
                       timing=replace(timing, ms_per_unit=self.timing.ms_per_unit))
        self.receipts.append(receipt)
        # There is one decision in flight. W1 OBSERVE records its proposal at the
        # snapshot position in the log; nothing changes on the floor until arrival.
        entries = [_decision_event(receipt)]
        if install:
            if self.epoch != snap.epoch or self.plan != snap.plan:
                raise RuntimeError("concurrent transaction while observation outstanding")
            self.begin(plan, mode, receipt["guards"], receipt["timing"], wave, retry, inst=t)
            observation = self.events.pop()
            observation["t"] = snap.now
            entries.append(observation)
        else:
            self.push(t, "wake", None)
        self.events[insertion:insertion] = entries
        self.outstanding = None
        self.resume_at = t

    def dispatch(self):
        # Floor.run remains the owner of physical ordering and transaction timers.
        # It advances to queue[0] only when this wall-clock barrier releases it.
        super().dispatch()
        while True:
            current = time.perf_counter_ns()
            if current > self.deadline:
                raise TimeoutError("authoritative floor exceeded max_wall_sec")
            if not self.queue and self.outstanding is None:
                return
            due = self.queue[0][0] if self.queue else math.inf
            clock = (current-self.origin)/self.ns_per_unit
            self.sampler.before(min(clock, due))
            if due <= clock:
                return
            # Wake on IPC or the next physical deadline. Also sample long legs
            # during quiet periods while the coordinator is still computing.
            timeout = min(.010, (due-clock)*self.ns_per_unit/1e9,
                          (self.deadline-current)/1e9)
            if self.pipe.poll(timeout):
                self.receive()


def _executor(pipe, public, private, floor_map, timing, max_wall_sec):
    try:
        floor = _LiveFloor(public, private, floor_map, timing, pipe, max_wall_sec)
        floor.run()
        poses = floor.sampler.finish(floor.events[-1]["t"] if floor.events else 0.)
        pipe.send(("DONE", os.getpid(), floor.origin, floor.events, floor.receipts, poses))
    except Exception:
        pipe.send(("ERROR", traceback.format_exc()))
    finally:
        pipe.close()


class _RecordedFloor(Floor):
    """Replay arrival timestamps under the original single-process W1 event loop."""
    def __init__(self, public, private, receipts):
        super().__init__(public, initial_snapshot(public), private.actual_durations,
                         private.waves, hook=True, collect_pairs=True)
        self.receipts = iter(receipts)
        self.resume_at = 0.

    def observe(self):
        if self.now < self.resume_at:
            return
        j, retry = self.waiting.popleft()
        r = next(self.receipts)
        if (j, retry, self.now) != (r["wave"], r["retry"], r["obs_sim_time"]):
            raise AssertionError("recorded observation disagrees with deterministic replay")
        self.events.append(_decision_event(r))
        self.resume_at = r["arrival_sim_time"]
        if r["kind"] == "NOOP":
            self.push(self.resume_at, "wake", None)
        else:
            self.begin(r["plan"], r["mode"], r["guards"], r["timing"], j, retry,
                       inst=self.resume_at)


def replay_recorded_arrivals(public, private, receipts, events):
    floor = _RecordedFloor(public, private, receipts)
    floor.run()
    if next(floor.receipts, None) is not None:
        raise AssertionError("unused recorded response")
    if events != floor.events:
        first = next((i for i, (a, b) in enumerate(zip(events, floor.events)) if a != b),
                     min(len(events), len(floor.events)))
        raise AssertionError(f"recorded-arrival replay differs at event {first}")
    # Counterfactual A+ branches run offline and cannot slow the measured floor.
    return audit_trace(public, Result(events, {}, floor.pairs))


def _gantt(events):
    starts = {e["task"]: e for e in events if e["event"] == "START"}
    return [dict(task=e["task"], start=starts[e["task"]]["t"], finish=e["t"],
                 team=starts[e["task"]]["team"], station=starts[e["task"]]["station"],
                 epoch=starts[e["task"]]["epoch"]) for e in events if e["event"] == "FINISH"]


def run_live_episode(public, private, floor_map, controller_or_hook, ms_per_unit=8.,
                     timing=Timing(), max_wall_sec=60., *, start_method="spawn"):
    """Execute one real-time episode. The callable stays in the parent process.

    Hooks receive only (public, immutable snapshot, timing). No durations, private
    waves, or evaluator objects cross this interface. Arbitrary hook calls run
    synchronously; an over-budget hook is reported when it returns.
    """
    if any(not math.isfinite(v) or v <= 0 for v in (ms_per_unit, max_wall_sec)):
        raise ValueError("clock scale and wall timeout must be finite and positive")
    timing = replace(timing, ms_per_unit=ms_per_unit)
    hook = policy(controller_or_hook) if isinstance(controller_or_hook, str) else controller_or_hook
    ctx = multiprocessing.get_context(start_method)
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_executor, args=(child, public, private, floor_map, timing, max_wall_sec))
    proc.start()
    child.close()
    waves = []
    received_result = False
    try:
        end = time.perf_counter()+max_wall_sec
        while True:
            if not parent.poll(max(0., end-time.perf_counter())):
                raise TimeoutError("live floor failed to reply before max_wall_sec")
            msg, *data = parent.recv()
            if msg == "DONE":
                pid, origin, events, receipts, trajectories = data
                received_result = True
                break
            if msg == "ERROR":
                raise RuntimeError(data[0])
            if msg == "WAVE":
                waves.append(data[0])
                continue
            if msg != "SNAPSHOT":
                raise RuntimeError(f"unknown executor message {msg}")
            wave, retry, snap = data
            start = time.perf_counter_ns()
            plan, mode, guards, tm = hook(public, snap, timing)
            stop = time.perf_counter_ns()
            if stop/1e9 > end:
                raise TimeoutError("coordinator hook exceeded max_wall_sec")
            kind = "NOOP" if mode == "none" or plan == snap.plan else "INSTALL"
            parent.send((kind, wave, retry, (plan, mode, tuple(guards), tm), start, stop))
    finally:
        parent.close()
        if not received_result and proc.is_alive():
            proc.terminate()
        proc.join()
        proc.close()
    if pid == os.getpid() or waves != [e for e in events if e["event"] == "WAVE"]:
        raise AssertionError("executor identity or IPC disturbance stream mismatch")
    metrics = replay_recorded_arrivals(public, private, receipts, events)
    rebuilt = extract_2d_trajectories(floor_map, events)
    if trajectories != rebuilt:
        raise AssertionError("live poses disagree with reconstruction from event log")
    metrics.update(coordinator_pid=os.getpid(), executor_pid=pid, replay_pass=True,
                   obstacle_collisions=0, pose_replay_pass=True, ms_per_unit=ms_per_unit,
                   pose_samples=sum(map(len, trajectories.values())),
                   exposure_ms=metrics["decision_ms"], decision_ms=[r["decision_ms"] for r in receipts],
                   obs_to_install_ms=[r["obs_to_install_ms"] for r in receipts if r["kind"] == "INSTALL"],
                   ipc_overhead_ms=[r["ipc_overhead_ms"] for r in receipts])
    metrics["mean_decision_ms"] = (sum(metrics["decision_ms"])/len(receipts) if receipts else None)
    return LiveResult(events, metrics, receipts, trajectories, _gantt(events), origin)


def _smoke_seed(seed, output):
    """Write each verified live run and one uncompressed Figure 7 example."""
    import gzip
    import json
    import platform
    from dataclasses import asdict, is_dataclass
    from pathlib import Path
    from .kinematic_2d import make_kinematic_instance

    def encode(obj):
        if is_dataclass(obj):
            return vars_from_dataclass(obj)
        if isinstance(obj, (set, frozenset)):
            return sorted(obj)
        raise TypeError(type(obj).__name__)

    def vars_from_dataclass(obj):
        from dataclasses import fields
        return {f.name: getattr(obj, f.name) for f in fields(obj)}

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for topology in ("balanced", "hub"):
        pub, priv, fmap = make_kinematic_instance(seed, topology, "medium")
        for scale in (4., 12.):
            for controller in ("no_update", "old_edge", "occ_retry", "imminence_heur",
                               "rollout_mpc", "direct_atomic"):
                result = run_live_episode(pub, priv, fmap, controller, scale)
                key = dict(seed=seed, topology=topology, ms_per_unit=scale, policy=controller)
                trace = dict(**key, preset="medium", disturbance="multi_wave", dt=.25,
                             clock="perf_counter_ns", python=platform.python_version(),
                             timing=Timing(ms_per_unit=scale), floor_map=fmap, public=pub,
                             evaluator_private=priv, **vars_from_dataclass(result))
                path = out / "episodes" / topology / str(int(scale)) / controller
                path.mkdir(parents=True, exist_ok=True)
                filename = path / f"seed{seed}.json.gz"
                with gzip.open(filename, "wt", compresslevel=3, encoding="utf-8") as fp:
                    json.dump(trace, fp, default=encode, separators=(",", ":"), allow_nan=False)
                if (seed, topology, scale, controller) == (20000, "hub", 4., "old_edge"):
                    with (out/"sample_trace_seed20000_hub.json").open("w") as fp:
                        json.dump(trace, fp, default=encode, separators=(",", ":"), allow_nan=False)
                receipts = [{k: v for k, v in r.items() if k not in ("plan", "guards", "timing")}
                            for r in result.receipts]
                rows.append(dict(**key, metrics=result.metrics, receipts=receipts,
                                 events=len(result.events), trace=str(filename.relative_to(out))))
                print(seed, topology, scale, controller, len(result.events), flush=True)
    with (out/f"summary_seed{seed}.json").open("w") as fp:
        json.dump(rows, fp, allow_nan=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run 24 medium live factory episodes for one seed.")
    parser.add_argument("--smoke-seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from .runtime_limits import configure_environment
    configure_environment()
    if not 20000 <= args.smoke_seed <= 20019:
        parser.error("validation seeds must be in 20000..20019")
    _smoke_seed(args.smoke_seed, args.output)
