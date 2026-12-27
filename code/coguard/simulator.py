"""Authoritative physical discrete-event executor and one-step Monte Carlo forks."""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass

from .baselines import policy
from .formal import changed_rows, reconcile_suffix
from .instances import URGENT_WEIGHT, EPS, Snapshot, Timing, valid_plan


@dataclass(slots=True)
class Result:
    events: list
    metrics: dict
    pairs: list


def initial_snapshot(public):
    n, t = len(public.robots), len(public.tasks)
    return Snapshot(0., 0, public.initial_plan, (None,)*t, (None,)*t,
                    tuple(r.home for r in public.robots), (None,)*n, (), (0.,)*n,
                    tuple(x.weight for x in public.tasks), tuple(x.deadline for x in public.tasks))


class Floor:
    def __init__(self, public, snap, durations, waves=(), hook=None, timing=Timing(),
                 reconcile=None, collect_pairs=False, log=True):
        self.p, self.now, self.epoch, self.plan = public, snap.now, snap.epoch, snap.plan
        self.starts, self.finishes = list(snap.starts), list(snap.finishes)
        self.pos, self.legs = list(snap.positions), list(snap.legs)
        self.reserved, self.outage = set(snap.reservations), list(snap.unavailable_until)
        self.weights, self.deadlines = list(snap.weights), list(snap.deadlines)
        self.durations = list(durations)
        self.queue, self.seq = [], itertools.count()
        self.events, self.pairs, self.log = [], [], log
        self.hook, self.timing, self.override, self.collect_pairs = hook, timing, reconcile, collect_pairs
        self.waiting, self.tx, self.serial = deque(), None, 0
        self.selected, self.participant = set(), set()
        self.active = {i for i, s in enumerate(self.starts) if s is not None and self.finishes[i] is None}
        self.pending = {i for i, s in enumerate(self.starts) if s is None}
        self.order = sorted(self.pending, key=lambda i: (self.plan[i].priority, i))
        self._resource_cache()
        for i in self.active:
            self.push(max(self.now, self.starts[i]+self.durations[i]), "finish", i)
        for r, leg in enumerate(self.legs):
            if leg:
                self.push(leg[1], "arrive", (r, leg[0]))
        for until in self.outage:
            if until > self.now:
                self.push(until, "wake", None)
        for j, wave in enumerate(waves):
            self.push(wave.at, "wave", (j, wave))

    def _resource_cache(self):
        self.resources = [self.p.resources(i, row) for i, row in enumerate(self.plan)]

    def snapshot(self):
        return Snapshot(self.now, self.epoch, self.plan, tuple(self.starts), tuple(self.finishes),
                        tuple(self.pos), tuple(self.legs), tuple(sorted(self.reserved)), tuple(self.outage),
                        tuple(self.weights), tuple(self.deadlines))

    def emit(self, kind, **fields):
        if self.log:
            self.events.append(dict(t=self.now, event=kind, **fields))

    def push(self, t, kind, arg):
        if t < self.now-EPS:
            raise ValueError("event in the past")
        rank = {"finish": 0, "arrive": 1, "wave": 2}.get(kind, 3)
        heapq.heappush(self.queue, (max(t, self.now), rank, next(self.seq), kind, arg))

    def dispatch(self):
        guarded = self.selected | self.participant
        occupied = {r for i in self.active for r in self.resources[i]}
        reserved = {r for i in self.reserved for r in self.resources[i]}
        # One waiting coalition per station and one next assignment per robot.
        # Free members can preposition while a teammate or station is serving.
        # Prefer open admissions when choosing between new staging reservations.
        order = (sorted(self.order, key=lambda i: not guarded.isdisjoint(self.resources[i]))
                 if guarded else self.order)
        for i in order:
            if i not in self.pending:
                continue
            row, task, edge = self.plan[i], self.p.tasks[i], self.resources[i]
            if i not in self.reserved:
                if not reserved.isdisjoint(edge) or any(self.starts[j] is None for j in task.pred):
                    continue
                reserved.update(edge)
                self.reserved.add(i)
                self.emit("DISPATCH", task=i, team=row.team, epoch=self.epoch)
            for r in row.team:
                if (r not in occupied and self.legs[r] is None and self.pos[r] != task.station
                        and self.outage[r] <= self.now+EPS):
                    end = self.now+self.p.travel(r, self.pos[r], task.station)
                    self.emit("DEPART", robot=r, origin=self.pos[r], dest=task.station, task=i)
                    self.legs[r] = (task.station, end)
                    self.push(end, "arrive", (r, task.station))
            if (not occupied.isdisjoint(edge) or not guarded.isdisjoint(edge)
                    or any(self.finishes[j] is None for j in task.pred)
                    or any(self.legs[r] or self.outage[r] > self.now+EPS for r in row.team)):
                continue
            self.reserved.remove(i)
            reserved.difference_update(edge)
            occupied.update(edge)
            self.pending.remove(i)
            self.active.add(i)
            self.starts[i] = self.now
            self.emit("START", task=i, team=row.team, station=task.station, epoch=self.epoch)
            self.push(self.now+self.durations[i], "finish", i)

    def disturbance(self, j, wave):
        for i in wave.urgent:
            if i in self.pending:
                self.weights[i] = URGENT_WEIGHT
                self.deadlines[i] = min(self.deadlines[i], self.now+wave.due_after)
        for r, duration in wave.outages:
            self.outage[r] = max(self.outage[r], self.now+duration)
            self.push(self.outage[r], "wake", None)
        for i, multiple in wave.overruns:
            if self.finishes[i] is None:
                cap = self.p.alpha_max*self.p.tasks[i].nominal if self.p.tail == "bounded" else float("inf")
                self.durations[i] = min(cap, self.durations[i]*multiple)
                if i in self.active:
                    self.push(self.starts[i]+self.durations[i], "finish", i)
        self.emit("WAVE", wave=j, urgent=wave.urgent, due_after=wave.due_after, outages=wave.outages)
        self.waiting.append((j, 0))

    def observe(self):
        while self.waiting and self.tx is None:
            j, retry = self.waiting.popleft()
            snap = self.snapshot()
            before = time.perf_counter_ns()
            plan, mode, guards, timing = self.hook(self.p, snap, self.timing)
            ms = (time.perf_counter_ns()-before)/1.e6
            self.emit("DECISION", wave=j, retry=retry, ms=ms, mode=mode)
            if mode == "none" or plan == self.plan:
                continue
            self.begin(plan, mode, guards, timing, j, retry, ms)

    def begin(self, plan, mode, guards, timing, wave=0, retry=0, ms=0., inst=None, prep=None,
              suppress=False):
        if not valid_plan(self.p, plan):
            raise ValueError("invalid policy plan")
        if mode not in ("strict", "pause", "occ", "optimistic", "trim", "selective", "atomic"):
            raise ValueError(mode)
        guards = tuple(sorted(set(guards)))
        if any(r < 0 or r >= len(self.p.robots)+len(self.p.stations) for r in guards):
            raise ValueError("invalid guard ID")
        inst = (self.now + (timing.c*self.p.median if timing.ms_per_unit is None else ms/timing.ms_per_unit)
                if inst is None else inst)
        prep = timing.prep(self.p, inst, len(guards)) if prep is None else prep
        self.serial += 1
        rec = mode in ("optimistic", "trim", "selective", "atomic") if self.override is None else self.override
        self.tx = dict(id=self.serial, old=self.plan, candidate=plan, changes=changed_rows(self.plan, plan),
                       mode=mode, guards=guards, timing=timing, wave=wave, retry=retry, epoch=self.epoch,
                       inst=inst, prep=prep, reconcile=rec, suppress=suppress)
        self.emit("OBSERVE", **self.tx)
        self.push(inst, "install", None)

    def validate(self):
        tx = self.tx
        if tx["epoch"] != self.epoch or tx["old"] != self.plan:
            return self.plan, False
        if tx["reconcile"]:
            rows, ok, _ = reconcile_suffix(self.p, self.snapshot(), self.plan, tx["candidate"],
                                            set(range(len(self.plan))) - self.pending)
            return rows, ok
        return tx["candidate"], all(i in self.pending for i in tx["changes"])

    def guard(self, resources, category):
        held = self.selected if category == "selected" else self.participant
        for r in sorted(resources):
            held.add(r)
            self.emit("GUARD", id=self.tx["id"], resource=r, category=category)

    def close(self, committed):
        tx = self.tx
        for cat, held in (("selected", self.selected), ("participant", self.participant)):
            for r in sorted(held):
                self.emit("RELEASE", id=tx["id"], resource=r, category=cat)
            held.clear()
        if not committed and self.hook and tx["retry"] < tx["timing"].max_retries:
            self.waiting.appendleft((tx["wave"], tx["retry"]+1))
        self.tx = None

    def install(self):
        tx = self.tx
        self.emit("INSTALL", id=tx["id"])
        if tx["mode"] == "atomic":
            self.commit()
            return
        if self.collect_pairs and (tx["guards"] or tx["mode"] == "pause"):
            self.pair_at_install()
        if tx["mode"] == "pause" and not tx["suppress"]:
            self.guard(range(len(self.p.robots)+len(self.p.stations)), "selected")
        if not tx["suppress"]:
            for rank, r in enumerate(tx["guards"]):
                at = self.now+tx["timing"].g*self.p.median*(1+rank/2)
                if tx["timing"].w_wait == 0 and rank + 1 == len(tx["guards"]):
                    # The final acquisition and PREPARE share one physical deadline.
                    # Reuse it so a one-ulp product difference cannot reverse their order.
                    at = tx["prep"]
                self.push(at, "acquire", r)
        self.push(tx["prep"], "prepare", None)

    def prepare(self):
        rows, ok = self.validate()
        tx = self.tx
        self.emit("PREPARE", id=tx["id"], positive=ok, proposed=rows)
        if ok:
            touched = set()
            for i in changed_rows(self.plan, rows):
                touched.update(self.resources[i])
                touched.update(self.p.resources(i, rows[i]))
            self.guard(touched, "participant")
            self.push(self.now+tx["timing"].delta_phase, "ack", None)
            self.push(self.now+2*tx["timing"].delta_phase, "commit", None)
        else:
            self.push(self.now+tx["timing"].delta_phase, "negative", None)

    def commit(self):
        tx = self.tx
        rows, ok = self.validate()
        if ok:
            self.epoch += 1
            self.emit("COMMIT", id=tx["id"], epoch=self.epoch, plan=rows)
            # Legs are irrevocable even if a provisional dispatch is superseded.
            self.reserved.clear()
            self.plan = rows
            self.order = sorted(self.pending, key=lambda i: (rows[i].priority, i))
            self._resource_cache()
        else:
            self.emit("ABORT", id=tx["id"], stage="atomic" if tx["mode"] == "atomic" else "commit")
        self.close(ok)

    def pair_at_install(self):
        tx, snap = self.tx, self.snapshot()
        branches = []
        for suppress in (False, True):
            branch = Floor(self.p, snap, self.durations, reconcile=tx["reconcile"])
            # Carry the original observed proposal; tasks starting before INSTALL
            # remain races. Weights/outages at INSTALL are identical in both forks.
            branch.begin(tx["candidate"], tx["mode"], tx["guards"], tx["timing"],
                         inst=self.now, prep=tx["prep"], suppress=suppress)
            branch.run()
            branches.append(branch.events)
        self.pairs.append((snap, tuple(tx["changes"]), *branches))

    def run(self):
        while True:
            while self.queue and self.queue[0][0] <= self.now:
                _, _, _, kind, arg = heapq.heappop(self.queue)
                if kind == "finish":
                    if arg in self.active and self.now+EPS >= self.starts[arg]+self.durations[arg]:
                        self.active.remove(arg)
                        self.finishes[arg] = self.now
                        self.emit("FINISH", task=arg)
                elif kind == "arrive":
                    r, s = arg
                    self.pos[r], self.legs[r] = s, None
                    self.emit("ARRIVE", robot=r, dest=s)
                elif kind == "wave":
                    self.disturbance(*arg)
                elif kind == "install":
                    self.install()
                elif kind == "acquire":
                    self.guard((arg,), "selected")
                elif kind == "prepare":
                    self.prepare()
                elif kind == "ack":
                    self.emit("ACK", id=self.tx["id"])
                elif kind == "commit":
                    self.commit()
                elif kind == "negative":
                    self.emit("NEGATIVE_ACK", id=self.tx["id"])
                    self.emit("ABORT", id=self.tx["id"], stage="prepare")
                    self.close(False)
            if self.waiting and self.hook and self.tx is None:
                self.observe()
                if self.queue and self.queue[0][0] <= self.now:
                    continue
            self.dispatch()
            if not self.queue:
                if self.pending or self.active or self.tx:
                    raise RuntimeError("executor stalled")
                return
            self.now = self.queue[0][0]


def rollout_costs(public, snap, choices, rng, k=8):
    """One-step stochastic control, full completion horizon and paired draws."""
    costs = [0.]*len(choices)
    for _ in range(k):
        durations = []
        for i, task in enumerate(public.tasks):
            if public.tail == "bounded":
                lower = public.alpha_min
                if snap.starts[i] is not None and snap.finishes[i] is None:
                    lower = max(lower, (snap.now-snap.starts[i])/task.nominal)
                lower = min(lower, public.alpha_max)
                ratio = rng.triangular(lower, public.alpha_max, max(lower, 1.))
            else:
                ratio = rng.lognormvariate(.02, .32)
                if snap.starts[i] is not None and snap.finishes[i] is None:
                    # A running job has already survived its observed age.
                    from statistics import NormalDist
                    from math import exp, log
                    age = max(1.e-12, (snap.now-snap.starts[i])/task.nominal)
                    normal = NormalDist(.02, .32)
                    u = rng.uniform(normal.cdf(log(age)), 1.)
                    ratio = max(age, exp(normal.inv_cdf(min(u, 1.-1.e-15))))
            durations.append(ratio*task.nominal)
        for j, (plan, mode, guards, timing) in enumerate(choices):
            branch = Floor(public, snap, durations, log=False)
            branch.begin(plan, mode, guards, timing)
            branch.run()
            costs[j] += sum(w*max(0., f-d) for w, f, d in zip(snap.weights, branch.finishes, snap.deadlines))
    return [s/k for s in costs]


def simulate(public, private, controller="imminence_heur", timing=Timing(), *, reconcile=None,
             collect_pairs=True):
    hook = policy(controller) if isinstance(controller, str) else controller
    snap = initial_snapshot(public)
    floor = Floor(public, snap, private.actual_durations, private.waves, hook, timing,
                  reconcile, collect_pairs)
    floor.run()
    result = Result(floor.events, {}, floor.pairs)
    result.metrics = audit_trace(public, result, require_pairs=collect_pairs)
    return result


from .audit import audit_trace
