"""Matched precedence interventions with a nested set of crossing arcs."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import random

import numpy as np
from coguard.audit import audit_trace
from coguard.instances import make_public
from coguard.simulator import Result, initial_snapshot
from .indexed_floor import IndexedFloor
from .instances_v2 import Timing, generate_instance
from .publication_core import controller, network
from .zone_graph import ZoneTopology
from .zone_policy import ZoneFloor, ZonePolicy


def fingerprint(obj):
    return sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def matched_graph(p, groups, target, seed):
    """Keep the indegree histogram and child slots fixed across all density arms."""
    if not 0 <= target <= 1:
        raise ValueError("fraction outside [0,1]")
    rng = random.Random(seed ^ 0xEDA)
    degree = [len(t.pred) for t in p.tasks]
    slots = []
    for i, count in enumerate(degree):
        if count == 0:
            continue
        # A child needs distinct parents of either kind. Move an infeasible
        # indegree as a unit to a later empty child; this base is shared by arms.
        near = [j for j in range(i) if groups[i] == groups[j]]
        far = [j for j in range(i) if groups[i] != groups[j]]
        if min(len(near), len(far)) < count:
            dest = next(j for j in range(i+1, len(degree)) if degree[j] == 0
                        and sum(groups[k] == groups[j] for k in range(j)) >= count
                        and sum(groups[k] != groups[j] for k in range(j)) >= count)
            degree[i], degree[dest] = 0, count
            continue
        # Sample both alternatives once, preferring the generator's local
        # topological window and extending it only where no legal parent exists.
        cutoff = i - 3 * len(p.stations)
        candidates = []
        for side in (near, far):
            window = [j for j in side if j >= cutoff]
            candidates.append(rng.sample(window if len(window) >= count else side, count))
        slots.extend((i,a,b) for a,b in zip(*candidates))
    rng.shuffle(slots)
    crossing = round(target * len(slots))
    preds = [[] for _ in p.tasks]
    for idx,(child,a,b) in enumerate(slots):
        preds[child].append(b if idx < crossing else a)
    tasks = tuple(replace(t, pred=tuple(sorted(v))) for t,v in zip(p.tasks,preds))
    assert len(slots) == sum(len(t.pred) for t in p.tasks)
    assert sum(groups[i] != groups[j] for i,t in enumerate(tasks) for j in t.pred) == crossing
    return make_public(p.stations, p.robots, tasks, p.initial_plan, p.alpha_min, p.alpha_max, p.tail)


def instance(case):
    p,q = generate_instance(case.seed, case.size, case.topology, held_out=True)
    base = ZoneTopology(p, case.topology, case.zones)
    if case.arm == "density":
        p = matched_graph(p, base.task_zone.tolist(), case.target_rho, case.seed)
    return p,q


def run(case):
    p,q = instance(case)
    snap, tm = initial_snapshot(p), Timing()
    if case.method == "coguard2_zone_g":
        ctrl = ZonePolicy(p, case.topology, network("coguard_v2_best.pt", "cpu"), case.method,
                          "cpu", case.seed+4321, case.zones)
        floor = ZoneFloor(p, snap, q.actual_durations, q.waves, ctrl, tm)
        zones = ctrl.a
    else:
        zones = ZoneTopology(p, case.topology, case.zones)
        floor = IndexedFloor(p, snap, q.actual_durations, q.waves, controller(case.method,case.seed), tm)
    floor.run()
    m = audit_trace(p, Result(floor.events, {}, []), require_pairs=False)
    workload = [[{k:v for k,v in asdict(t).items() if k != "pred"} for t in p.tasks],
                [asdict(r) for r in p.robots], p.stations, [asdict(r) for r in p.initial_plan], asdict(q)]
    edges = sum(len(t.pred) for t in p.tasks)
    m.update(cross_edges=zones.cross_edges, edges=edges, actual_rho=zones.cross_edges/edges,
             workload_sha256=fingerprint(workload), dag_sha256=fingerprint([t.pred for t in p.tasks]),
             seed_model=case.seed+4321)
    if case.method == "coguard2_zone_g":
        m["global_reconcile_ms"] = [v for r in ctrl.decisions for v in r["fast_global_reconcile_ms"]]
        m["incomplete_decisions"] = sum(r["included"] != r["pending"] or r["urgent_included"] != r["urgent"]
                                        for r in ctrl.decisions)
    return m
