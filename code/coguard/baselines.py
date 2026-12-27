"""Policies consume public state only. A custom PolicyHook can be passed to simulate."""
import random
from collections import Counter
from typing import Protocol

from .formal import changed_rows, compute_active_race_set, minimal_cover, solve_direct_cover, static_overlap
from .planner import commit_blind_repair, prepare


class PolicyHook(Protocol):
    def __call__(self, public, snapshot, timings):
        """Return (plan, mode, sorted resource IDs, Timing)."""
        ...


LEGACY = ("no_update", "rescue_pause", "old_edge", "unit_min", "static_d", "occ_retry")
MODERN = ("ca_optimistic", "ca_always_guard", "ca_heur", "ca_rollout_mpc", "direct_atomic")
ALIASES = {"imminence_heur": "ca_heur", "rollout_mpc": "ca_rollout_mpc"}
POLICIES = LEGACY + MODERN


def _edges(public, snap, indices):
    return [public.resources(i, snap.plan[i]) for i in sorted(indices)]


def active_frontier(public, snap, plan, timing, method="weighted_greedy"):
    install = snap.now + timing.c*public.median
    load = Counter(r for i, row in enumerate(snap.plan) if snap.starts[i] is None
                   for r in public.resources(i, row))
    count = 0
    # Guard cardinality changes PREPARE. Grow the horizon until the chosen set
    # covers every race at its own actual PREPARE, including during stagger.
    while True:
        prep = timing.prep(public, install, count)
        race, slack = compute_active_race_set(public, snap, plan, prep)
        guards = solve_direct_cover(_edges(public, snap, race), method, load)
        if len(guards) <= count:
            while True:
                prep = timing.prep(public, install, len(guards))
                race, slack = compute_active_race_set(public, snap, plan, prep)
                minimal = minimal_cover(guards, _edges(public, snap, race))
                if len(minimal) == len(guards):
                    break
                guards = minimal
            return guards, race, slack, load
        count = len(guards)


def modern_action(name, public, snap, timing, record=None):
    from .actions import MODES, structured_action, wire
    from .graph_features import build_graph

    def emit(result, label):
        if record is not None:
            record(label)
        return result

    candidate, frame = prepare(public, snap, timing)
    if candidate == snap.plan:
        return emit((candidate, "none", (), timing), "none")
    if name in ("ca_optimistic", "direct_atomic"):
        label = "atomic" if name == "direct_atomic" else "optimistic"
        return emit((candidate, label, (), timing), label)
    graph = build_graph(public, snap, candidate, timing, frame)

    def action(mode, rule="load", budget=1):
        ablation = "always_guard" if mode == 3 else "full"
        decision = structured_action(graph, public, timing, teacher=(mode, rule, budget), ablation=ablation)
        return wire(snap, candidate, timing, *decision[:3]), MODES[decision[0]]

    if name == "ca_always_guard":
        return emit(*action(3))
    if name == "ca_heur":
        import numpy as np
        features = np.vstack((graph.robot[:, -5:], graph.station[:, -5:]))
        threatened = np.flatnonzero(graph.surgical_pools[0] & (features[:, 0] > 0))
        if len(threatened):
            return emit(*action(2, budget=min(2, len(threatened))))
        if graph.race.any() and graph.ancestors[graph.race].all():
            return emit(*action(3))
        if graph.trimmable.any() and graph.context[-1] < .02:
            return emit(*action(1))
        return emit(*action(0))
    from .simulator import rollout_costs
    # Deduplicate identical wire actions while retaining the first canonical label.
    choices = {}
    for mode, budget in ((0,1),(1,1),(2,1),(2,2),(3,1)):
        result, label = action(mode, budget=budget)
        choices.setdefault(result, label)
    actions = list(choices)
    if len(actions) == 1:
        return emit(actions[0], choices[actions[0]])
    rng = random.Random(91373 + 65537*snap.epoch + int(snap.now*1000))
    costs = rollout_costs(public, snap, actions, rng, k=8)
    selected = actions[min(range(len(costs)), key=costs.__getitem__)]
    return emit(selected, choices[selected])


def decide(name, public, snap, timing):
    name = ALIASES.get(name, name)
    if name in MODERN:
        return modern_action(name, public, snap, timing)
    if name == "no_update":
        return snap.plan, "none", (), timing
    if name not in LEGACY:
        raise ValueError(name)
    candidate = commit_blind_repair(public, snap)
    if candidate == snap.plan:
        return candidate, "none", (), timing
    mapping = {"rescue_pause": "pause", "occ_retry": "occ", "direct_atomic": "atomic"}
    if name in mapping:
        return candidate, mapping[name], (), timing
    edges = _edges(public, snap, changed_rows(snap.plan, candidate))
    if name == "old_edge":
        guards = tuple(sorted(set().union(*edges)))
    elif name == "unit_min":
        guards = solve_direct_cover(edges)
    else:
        k = len(solve_direct_cover(edges))
        horizon = timing.prep(public, snap.now+timing.c*public.median, k)
        guards = solve_direct_cover(edges, "static_d", collateral=static_overlap(public, snap, candidate, horizon))
    return candidate, "strict", guards, timing


def policy(name):
    def run(public, snapshot, timings):
        return decide(name, public, snapshot, timings)
    return run


no_update, rescue_pause, old_edge, unit_min, static_d, occ_retry = map(policy, LEGACY)
ca_optimistic, ca_always_guard, ca_heur, ca_rollout_mpc, direct_atomic = map(policy, MODERN)
imminence_heur, rollout_mpc = ca_heur, ca_rollout_mpc
