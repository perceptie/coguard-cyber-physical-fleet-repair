"""Exercise both cost constructions on the published discrete-event executor.

Uses exact integer and dyadic event times. Only the two jobs identified in
the first construction change priority. The program checks every full cover
of their incumbent edges, including nonminimal ones. For Theorem 6, it
regenerates the spatial instance and enumerates both cover examples.
Add --zone-policy after building the native kernel to also regenerate
the second proposal with the frozen network on CPU.
"""

import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from coguard.formal import compute_active_race_set
from coguard.instances import Robot, Row, Task, Timing, make_public
from coguard.simulator import Floor, initial_snapshot


def all_subsets(resources):
    values = sorted(resources)
    for size in range(len(values) + 1):
        for subset in combinations(values, size):
            yield frozenset(subset)


def unit(station, duration, due, preds=()):
    return Task(station, (0,), duration, preds, 1.0, due)


def instance(tasks, priorities, running):
    robots = (Robot(0, 1.0, 0), Robot(0, 1.0, 1))
    rows = [Row(rank, (task.station,)) for rank, task in zip(priorities, tasks)]
    model = make_public(((0.0, 0.0), (1.0, 0.0)), robots, tasks, rows, 1.0, 1.0)
    initial = initial_snapshot(model)
    starts = (0.0,) * running + (None,) * (len(tasks) - running)
    return model, replace(initial, starts=starts)


def run(model, initial, candidate, selected, prepare, phase):
    floor = Floor(model, initial, [job.nominal for job in model.tasks])
    timing = Timing(c=0.0, g=0.0, w_wait=prepare / model.median, delta_phase=phase)
    floor.begin(candidate, "selective", selected, timing, inst=0.0, prep=prepare)
    floor.run()
    assert all(finish is not None for finish in floor.finishes)
    assert not floor.selected and not floor.participant
    cost = sum(max(0.0, f - task.deadline) for task, f in zip(model.tasks, floor.finishes))
    return cost, floor


def excessive(n):
    loose = 10 * n + 30
    tasks = [unit(0, 1.0, loose), unit(1, 4.0, loose)]
    tasks += [
        unit(0, 3.0, 1 + 3 * j, (j,)) if j > 1 else unit(0, 3.0, 4.0, (0,)) for j in range(1, n + 1)
    ]
    tasks += [unit(0, 1.0, loose, (1,)), unit(1, 1.0, loose, (1,)), unit(1, 1.0, 4.0, (1,))]
    model, obs = instance(tasks, [2, 2] + [2] * n + [10, 4, 8], 2)
    desired = list(obs.plan)
    desired[-3], desired[-1] = Row(9, (0,)), Row(1, (1,))
    desired = tuple(desired)
    frontier, offsets = compute_active_race_set(model, obs, desired, 3.0)
    assert not frontier and len(offsets) == 2 and set(offsets.values()) == {1.0}
    edges = {i: set(model.resources(i, obs.plan[i])) for i in offsets}
    universe = set.union(*edges.values())

    # The same lower bounds describe the deadline for every held subset.
    for held in all_subsets(universe):
        deadline = min(
            (3 + offsets[i] for i, e in edges.items() if not held & e), default=float("inf")
        )
        for h in (0.0, 2.0, 3.0, 4.0, 5.0):
            target, _ = compute_active_race_set(model, obs, desired, h)
            assert (h < deadline) == all(held & edges[i] for i in target)
    covers = [held for held in all_subsets(universe) if all(held & e for e in edges.values())]
    assert len(covers) == 9
    for guard in [frozenset(), *covers]:
        cost, floor = run(model, obs, desired, guard, 2.0, 0.5)
        assert cost == (2 * n + 1 if guard else 1)
        assert floor.starts[2] == (3.0 if guard else 1.0)
        assert floor.finishes[-1] == 5.0
        assert floor.plan == desired and floor.epoch == 1
        assert [e["t"] for e in floor.events if e["event"] == "COMMIT"] == [3.0]


def late(n, d):
    due = (10 * n + 30) * d
    tasks = [unit(1, d / 2, d / 4), unit(0, 2 * d, due, (0,))]
    tasks += [unit(0, d / 4, 1.5 * d + j * d / 4, (j,) if j > 1 else (0,)) for j in range(1, n + 1)]
    model, obs = instance(tasks, [2, 1] + [2] * n, 1)
    desired = list(obs.plan)
    desired[1] = Row(5, (0,))
    desired = tuple(desired)
    only, _ = compute_active_race_set(model, obs, desired, d)
    assert only == {1}
    for guard in ((), (len(model.robots),)):
        cost, floor = run(model, obs, desired, guard, d, d / 4)
        if guard:
            assert floor.plan == desired and floor.starts[2] == 1.5 * d and cost == d / 4
        else:
            assert floor.starts[1] == d / 2 and floor.finishes[1] == 2.5 * d
            assert floor.plan == obs.plan and cost >= d / 4 + n * d


def zone_plan(model, snapshot, groups):
    """Generate one proposal on a development instance. No timing measurement."""
    import os
    from hashlib import sha256

    folder = Path(__file__).resolve().parents[1] / "checkpoints"
    os.environ.update(COGUARD_TRAINING=str(folder), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from coguard_v2.publication_core import network
    from coguard_v2.zone_policy import ZonePolicy

    name = "coguard_v2_best.pt"
    digest = sha256((folder / name).read_bytes()).hexdigest()
    assert digest == "d9060a7de24ddeee1307ed15fbad540434bd84261215dbc5d38f1634a3c39b37"
    policy = ZonePolicy(
        model, "balanced", network(name, "cpu"), "coguard2_zone_g", "cpu", 25000 + 4321
    )
    proposal, mode, guards, _ = policy(model, snapshot, Timing())
    assert [list(g) for g in policy.a.sites] == groups
    assert policy.decisions[0]["cross_zone_proposed_rows"] == 0
    assert mode == "optimistic" and not guards
    assert all(old != new for old, new in zip(snapshot.plan, proposal))
    print("Zone-G changed all 400 rows. It requested no guards.")
    return proposal


def cross_zone(use_network=False):
    from coguard_v2.instances_v2 import generate_instance

    model, _ = generate_instance(25000, "xxl", "balanced")
    obs = initial_snapshot(model)
    desired = list(obs.plan)
    for i in (9, 11):
        assert desired[i].priority == 8
        desired[i] = Row(7, desired[i].team)
    frontier, _ = compute_active_race_set(model, obs, tuple(desired), 2.0)
    assert frontier == {9, 11}
    assert len(model.robots) == 100 and len(model.stations) == 16
    # Reconstruct the serpentine partition directly from station coordinates.
    path = []
    for j, y in enumerate(sorted({y for x, y in model.stations})):
        row = sorted((a, k) for k, (a, b) in enumerate(model.stations) if b == y)
        path.extend(k for _, k in (row[::-1] if j % 2 else row))
    zones = round(len(path) / 5)
    assert zones == 3
    q, r = divmod(len(path), zones)
    groups = [path[j * q + min(j, r) : (j + 1) * q + min(j + 1, r)] for j in range(zones)]

    def optimum(edges):
        if not edges:
            return 0
        return next(len(s) for s in all_subsets(set.union(*edges)) if all(s & e for e in edges))

    edges = {i: set(model.resources(i, obs.plan[i])) for i in frontier}
    assert edges == {9: {75, 16, 89, 102}, 11: {75, 73, 26, 110}}
    assert edges[9] & edges[11] == {75}
    assert optimum(list(edges.values())) == 1
    local = [
        optimum([edges[i] for i in frontier if model.tasks[i].station in group]) for group in groups
    ]
    assert sorted(local) == [0, 1, 1]

    # Every pending row changes in the second example. The incumbent lower
    # bounds need only this mask. Without a network, mark each row as changed
    # by changing its priority. Never present this proxy as the decoded plan.
    if use_network:
        desired = zone_plan(model, obs, groups)
    else:
        desired = tuple(Row((row.priority + 1) % 16, row.team) for row in obs.plan)
    h = 0.91
    frontier, offsets = compute_active_race_set(model, obs, desired, h)
    assert len(offsets) == 400
    ids = sorted(offsets, key=offsets.get)
    assert ids[:6] == [392, 306, 209, 60, 225, 303] and set(ids[:6]) == frontier
    assert offsets[ids[5]] < 0 < offsets[ids[6]]
    edges = {i: set(model.resources(i, obs.plan[i])) for i in frontier}
    local = [
        optimum([edges[i] for i in frontier if model.tasks[i].station in group]) for group in groups
    ]
    cover = {101, 21, 88, 78}
    disjoint = (392, 306, 209, 225)
    assert all(cover & e for e in edges.values())
    assert all(edges[i].isdisjoint(edges[j]) for i, j in combinations(disjoint, 2))
    size = optimum(list(edges.values()))
    assert local == [2, 2, 1] and size == len(disjoint) == len(cover) == 4
    print("Verified two separate cover comparisons: 2 to 1 and 5 to 4.")
    return {"rows": len(frontier), "local": sum(local), "global": size}


def run_all():
    if not __debug__:
        sys.exit("Python assertions must be enabled.")
    for n in (1, 2, 5, 25, 100):
        excessive(n)
        for d in (0.5, 1.0, 4.0):
            late(n, d)
    print("80 executor runs verified for Theorem 3, plus guard/deadline equivalence checks.")
    if sys.argv[1:] not in ([], ["--zone-policy"]):
        sys.exit("Usage: python3 supplementary/executor_examples.py [--zone-policy]")
    cross_zone(use_network=bool(sys.argv[1:]))


if __name__ == "__main__":
    run_all()
