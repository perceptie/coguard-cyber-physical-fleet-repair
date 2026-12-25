"""Optional post-check for adaptive, single-graph covering.

Run `python supplementary/checked_cover.py` with NumPy and CPU PyTorch.
The archived experiments used fixed_cover unchanged. This supplement checks
the proposed resource set before acquisition. It makes no claim about realized
hold intervals or the incidence of this example in the experimental archive.
"""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from coguard.formal import solve_direct_cover
from coguard.instances import EPS, Robot, Row, Task, Timing, make_public
from coguard.simulator import initial_snapshot
from coguard_v2 import lease_channel
from coguard_v2.hgat_v2 import build_repair_graph, fixed_cover


def horizon(p, snap, tm, k, pd):
    """Return the screening duration relative to the observation cut."""
    if tm.ms_per_unit is not None:
        return float("inf")  # Live-clock covering screens every changed row.
    nominal = tm.prep(p, snap.now + tm.c * p.median, k) - snap.now
    _, length = lease_channel.risk_lease(pd, k, tm, p.median)
    return max(nominal, lease_channel.lease_horizon(tm, p.median, k, length))


def uncovered(p, snap, tm, graph, changed, guards, pd):
    """Return the edited incumbent rows missed at the actual guard count."""
    held = set(guards)
    limit = horizon(p, snap, tm, len(held), pd)
    rows = np.flatnonzero(changed & (graph.lower <= limit + EPS))
    return tuple(int(i) for i in rows if held.isdisjoint(p.resources(i, snap.plan[i])))


def checked_cover(p, snap, tm, graph, changed, scores, guards, pd):
    """Complete an adaptive cover using the acquisition policy's loss estimate.

    Keep the cut, timing, skew bound and loss estimate fixed. The horizon can
    move in either direction as k changes. Each failed check adds at least one
    new incumbent resource, so the loop terminates within |U| additions.
    The result need not be minimal. Recompute the lease for its final size.
    """
    held = set(guards)
    weights = dict(enumerate(np.exp(-np.clip(scores, -3, 3))))
    while True:
        missing = uncovered(p, snap, tm, graph, changed, held, pd)
        if not missing:
            return tuple(sorted(held))
        edges = [p.resources(i, snap.plan[i]) for i in missing]
        held.update(solve_direct_cover(edges, "weighted_greedy", weights))


def verify_example():
    p = make_public(
        [(0, 0), (1, 0)], [Robot(0, 1., i) for i in range(2)],
        [Task(i, (0,), 10., (), 1., 40.) for i in range(2)],
        [Row(8, (i,)) for i in range(2)],
    )
    snap = replace(initial_snapshot(p), unavailable_until=(10., 22.4))
    proposal = tuple(replace(row, priority=1) for row in snap.plan)
    changed = np.array([a != b for a, b in zip(snap.plan, proposal)])
    scores = np.zeros(len(p.robots) + len(p.stations))
    tm = Timing()
    channel = lease_channel.Channel()
    channel.sends = {i: [0., None] for i in range(2)}  # Two missing receipts.
    estimate = channel.observe(snap.now)
    with patch.object(lease_channel, "SKEW", 0.):
        graph = build_repair_graph(p, snap, tm, pd=estimate)
        pd = float(graph.context[10])  # Same precision as the admission head.
        args = p, snap, tm, graph, changed
        h = [horizon(p, snap, tm, k, pd) for k in range(3)]
        assert h[2] < graph.lower[1] <= min(h[0], h[1])
        original = fixed_cover(*args, scores, lease="adaptive", pd=pd)
        assert original == (0,) and uncovered(*args, original, pd) == (1,)
        repaired = checked_cover(*args, scores, original, pd)
        assert repaired == (0, 1) and not uncovered(*args, repaired, pd)
        assert checked_cover(*args, scores, repaired, pd) == repaired
        print("Screening durations at k = 0, 2, 1:", *(round(h[k], 8) for k in (0, 2, 1)))
        print("Frozen fixed_cover:", original, "missed rows:", uncovered(*args, original, pd))
        print("Optional checked_cover:", repaired, "missed rows:", uncovered(*args, repaired, pd))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable witness assertions.")
    verify_example()
