"""Relaxed temporal reachability, direct hitting sets and suffix validation."""
from .forecast import forecast, initial_calendars
from .instances import EPS, valid_plan


def changed_rows(old, candidate):
    return tuple(i for i, (a, b) in enumerate(zip(old, candidate)) if a != b)


def compute_active_race_set(public, snapshot, candidate, t_prep, alpha_min=None, *, resource_plan=None):
    """Exact propagation of the stated relaxation, not an exact feasible schedule.

    Unknown resource contenders are relaxed. Fixed occupied stations, in-flight
    legs, nonpreemptive occupants and known blackout intervals cannot be bypassed.
    For lognormal durations the sound distribution-free floor is zero.
    """
    floor = (public.alpha_min if public.tail == "bounded" else 0.) if alpha_min is None else alpha_min
    free, pos, stations, ends = initial_calendars(public, snapshot, floor)
    old = snapshot.plan if resource_plan is None else resource_plan
    slack = {}
    for i, task in enumerate(public.tasks):
        if snapshot.starts[i] is not None:
            continue
        s = task.station
        earliest = stations[s]
        for p in task.pred:
            earliest = max(earliest, ends[p])
            # A common robot physically leaves its predecessor's station after
            # completion. Intermediate visits cannot beat the straight-line leg.
            for r in old[i].team:
                if r in old[p].team:
                    earliest = max(earliest, ends[p] + public.travel(r, public.tasks[p].station, s))
        for r in old[i].team:
            earliest = max(earliest, free[r] + public.travel(r, pos[r], s))
        ends[i] = earliest + floor*task.nominal
        if candidate is None or candidate[i] != old[i]:
            slack[i] = earliest - t_prep
    return frozenset(i for i, v in slack.items() if v <= EPS), slack


def reconcile_suffix(public, snapshot, old_plan, candidate, started_set):
    """Task priorities are dispatch preferences, not hard resource-order arcs.

    Remaining legal row assignments always have a feasible serial topological
    schedule after the fixed prefix. Forecast acceptance uses the same public
    nominal objective as repair. Linear for bounded row size/priority alphabet.
    """
    if not valid_plan(public, candidate):
        return old_plan, False, {"reason": "invalid_row"}
    prio = team = 0
    rows = list(candidate)
    for i in started_set:
        if rows[i] != old_plan[i]:
            if rows[i].team == old_plan[i].team:
                prio += 1
            else:
                team += 1
            rows[i] = old_plan[i]
    rows = tuple(rows)
    stats = {"priority_absorbed": prio, "teams_restored": team}
    if rows == old_plan:
        return old_plan, False, dict(stats, reason="empty_suffix")
    base = forecast(public, snapshot, old_plan)
    diff = forecast(public, snapshot, rows, base).wt - base.wt
    good = diff <= EPS
    return rows if good else old_plan, good, dict(stats, forecast_delta=diff,
                                                  reason="compatible" if good else "degrading")


def static_overlap(public, snapshot, candidate, horizon):
    base = forecast(public, snapshot, snapshot.plan)
    return [(frozenset(public.resources(i, row)),
             max(0., min(base.ends[i], horizon)-max(base.starts[i], snapshot.now)))
            for i, row in enumerate(snapshot.plan)
            if snapshot.starts[i] is None and row == candidate[i]]


def static_d_value(resources, collateral):
    chosen = frozenset(resources)
    return sum(cost for edge, cost in collateral if chosen & edge)


def minimal_cover(resources, edges):
    chosen = set(resources)
    for r in sorted(resources, reverse=True):
        chosen.remove(r)
        if any(chosen.isdisjoint(e) for e in edges):
            chosen.add(r)
    return tuple(sorted(chosen))


def solve_direct_cover(edges, method="exact", weights=None, collateral=()):
    """Exact unit cover or exact min-D at k*, and weighted greedy alternatives."""
    edges = tuple(sorted(set(map(frozenset, edges)), key=lambda e: (len(e), sorted(e))))
    if not edges:
        return ()
    if any(not e for e in edges):
        raise ValueError("uncoverable empty edge")
    if method not in ("exact", "weighted_greedy", "static_d"):
        raise ValueError(method)
    hits = {}
    for j, edge in enumerate(edges):
        for r in edge:
            hits[r] = hits.get(r, 0) | (1 << j)
    all_bits = (1 << len(edges))-1
    left, greedy = all_bits, []
    while left:
        r = min((r for r, m in hits.items() if m & left),
                key=lambda r: ((weights or {}).get(r, 1.)/(hits[r] & left).bit_count(), r))
        greedy.append(r)
        left &= ~hits[r]
    best = minimal_cover(greedy, edges)
    if method == "weighted_greedy":
        return best
    def score(chosen):
        return (len(chosen), static_d_value(chosen, collateral) if method == "static_d" else 0, chosen)
    incumbent = score(best)
    seen = {}
    def visit(left, chosen):
        nonlocal incumbent
        if not left:
            val = score(tuple(sorted(chosen)))
            if val < incumbent:
                incumbent = val
            return
        if len(chosen) >= incumbent[0]:
            return
        # A packing of uncovered, pairwise resource-disjoint edges is a lower bound.
        used = set()
        packing = 0
        bits = left
        while bits:
            bit = bits & -bits
            edge = edges[bit.bit_length()-1]
            if used.isdisjoint(edge):
                used.update(edge)
                packing += 1
            bits ^= bit
        if len(chosen) + packing > incumbent[0]:
            return
        if method == "exact" and seen.get(left, len(edges)+1) < len(chosen):
            return
        seen[left] = len(chosen)
        edge = edges[(left & -left).bit_length()-1]
        for r in sorted(edge, key=lambda r: (-(hits[r] & left).bit_count(), r)):
            visit(left & ~hits[r], (*chosen, r))
    visit(all_bits, ())
    return incumbent[2]
