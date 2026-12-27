"""Public serial schedule generation. A common dispatch prefix is reusable.

Fixed 16 priority buckets and bounded coalition size keep a forecast linear in
tasks, robots and precedence arcs. Reservations are provisional in this model;
a physical leg already in flight always reaches its destination.
"""
from collections import deque
from dataclasses import dataclass


def dispatch_order(public, snapshot, plan):
    pending = [s is None for s in snapshot.starts]
    buckets = [deque() for _ in range(16)]
    degree = [0]*len(plan)
    mask = 0
    for i, task in enumerate(public.tasks):
        if pending[i]:
            degree[i] = sum(pending[p] for p in task.pred)
            if not degree[i]:
                k = plan[i].priority
                buckets[k].append(i)
                mask |= 1 << k
    while mask:
        k = (mask & -mask).bit_length()-1
        i = buckets[k].popleft()
        if not buckets[k]:
            mask &= ~(1 << k)
        yield i
        for j in public.successors[i]:
            degree[j] -= 1
            if degree[j] == 0:
                k = plan[j].priority
                buckets[k].append(j)
                mask |= 1 << k


def initial_calendars(public, snap, factor=1.):
    now = snap.now
    free = [max(now, t) for t in snap.unavailable_until]
    pos = list(snap.positions)
    stations = [now]*len(public.stations)
    ends = list(snap.finishes)
    for r, leg in enumerate(snap.legs):
        if leg is not None:
            pos[r], at = leg
            free[r] = max(free[r], at)
    for i, start in enumerate(snap.starts):
        if start is not None and ends[i] is None:
            task = public.tasks[i]
            end = max(now, start + factor*task.nominal)
            ends[i] = stations[task.station] = end
            for r in snap.plan[i].team:
                free[r] = max(free[r], end)
                pos[r] = task.station
    return free, pos, stations, ends


@dataclass(slots=True)
class Forecast:
    wt: float
    starts: list
    ends: list
    order: list
    plan: tuple


def forecast(public, snap, plan, base=None, order=None):
    free, pos, stations, ends = initial_calendars(public, snap)
    starts = list(snap.starts)
    if order is None:
        order = list(dispatch_order(public, snap, plan))
    reuse = base is not None
    for index, i in enumerate(order):
        task, row = public.tasks[i], plan[i]
        s = task.station
        reuse = reuse and i == base.order[index] and row == base.plan[i]
        if reuse:
            start, end = base.starts[i], base.ends[i]
        else:
            start = stations[s]
            for p in task.pred:
                start = max(start, ends[p])
            for r in row.team:
                start = max(start, free[r] + public.travel(r, pos[r], s))
            end = start + task.nominal
        starts[i], ends[i], stations[s] = start, end, end
        for r in row.team:
            free[r], pos[r] = end, s
    wt = sum(w * max(0., f-d) for w, f, d in zip(snap.weights, ends, snap.deadlines))
    return Forecast(wt, starts, ends, order, plan)
