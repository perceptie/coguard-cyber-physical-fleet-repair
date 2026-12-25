"""Deterministic nominal priority/coalition search with optional commit risk."""
from collections import Counter
from dataclasses import dataclass
from math import exp

from .forecast import dispatch_order, forecast, initial_calendars
from .formal import compute_active_race_set
from .instances import EPS, Row


def trim_tasks(snapshot, candidate, tasks):
    rows = list(candidate)
    for i in tasks:
        rows[i] = snapshot.plan[i]
    return tuple(rows)


@dataclass
class Frame:
    old: object
    new: object
    earliest: dict
    ancestors: set


def station_coalitions(public, snap, pending, priority):
    """A spatial CA-Repair neighborhood. Preserve a station's role coalition across jobs.

    One station can run only one job at a time. A resident robot of each required
    role avoids repeated cross-station travel and cross-station resource conflicts.
    The short-fleet fallback shares robots, with preference for shorter repositioning.
    """
    nstations = len(public.stations)
    demand = Counter(public.tasks[i].station for i in pending)
    slots = {}
    for i in pending:
        task = public.tasks[i]
        for role, cnt in Counter(task.roles).items():
            slots[role,task.station] = max(slots.get((role,task.station),0),cnt)
    free, pos, _, _ = initial_calendars(public,snap)
    by_role = {}
    for r,robot in enumerate(public.robots):
        by_role.setdefault(robot.role,[]).append(r)
    assigned = {}
    for role,robots in by_role.items():
        used = set()
        stations = [s for s in range(nstations) if (role,s) in slots]
        for s in sorted(stations,key=lambda s:(-demand[s],public.stations[s])):
            def arrival(r):
                return free[r]-snap.now+public.travel(r,pos[r],s)
            ranked = sorted(robots,key=lambda r:(r in used,arrival(r),-public.robots[r].speed))
            assigned[role,s] = ranked[:slots[role,s]]
            used.update(assigned[role,s])
    rows = list(priority)
    for i in pending:
        task = public.tasks[i]
        seen = {}
        team = []
        for role in task.roles:
            k = seen.get(role,0)
            team.append(assigned[role,task.station][k])
            seen[role] = k+1
        rows[i] = Row(priority[i].priority,tuple(team))
    return tuple(rows)


def dispatch_priorities(public,snap,pending,coalition,ancestors):
    """Station-local apparent tardiness cost with precedence urgency propagation.

    A ready-list simulation ranks jobs using public nominal durations. The 16
    priority levels remain executable W1 rows. Robots and workstations retain
    their physical feasibility checks in the authoritative executor.
    """
    rows = list(coalition)
    free,pos,station,ends = initial_calendars(public,snap)
    tasks = public.tasks
    due = list(snap.deadlines)
    w = list(snap.weights)
    for i in reversed(pending):
        for parent in tasks[i].pred:
            if snap.starts[parent] is None:
                due[parent] = min(due[parent],due[i]-tasks[i].nominal)
                w[parent] = max(w[parent],w[i])
    remaining = set(pending)
    degree = [0]*len(tasks)
    release = [snap.now]*len(tasks)
    for i in pending:
        for parent in tasks[i].pred:
            if parent in remaining:
                degree[i] += 1
            else:
                release[i] = max(release[i],ends[parent])
    ready = {i for i in pending if not degree[i]}
    # Task rows in this neighborhood share station-role coalitions. Update each
    # affected membership's earliest arrival once when its robot calendar changes.
    by_robot = [set() for _ in public.robots]
    group = [(t.station,row.team) for t,row in zip(tasks,coalition)]
    arrival_by_team = {}
    def arrival(key):
        site,team = key
        return max(free[r]+public.travel(r,pos[r],site) for r in team)
    for i in pending:
        key = group[i]
        if key not in arrival_by_team:
            arrival_by_team[key] = arrival(key)
            for r in key[1]:
                by_robot[r].add(key)
    atc_weight = [w_i/t.nominal for w_i,t in zip(w,tasks)]
    inv_scale = 1/(3*public.median)
    sequence = [[] for _ in station]
    while ready:
        selected, best = None,None
        for i in ready:
            task = tasks[i]
            s = task.station
            start = max(arrival_by_team[group[i]],station[s],release[i])
            end = start+task.nominal
            # Scarce workstations can dispatch independently. Idle gaps penalize
            # blocked jobs, while service time and due date order feasible work.
            slack = max(0.,due[i]-end)
            priority = atc_weight[i] * exp(-min(80.,slack*inv_scale))
            key = (round(start/public.median),-priority,start,task.deadline,task.nominal)
            if best is None or key < best:
                selected,best,best_end = i,key,end
        i = selected
        s = tasks[i].station
        ready.remove(i)
        remaining.remove(i)
        sequence[s].append(i)
        ends[i] = station[s] = best_end
        for r in coalition[i].team:
            free[r],pos[r] = best_end,s
        touched = set().union(*(by_robot[r] for r in coalition[i].team))
        for key in touched:
            arrival_by_team[key] = arrival(key)
        for j in public.successors[i]:
            if j in remaining:
                release[j] = max(release[j],best_end)
                degree[j] -= 1
                if not degree[j]:
                    ready.add(j)
    for queue in sequence:
        for high in (True,False):
            group = [i for i in queue if (i in ancestors)==high]
            for order,i in enumerate(group):
                level = (0 if high else 4) + order*(4 if high else 12)//len(group)
                rows[i] = Row(level,coalition[i].team)
    return tuple(rows)


def spatial_repair(public, snap, t_prep, blind=False):
    old = snap.plan
    pending = [i for i, s in enumerate(snap.starts) if s is None]
    urgent = {i for i in pending if snap.weights[i] >= 10}
    if not urgent:
        return old, None
    ancestors = set(urgent)
    for i in reversed(pending):
        if i in ancestors:
            ancestors.update(p for p in public.tasks[i].pred if snap.starts[p] is None)
    _, earliest = compute_active_race_set(public, snap, None, snap.now)
    horizon = t_prep - snap.now
    priority = tuple(Row(0 if i in urgent else 1, row.team) if i in ancestors else row
                     for i, row in enumerate(old))
    order = list(dispatch_order(public, snap, priority))
    free, pos, stations, ends = initial_calendars(public, snap)
    pools = {}
    for r, robot in enumerate(public.robots):
        pools.setdefault(robot.role, []).append(r)
    rows = list(priority)
    for i in order:
        task = public.tasks[i]
        s = task.station
        ready = max(stations[s], max((ends[p] for p in task.pred), default=snap.now))
        distances = public.distances[s]
        arrivals = [t + distances[home] / robot.speed for t, home, robot in zip(free, pos, public.robots)]
        old_team = old[i].team
        team = []
        for role in task.roles:
            team.append(min((r for r in pools[role] if r not in team),
                            key=lambda r: (arrivals[r], r not in old_team, r)))
        prior = max(ready, max(arrivals[r] for r in old_team))
        after = max(ready, max(arrivals[r] for r in team))
        if prior - after > (.45 if i in ancestors else 1.4):
            rows[i] = Row(priority[i].priority, tuple(team))
        end = max(ready, max(arrivals[r] for r in rows[i].team)) + task.nominal
        ends[i] = stations[s] = end
        for r in rows[i].team:
            free[r], pos[r] = end, s
    full = tuple(rows)
    focused = tuple(row if i in ancestors else old[i] for i, row in enumerate(full))
    candidates = [(priority, order), (full, order), (focused, order)]
    if not blind:
        imminent = [i for i in pending if earliest[i] <= horizon and i not in urgent]
        candidates.extend((trim_tasks(snap, b, imminent), None) for b in (full, focused))
        resident = station_coalitions(public, snap, pending, priority)
        candidates.append((resident, order))
        ranked = dispatch_priorities(public, snap, pending, resident, ancestors)
        candidates.append((ranked, None))
    load = Counter(public.tasks[i].station for i in pending)
    max_load = max(load.values())
    base = best = forecast(public, snap, old)
    score = base.wt
    seen = {old}
    for plan, ordering in candidates:
        if plan in seen:
            continue
        seen.add(plan)
        trial = forecast(public, snap, plan, base, ordering)
        cost = trial.wt
        if not blind:
            for i in pending:
                if old[i] != plan[i] and earliest[i] <= horizon:
                    cost += (1 + 3 * load[public.tasks[i].station] / max_load) * (1 + (old[i].team != plan[i].team))
        if cost < score - EPS:
            score, best = cost, trial
    return best.plan, Frame(base, best, earliest, ancestors)


def commit_blind_repair(public, snapshot, t_prep=None):
    return spatial_repair(public, snapshot, snapshot.now, blind=True)[0]


def commit_aware_repair(public, snapshot, t_prep):
    return spatial_repair(public, snapshot, t_prep)[0]


def prepare(public, snap, timing, blind=False):
    horizon = timing.prep(public, snap.now + timing.c * public.median, 1)
    return spatial_repair(public, snap, horizon, blind)
