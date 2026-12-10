"""Public comparison policies and training-only portfolio teacher."""

from math import log
from random import Random

from .baselines import ca_optimistic
from .forecast import dispatch_order, forecast, initial_calendars
from .formal import compute_active_race_set
from .instances import Row
from .planner import commit_blind_repair


def greedy_rec(public, snap, timing):
    plan = commit_blind_repair(public, snap)
    return plan, "optimistic" if plan != snap.plan else "none", (), timing


atc_resident_rec = ca_optimistic


def urgency(public, snap):
    due, weight = list(snap.deadlines), list(snap.weights)
    for i in reversed(range(len(due))):
        if snap.starts[i] is None:
            for p in public.tasks[i].pred:
                due[p] = min(due[p], due[i] - public.tasks[i].nominal)
                weight[p] = max(weight[p], weight[i])
    return due, weight


def dynamic_rec(public, snap, timing):
    """Calendar-based coalition teacher with urgency propagated along the public DAG."""
    due, weight = urgency(public, snap)
    free, pos, stations, ends = initial_calendars(public, snap)
    queues = [[] for _ in stations]
    pools = [[r for r, robot in enumerate(public.robots) if robot.role == k] for k in range(3)]
    rows = list(snap.plan)
    for i, task in enumerate(public.tasks):
        if snap.starts[i] is None:
            queues[task.station].append(i)
    for queue in queues:
        for high in (True, False):
            group = sorted((i for i in queue if (weight[i] >= 10) == high),
                           key=lambda i: (due[i] + .65 * public.tasks[i].nominal
                                          - 2 * public.median * log(weight[i]), i))
            for j, i in enumerate(group):
                level = (0 if high else 4) + j * (4 if high else 12) // len(group)
                rows[i] = Row(level, rows[i].team)
    for i in dispatch_order(public, snap, rows):
        task = public.tasks[i]
        s = task.station
        ready = max([stations[s], *(ends[j] for j in task.pred)])
        team = []
        for role in task.roles:
            def cost(r):
                travel = public.travel(r, pos[r], s)
                arrival = free[r] + travel
                return (max(ready, arrival) + 1.6 * travel + .12 * free[r]
                        - .20 * (r in snap.plan[i].team), r)
            team.append(min((r for r in pools[role] if r not in team), key=cost))
        end = max([ready, *(free[r] + public.travel(r, pos[r], s) for r in team)]) + task.nominal
        ends[i] = stations[s] = end
        for r in team:
            pos[r], free[r] = s, end
        rows[i] = Row(rows[i].priority, tuple(team))
    plan = tuple(rows)
    if plan == snap.plan:
        return plan, "none", (), timing
    horizon = timing.prep(public, snap.now + timing.c * public.median, 1)
    race, _ = compute_active_race_set(public, snap, plan, horizon)
    urgent_stations = {public.tasks[i].station for i in range(len(plan))
                       if weight[i] >= 10 and snap.starts[i] is None}
    candidates = [i for i in race if weight[i] < 10 and public.tasks[i].station in urgent_stations]
    if candidates:
        i = max(candidates, key=lambda j: public.tasks[j].nominal)
        return plan, "selective", (len(public.robots) + public.tasks[i].station,), timing
    return plan, "optimistic", (), timing


def lns_rec(public, snap, timing, rounds=16):
    """Destroy critical blocks and reinsert rows by nominal forecast descent."""
    resident = atc_resident_rec(public, snap, timing)[0]
    dynamic = dynamic_rec(public, snap, timing)[0]
    best = min((forecast(public, snap, p) for p in (resident, dynamic, snap.plan)), key=lambda f: f.wt)
    if not best.order:
        return best.plan, "none", (), timing
    rng = Random(191 + int(1000 * snap.now) + 101 * snap.epoch)
    pools = [[r for r, robot in enumerate(public.robots) if robot.role == k] for k in range(3)]
    for step in range(rounds):
        pressure = {i: snap.weights[i] * max(0., best.ends[i] - snap.deadlines[i]) for i in best.order}
        # Backtrack tight predecessor, workstation and robot arcs in the incumbent schedule.
        parent = {}
        last = {}
        for i in best.order:
            resources = public.resources(i, best.plan[i])
            prev = set(public.tasks[i].pred) | {last[r] for r in resources if r in last}
            eligible = [p for p in prev if p in pressure]
            if eligible:
                parent[i] = max(eligible, key=best.ends.__getitem__)
            last.update((r, i) for r in resources)
        hot = sorted(best.order, key=pressure.get, reverse=True)
        head = hot[rng.randrange(min(len(hot), 6))] if step % 4 != 3 else rng.choice(hot)
        block = [head]
        while len(block) < 2 + step % 4 and block[-1] in parent:
            block.append(parent[block[-1]])
        rows = list(best.plan)
        for i in block:
            task = public.tasks[i]
            options = {rows[i], resident[i], dynamic[i], snap.plan[i]}
            for level in (0, max(0, rows[i].priority-2), min(15, rows[i].priority+2)):
                options.add(Row(level, rows[i].team))
            for k, r in enumerate(rows[i].team):
                others = set(rows[i].team) - {r}
                pool = [j for j in pools[public.robots[r].role] if j not in others and j != r]
                if pool:
                    alt = rng.choice(pool)
                    options.add(Row(rows[i].priority, rows[i].team[:k] + (alt,) + rows[i].team[k+1:]))
            # Randomized destruction allows coordinated changes to escape a one-row local optimum.
            if step % 3 == 2 and i != block[-1]:
                rows[i] = rng.choice(sorted(options, key=lambda row: (row.priority, row.team)))
                continue
            local = None
            for option in sorted(options, key=lambda row: (row.priority, row.team)):
                rows[i] = option
                f = forecast(public, snap, tuple(rows), best)
                if local is None or f.wt < local.wt:
                    local = f
            rows[i] = local.plan[i]
        trial = forecast(public, snap, tuple(rows), best)
        if trial.wt < best.wt:
            best = trial
    return best.plan, "optimistic" if best.plan != snap.plan else "none", (), timing

