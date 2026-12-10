"""Shared public action masks, surgical resource budgets and verified full covers."""
import numpy as np

from .formal import solve_direct_cover
from .instances import EPS
from .planner import trim_tasks

MODES = ("optimistic", "trim", "surgical_guard", "full_imminence_cover")

def structured_action(g, public, timing, scores=None, rng=None, teacher=None, ablation="full", *, force_mode=None):
    """Return the executed mode, trimmed tasks, guards, latent action path and its log probability.

    Teacher choices (mode, cover rule, trim depth) use public observations only. Private
    outcomes are computed separately by the training evaluator after each branch completes.
    """
    stochastic = rng is not None
    path, lp = [], 0.
    full_scope = ablation == "no_imminence" or timing.ms_per_unit is not None
    nr = len(g.robot)
    race = np.flatnonzero(g.race).tolist()
    eligible = np.flatnonzero(g.trimmable).tolist()
    can_trim = bool(eligible) and g.changed.sum() > 1
    if full_scope:
        race = np.flatnonzero(g.changed).tolist()
        if ablation == "no_imminence":
            eligible = np.flatnonzero(g.changed & (g.task[:, 9] > 0) & (g.task[:, 10] == 0)).tolist()
            can_trim = bool(eligible) and g.changed.sum() > 1
    legal = [0] + ([1] if can_trim else [])
    if g.surgical_pools[0].any() and ablation != "no_surgical":
        legal.append(2)
    if race:
        legal.append(3)
    rule = teacher[1] if teacher else None

    def pick(head, choices, values, *, preferred=None, uncovered=()):
        nonlocal lp
        if preferred is not None:
            chosen = preferred
        elif len(choices) == 1:
            chosen = choices[0]
        else:
            vector = np.asarray(values, dtype=np.float64)
            if stochastic:
                prob = np.exp(vector-vector.max())
                prob /= prob.sum()
                j = int(rng.choice(len(choices),p=prob))
                lp += np.log(prob[j])
            else:
                j = int(np.argmax(vector))
            chosen = choices[j]
        path.append((head, choices, chosen, list(uncovered)))
        return chosen

    forced = None
    if ablation == "always_optimistic":
        forced = 0
    elif ablation in ("always_guard", "no_reconcile"):
        legal = [3]
        forced = 3
    elif force_mode is not None:
        forced = force_mode if force_mode in legal else 0
    elif teacher:
        forced = teacher[0] if teacher[0] in legal else 0
    mode = pick(0,legal,scores[0][legal] if scores is not None else None,preferred=forced)
    def tied(values):
        # A deterministic selector cannot choose one of two indistinguishable
        # nodes equivariantly. Stop trimming or use the typed station cover.
        vec = np.asarray(values)
        return len(vec)>1 and np.count_nonzero(np.isclose(vec,vec.max(),atol=2e-6,rtol=1e-6))>1
    trimmed = []
    if mode == 1:
        if teacher:
            chosen = max(eligible, key=lambda i: (sum(
                (g.robot[r, -2] if r < nr else g.station[r-nr, -2])
                for r in g.resources[i]) - .035*g.task[i, 6], -g.task[i, 4]))
            values = None
        else:
            chosen = None
            values = scores[1][eligible]
        if not teacher and not stochastic and tied(values):
            mode = 0
        else:
            trimmed.append(pick(1, eligible, values, preferred=chosen))

    guards = []
    if mode == 2:
        query_tasks = np.flatnonzero(g.ancestors).tolist()
        features = np.vstack((g.robot[:, -5:], g.station[:, -5:]))
        for step, pool in enumerate(g.surgical_pools):
            available = [int(r) for r in np.flatnonzero(pool) if r not in guards]
            if not available:
                break
            options = available + ([-1] if step else [])
            if teacher:
                def rank(r):
                    demand, threat, duration, queued, downstream = features[r]
                    kind = r < nr
                    preferred_type = ((rule == "robot" and kind) or (rule == "station" and not kind) or
                                      (rule == "mixed" and step and kind != (guards[0] < nr)))
                    benefit = (demand + .02)*threat*(1.+duration)/(1.+queued+downstream)
                    return preferred_type, benefit
                chosen = -1 if step >= teacher[2] else max(available, key=rank)
                values = None
            else:
                chosen = None
                query = scores[5][query_tasks].mean(0)
                values = list(scores[3][available] + scores[4][available] @ query * 32**-.5)
                if step:
                    values.append(scores[2])
                if not stochastic and tied(values):
                    if not guards:
                        mode = 0
                    break
            choice = pick(2, options, values, preferred=chosen, uncovered=query_tasks)
            if choice == -1:
                break
            guards.append(choice)

    if mode == 3:
        changed = np.flatnonzero(g.changed).tolist()
        remaining = [i for i in changed if i not in trimmed]
        def scope(count):
            if full_scope:
                return remaining
            horizon = timing.prep(public, timing.c*public.median, count)
            return [i for i in remaining if g.earliest[i] <= horizon + EPS]
        while True:
            uncovered = [i for i in scope(len(guards)) if not any(r in guards for r in g.resources[i])]
            if not uncovered:
                break
            options = sorted({r for i in uncovered for r in g.resources[i]})
            if teacher:
                if rule == "unit":
                    preferred = solve_direct_cover([g.resources[i] for i in uncovered])[0]
                else:
                    counts = dict.fromkeys(options,0)
                    for i in uncovered:
                        for r in g.resources[i]:
                            counts[r] += 1
                    def utility(r):
                        load = g.robot[r,7] if r < nr else g.station[r-nr,3]
                        penalty = 1.
                        if rule == "load":
                            penalty += 10*load
                        elif rule == "robot" and r >= nr:
                            penalty += 20*load + 2
                        elif rule == "station" and r < nr:
                            penalty += 3
                        return counts[r]/penalty
                    preferred = max(options,key=utility)
                values = None
            else:
                preferred = None
                query = scores[5][uncovered].mean(0)
                values = scores[3][options] + scores[4][options] @ query * 32**-.5
                if not stochastic and tied(values):
                    count = 0
                    while True:
                        guards = sorted({g.resources[i][-1] for i in scope(count)})
                        if count==len(guards):
                            break
                        count = len(guards)
                    break
            guards.append(pick(2,options,values,preferred=preferred,uncovered=uncovered))
        while guards:
            indices = scope(len(guards))
            edges = [g.resources[i] for i in indices]
            small = list(guards)
            for r in reversed(guards):
                available = set(small)-{r}
                if all(not available.isdisjoint(e) for e in edges):
                    small.remove(r)
            if len(small) == len(guards):
                break
            guards = list(small)
        if not all(any(r in guards for r in g.resources[i]) for i in scope(len(guards))):
            raise RuntimeError("direct cover does not cover its own PREPARE horizon")
    return mode, tuple(trimmed), tuple(sorted(guards)), path, float(lp)


def wire(snap, candidate, timing, mode, trimmed, guards, ablation="full"):
    plan = trim_tasks(snap,candidate,trimmed) if trimmed else candidate
    name = ("optimistic","trim","selective","selective")[mode]
    if ablation == "no_reconcile":
        name = "strict"
    return plan, name, guards, timing



# The wire executor may receive equal-priority/equal-load resources. Learned
# portfolios omit ambiguous top-k boundaries instead of breaking ties by ID.
from dataclasses import dataclass
from .forecast import forecast

SUMMARY_DIM = 14
ACTION_CONTEXT_DIM = 3


@dataclass
class Portfolio:
    choices: tuple                  # (mode, trimmed task ids, guard ids)
    legal: np.ndarray               # optimistic remains the score anchor in strict mode
    summary: np.ndarray
    context: np.ndarray


def unique_best(ids, values):
    if not len(ids):
        return None
    top = np.isclose(values, np.max(values), rtol=1e-6, atol=2e-6)
    return int(ids[np.argmax(top)]) if top.sum() == 1 else None


def action_portfolio(g, public, snap, plan, tm, frame, scores, ablation="full"):
    """Enumerate and summarize executable actions before any stochastic outcome."""
    n = len(g.robot)
    features = np.concatenate((g.robot[:, -5:], g.station[:, -5:]))
    n_resources = len(features)
    choices = []
    keys = set()
    forced_full = ablation in ("no_reconcile", "always_guard")

    def add(mode, trimmed=(), guards=()):
        guards = tuple(sorted(guards))
        # Both selective paths use the same wire protocol. For a forced cover
        # the surgical candidates are never inserted.
        key = (("optimistic", "trim", "selective", "selective")[mode], trimmed, guards)
        if key not in keys:
            choices.append((mode, trimmed, guards))
            keys.add(key)

    add(0)
    if not forced_full and ablation != "always_optimistic":
        eligible = np.flatnonzero(g.trimmable)
        if len(eligible) and g.changed.sum() > 1:
            congestion = np.asarray([sum(features[r,3] for r in g.resources[i]) -
                                     .035*g.task[i,6] for i in eligible])
            task = unique_best(eligible, congestion + .05*np.tanh(scores[1][eligible]))
            if task is not None:
                add(1, (task,))
        if ablation != "no_surgical" and g.surgical_pools[0].any():
            threatened = np.flatnonzero(g.ancestors)
            learned = scores[3].copy()
            if len(threatened):
                learned += scores[4] @ scores[5][threatened].mean(0) * 32**-.5
            demand, threat, duration, queued, stalled = features.T
            structural = (demand + .02)*threat*(1.+duration)/(1.+queued+stalled)
            # A public congestion prior stabilizes resource proposals as the
            # encoder changes. Each budget contributes one learned top-k wire.
            rank = np.log1p(50.*structural) + .12*np.tanh(learned)
            chosen = []
            for pool in g.surgical_pools:
                ids = np.flatnonzero(pool)
                ids = ids[~np.isin(ids,chosen)] if chosen else ids
                resource = unique_best(ids,rank[ids])
                if resource is None:
                    break
                chosen.append(resource)
                if all(pool[r] for r in chosen):
                    add(2,guards=chosen)
            # Offer a distinct type-specific intervention only when that type
            # actually supports a near-term urgent/ancestor demand.
            for ids in (np.arange(n),np.arange(n,n_resources)):
                eligible_ids = ids[g.surgical_pools[0][ids] & (demand[ids] > 0)]
                resource = unique_best(eligible_ids,structural[eligible_ids])
                if resource is not None:
                    add(2,guards=(resource,))
    if ablation != "always_optimistic" and (forced_full or g.race.any() or tm.ms_per_unit is not None):
        mode, _, guards, _, _ = structured_action(g, public, tm, scores,
                                      ablation="no_imminence" if ablation=="no_imminence" else "always_guard", force_mode=3)
        add(mode, guards=guards)
        # Autoregressive cover with the same coverage/count fixed point, using
        # inverse public load as an alternate resource ranking. Ambiguous
        # utilities use the equivariant station fallback of structured_action.
        load = np.r_[g.robot[:,7],g.station[:,3]]
        # An exact load-weighted set-cover proposal discounts queue load at each draw.
        remaining = np.flatnonzero(g.changed)
        def race_for(count):
            if ablation == "no_imminence" or tm.ms_per_unit is not None:
                return remaining
            horizon = tm.prep(public, tm.c*public.median, count)
            return remaining[g.earliest[remaining] <= horizon + EPS]
        selected = []
        while True:
            uncovered = [i for i in race_for(len(selected)) if set(selected).isdisjoint(g.resources[i])]
            if not uncovered:
                break
            counts = np.bincount([r for i in uncovered for r in g.resources[i]], minlength=n_resources)
            ids = np.flatnonzero(counts)
            best = unique_best(ids, counts[ids]/(1.+10.*load[ids]))
            if best is None:
                selected = None
                break
            selected.append(best)
        if selected is not None:
            for r in reversed(selected.copy()):
                rest = set(selected)-{r}
                if all(not rest.isdisjoint(g.resources[i]) for i in race_for(len(selected))):
                    selected.remove(r)
            add(3, guards=selected)

    summary = np.zeros((len(choices), SUMMARY_DIM), np.float32)
    extra = np.zeros((len(choices), ACTION_CONTEXT_DIM), np.float32)
    legal = np.ones(len(choices), dtype=bool)
    horizons = {}
    pending = np.flatnonzero(g.task[:,9])
    downstream = np.maximum(0.,np.asarray(frame.old.ends)-snap.deadlines)*snap.weights
    downstream /= max(1.,frame.old.wt)
    for i in pending[::-1]:
        for parent in public.tasks[i].pred:
            downstream[parent] = max(downstream[parent],downstream[i])
    norm = max(1,len(pending))
    threat_ids = np.flatnonzero(features[:,0] > 0)
    for j, (mode, trimmed, guards) in enumerate(choices):
        legal[j] = not forced_full or mode == 3
        row = summary[j]
        row[mode] = 1
        if trimmed:
            adjusted = forecast(public,snap,trim_tasks(snap,plan,trimmed),base=frame.new)
            row[13] = (adjusted.wt-frame.new.wt)/max(1.,frame.old.wt)
        if not guards:
            continue
        count = len(guards)
        if count not in horizons:
            h = tm.prep(public,tm.c*public.median,count)
            active = np.flatnonzero(g.changed & (g.earliest <= h+EPS))
            # Public nominal service exposed within the acquisition horizon,
            # and unchanged work/descendant tardiness waiting on each resource.
            work = np.zeros((n_resources,3))
            for i in pending:
                near = g.earliest[i] <= h+EPS
                threat = g.task[i,0]/norm if near and not g.task[i,10] else 0.
                queued = g.task[i,0]/norm if not g.changed[i] else 0.
                stalled = downstream[i] if not g.changed[i] else 0.
                for r in g.resources[i]:
                    work[r,0] += threat
                    work[r,1] += queued
                    work[r,2] += stalled
            horizons[count] = ([g.resources[i] for i in active],work)
        edges,work = horizons[count]
        held = set(guards)
        ids = list(guards)
        row[4:9] = (count/n_resources, sum(r>=n for r in ids)/count,
                    tm.g*(1+(count-1)/2),
                    sum(not held.isdisjoint(edge) for edge in edges)/max(1,len(edges)),
                    sum(r in held for r in threat_ids)/max(1,len(threat_ids)))
        blocked,queue,stalled = work[ids].T
        row[9:13] = (blocked.sum(),blocked.max(),queue.sum(),queue.max())
        extra[j] = (np.log1p(count),stalled.sum(),stalled.max())
    return Portfolio(tuple(choices), legal, summary, extra)
