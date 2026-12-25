"""End-to-end dispatch, role-constrained coalition sampling and admission control.

Only Public, Snapshot and Timing cross the controller boundary. The typed encoder
supports disjoint batches of different sizes. All decoding likelihoods correspond
to actions before deterministic quantization and public protocol postprocessing.
"""
from dataclasses import dataclass
from math import log, pi

import numpy as np
import torch
from torch import nn

from .forecast import forecast, initial_calendars
from .formal import minimal_cover, solve_direct_cover
from .instances import EPS, Row
from .lns_baseline import urgency

MODES = ("optimistic", "surgical_1", "full_imminence_cover")
ABLATIONS = ("full", "no_learned_team", "no_learned_prio", "no_reconcile", "no_imminence", "always_guard")
SIGMA = .22
TEMPERATURE = .65
_CACHE = []


def topology(p):
    for public, static in _CACHE:
        if public is p:
            return static
    site = np.array([t.station for t in p.tasks])
    nominal = np.array([t.nominal for t in p.tasks])
    home = np.array([r.home for r in p.robots])
    roles = np.array([r.role for r in p.robots])
    speed = np.array([r.speed for r in p.robots])
    depth = [0] * len(site)
    descendants = [set() for _ in site]
    pred = [(j, i) for i, t in enumerate(p.tasks) for j in t.pred]
    for j, i in pred:
        depth[i] = max(depth[i], depth[j] + 1)
    for i in reversed(range(len(site))):
        for child in p.successors[i]:
            descendants[i].add(child)
            descendants[i].update(descendants[child])
    desc = np.array([(i, j) for i, downstream in enumerate(descendants) for j in downstream],
                    dtype=np.int64).reshape(-1, 2).T
    slots = np.array([i for i, t in enumerate(p.tasks) for _ in t.roles])
    distances = np.asarray(p.distances)
    other = distances.copy()
    np.fill_diagonal(other, np.inf)
    minimum = other.min(1)[:, None]
    # Distances are nonnegative and no entry is below the row minimum.
    nearest = other <= minimum + (1e-8 + 1e-7*minimum)
    travel = distances[None, :, :] / (speed[:, None, None] * p.median)
    static = (site, nominal, home, roles, speed, np.asarray(depth)/max(1, max(depth)), desc,
              np.array(pred, dtype=np.int64).reshape(-1, 2).T, slots, np.asarray(p.stations),
              distances, nearest, travel, tuple(t.roles for t in p.tasks))
    _CACHE.insert(0, (p, static))
    del _CACHE[2:]
    return static


@dataclass
class RepairGraph:
    task: np.ndarray
    robot: np.ndarray
    station: np.ndarray
    context: np.ndarray
    edge: np.ndarray
    relation: np.ndarray
    distance: np.ndarray
    site: np.ndarray
    pair: np.ndarray
    lower: np.ndarray
    pending: np.ndarray
    role: np.ndarray
    req: tuple
    old: tuple
    travel: np.ndarray
    pos: np.ndarray
    nominal: np.ndarray
    available: np.ndarray


def physical_features(site, travel, current, available, outage, slots, members, imminent, load, affinity):
    """Build all task/robot physical channels together from public graph columns."""
    nr = len(current)
    # Six channels repeat across every task at a station. Copy contiguous
    # station blocks once, then scatter the two task-dependent channels.
    ns = len(load)
    prototype = np.zeros((ns, nr, 8), np.float32)
    prototype[:, :, 0] = travel[np.arange(nr), current, :].T
    prototype[:, :, 1] = available
    prototype[:, :, 2] = outage
    prototype[:, :, 4] = current == np.arange(ns)[:, None]
    prototype[:, :, 6] = load[:, None]
    prototype[:, :, 7] = affinity.T
    pair = prototype[site]
    pair[slots, members, 3] = 1
    pair[imminent, :, 5] = 1
    return pair


def public_start_bounds(p, snap, site, slots, members, speed, distances, pending):
    """Same relaxed releases as W1, vectorizing the old-team release reduction."""
    floor = p.alpha_min if p.tail == "bounded" else 0.
    free, pos, busy, ends = initial_calendars(p, snap, floor)
    earliest = np.asarray(busy)[site]
    arrivals = np.asarray(free)[members] + distances[np.asarray(pos)[members], site[slots]]/speed[members]
    np.maximum.at(earliest, slots, arrivals)
    # Only precedence arcs remain serial. W1 rows already have bounded team size.
    release = earliest.tolist()
    teams = [row.team for row in snap.plan]
    for i in np.flatnonzero(pending).tolist():
        task = p.tasks[i]
        tick = release[i]
        for parent in task.pred:
            start = ends[parent]
            tick = max(tick, start)
            for r in teams[i]:
                if r in teams[parent]:
                    tick = max(tick, start+p.travel(r,p.tasks[parent].station,task.station))
        release[i] = tick
        ends[i] = tick + floor*task.nominal
    return np.where(pending, np.asarray(release)-snap.now, 0.)


def build_repair_graph(public, snap, timing):
    p = public
    site, nom, home, role, speed, depth, desc, pred, slots, xy, distances, nearest, travel, req = topology(p)
    nt, nr, ns = len(site), len(home), len(xy)
    now, m = snap.now, p.median
    starts, ends = np.array(snap.starts, float), np.array(snap.finishes, float)
    pending = np.isnan(starts)
    active = ~pending & np.isnan(ends)
    weights = np.asarray(snap.weights)
    urgent = (weights >= 10) & pending
    n_pending = np.count_nonzero(pending)
    count = max(1, n_pending)
    pw = max(1., nom[pending].sum())
    elapsed = np.where(active, now - starts, 0.)
    remain = np.where(active, np.maximum(0., nom - elapsed), np.where(pending, nom, 0.))
    due, weight = map(np.asarray, urgency(p, snap))
    log_weight = np.log1p(weight)
    ancestors = (weight >= 10) & pending
    critical = np.zeros(nt, bool)
    # Tight effective-deadline arcs identify the urgent critical chains.
    if pred.size:
        a, b = pred
        tight = ancestors[a] & ancestors[b] & (due[a] >= due[b] - nom[b] - EPS)
        critical[a[tight]] = critical[b[tight]] = True
    critical |= urgent
    free, pos, busy, _ = initial_calendars(p, snap)
    pos = np.asarray(pos)
    available = (np.asarray(free) - now) / m
    outage = np.maximum(0., np.asarray(snap.unavailable_until) - now) / m
    transit = np.array([max(0., leg[1]-now) / m if leg else 0. for leg in snap.legs])
    members = np.fromiter((r for row in snap.plan for r in row.team), dtype=np.int64, count=len(slots))
    lower = public_start_bounds(p,snap,site,slots,members,speed,distances,pending)
    prep = timing.prep(p, now + timing.c * m, 1) - now
    imminent = pending & (lower <= prep + EPS)
    work = np.bincount(desc[0], weights=remain[desc[1]], minlength=nt)
    task = np.asarray((nom / m, elapsed / nom, remain / nom, lower / m, (lower - prep) / m,
                       (np.asarray(snap.deadlines)-now-nom)/m, (due-now-nom)/m,
                       np.log1p(weights), log_weight, work / m, depth, active, pending,
                       urgent, ancestors, imminent, critical, [row.priority / 15 for row in snap.plan]),
                      dtype=np.float32).T.copy()
    site_count = np.bincount(site, weights=pending, minlength=ns)
    load = np.bincount(site, weights=nom * pending / pw, minlength=ns)
    nonurgent = imminent & ~urgent
    longest = np.zeros(ns)
    np.maximum.at(longest, site, nom * nonurgent / m)
    station = np.column_stack((xy/100, (np.asarray(busy)-now)/m, site_count/count, load,
                               np.bincount(site, weights=nom*urgent/pw, minlength=ns),
                               np.bincount(site, weights=nonurgent, minlength=ns)/count, longest,
                               np.bincount(site, weights=log_weight*pending, minlength=ns)
                               / np.maximum(site_count, 1), np.bincount(home, minlength=ns)/nr))
    def old_count(values):
        return np.bincount(members, weights=values[slots], minlength=nr)
    counts = old_count(pending)
    affinity = np.bincount(members * ns + site[slots], weights=pending[slots],
                           minlength=nr*ns).reshape(nr, ns) / np.maximum(1, counts[:, None])
    location = xy[pos]/100
    robot = np.asarray((role==0, role==1, role==2, available, transit, outage, speed/30,
                        location[:,0], location[:,1], counts/count, old_count(nom*pending)/pw,
                        old_count(urgent)/count, old_count(imminent)/count, site_count[home]/count),
                       dtype=np.float32).T.copy()
    fraction = n_pending/nt
    context = (timing.c, timing.g, timing.w_wait, timing.delta_phase/m, fraction,
               np.count_nonzero(urgent)/count, np.count_nonzero(outage)/nr, max(load), nr/(3*ns), 1-fraction)
    rr = np.arange(nr)
    current = np.asarray(snap.positions)
    links = nearest[pos]
    links[rr, current] = links[rr, pos] = links[rr, home] = True
    rob, st = np.nonzero(links)
    forward = (pred, np.stack((slots, nt+members)), np.stack((np.arange(nt), nt+nr+site)),
               np.stack((nt+rob, nt+nr+st)))
    edges = [edge for e in forward for edge in (e, e[::-1])]
    sizes = [e.shape[1] for e in edges]
    edge = np.concatenate(edges, axis=1)
    distance = np.zeros(edge.shape[1], np.float32)
    leg_cost = travel[rob, pos[rob], st]
    distance[-2*len(rob):-len(rob)] = leg_cost
    distance[-len(rob):] = leg_cost
    pair = physical_features(site, travel, current, available, outage, slots, members, imminent, load, affinity)
    return RepairGraph(task, robot, station.astype("f"), np.array(context, "f"),
                       edge, np.repeat(np.arange(8), sizes), distance, site, pair, lower,
                       np.flatnonzero(pending), role, req,
                       snap.plan, travel, pos, nom/m, available)


class TypedAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.keydim = width // heads // 2
        half = self.heads * self.keydim
        self.qkv = nn.Linear(width, 3*half)
        self.relation = nn.Embedding(8, 2*half + heads)
        self.distance = nn.Parameter(torch.zeros(heads))
        self.project = nn.Linear(half, width)
        self.ff = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, h, source, dest, rel, travel):
        n = len(h)
        q, k, v = self.qkv(h).reshape(n, 3, self.heads, self.keydim).unbind(1)
        relation = self.relation(rel).reshape(-1, self.heads, 2*self.keydim+1)
        rk, rv, bias = relation.split((self.keydim, self.keydim, 1), -1)
        z = (q[dest] * (k[source] + rk)).sum(-1) / self.keydim**.5
        z = z + bias.squeeze(-1) + travel[:, None] * self.distance
        ids = dest[:, None].expand(-1, self.heads)
        peak = z.new_full((n, self.heads), -torch.inf).scatter_reduce_(0, ids, z.detach(), reduce="amax")
        exp = (z-peak[dest]).exp()
        norm = z.new_zeros((n, self.heads)).scatter_add_(0, ids, exp)
        val = (exp/norm[dest].clamp_min(1e-8))[:, :, None] * (v[source]+rv)
        pooled = h.new_zeros(n, self.heads*self.keydim).index_add_(0, dest, val.flatten(1))
        h = self.norm1(h + self.project(pooled))
        return self.norm2(h + self.ff(h))


class HGATRepairNet(nn.Module):
    def __init__(self, width=128, heads=4):
        super().__init__()
        self.inputs = nn.ModuleList(nn.Linear(n, width) for n in (18, 14, 10))
        self.layers = nn.ModuleList(TypedAttention(width, heads) for _ in range(2))
        self.glimpse = nn.Sequential(nn.Linear(3*width + 10, width), nn.GELU())
        self.prio = nn.Sequential(nn.Linear(3*width, 48), nn.GELU(), nn.Linear(48, 1))
        self.query = nn.Linear(2*width, 32)
        self.key = nn.Linear(width, 32)
        self.physical = nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 1))
        self.gate = nn.Linear(width, 3*5)
        self.guard = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
        self.pair_prior = nn.Parameter(torch.tensor([-1., -.4, -1., .35, 1.8, 0., 0., .2]))
        self.calendar = nn.Parameter(torch.tensor([.8, 1.6]))

    def forward(self, graphs):
        """Disjoint typed encoder with dense rectangular QK per graph."""
        dev = self.calendar.device
        def tensor(x):
            return torch.from_numpy(np.asarray(x)).to(dev,non_blocking=True)
        sizes = np.array([[len(g.task), len(g.robot), len(g.station)] for g in graphs])
        totals = sizes.sum(axis=0)
        solo = len(graphs)==1 and dev.type=="cuda" and not torch.is_grad_enabled()
        if solo:
            # One packed copy per dtype avoids blocking on a busy shared GPU
            # for each individual node column or edge-index vector.
            def transfer(arrays):
                packed = tensor(np.concatenate([a.ravel() for a in arrays]))
                return [v.reshape(a.shape) for v,a in zip(packed.split([a.size for a in arrays]),arrays)]
            g = graphs[0]
            task,robot,station,travel,context,pair = transfer(
                (g.task,g.robot,g.station,g.distance,g.context[None],g.pair.reshape(-1,8)))
            x = (task,robot,station)
            edges,rel,site = transfer((g.edge,g.relation,g.site))
            source,dest = edges.unbind(0)
        else:
            offsets = sizes.cumsum(axis=0)-sizes + np.array([0, totals[0], sum(totals[:2])])
            edge = []
            for g, size, off in zip(graphs, sizes, offsets):
                starts = np.array([0, size[0], size[0]+size[1]])
                edge.append(g.edge + np.repeat(off-starts, size)[g.edge])
            source, dest = tensor(np.concatenate(edge, axis=1)).unbind(0)
            rel = tensor(np.concatenate([g.relation for g in graphs]))
            travel = tensor(np.concatenate([g.distance for g in graphs]))
            x = [tensor(np.concatenate([getattr(g, field) for g in graphs]))
                 for field in ("task", "robot", "station")]
            context = tensor(np.stack([g.context for g in graphs]))
            site = tensor(np.concatenate([g.site+off[2]-sum(totals[:2]) for g,off in zip(graphs,offsets)]))
            pair = tensor(np.ascontiguousarray(np.concatenate([g.pair.reshape(-1,8) for g in graphs])))
        h = torch.cat([layer(a) for a, layer in zip(x, self.inputs)])
        for layer in self.layers:
            h = layer(h, source, dest, rel, travel)
        t, r, s = h.split(totals.tolist())
        if solo:
            means = [v.mean(0,keepdim=True) for v in (t,r,s)]
        else:
            ids = [tensor(np.repeat(np.arange(len(graphs)), size)) for size in sizes.T]
            def pool(nodes, ids, size):
                return nodes.new_zeros(len(graphs), nodes.shape[-1]).index_add_(0, ids, nodes) / tensor(size)[:, None]
            means = [pool(v, i, sz) for v, i, sz in zip((t, r, s), ids, sizes.T)]
        glimpse = self.glimpse(torch.cat([*means, context], -1))
        task_glimpse = glimpse.expand(len(t), -1) if solo else glimpse[ids[0]]
        ts = torch.cat([t, s[site]], -1)
        mu = self.prio(torch.cat([ts, task_glimpse], -1)).flatten()
        # Shared public urgency prior leaves a continuous learned within/between-station ordering.
        mu = mu + 1.3*x[0][:, 14] - .060*x[0][:, 6] - .16*x[0][:, 0]
        q, k = self.query(ts).split(sizes[:, 0].tolist()), self.key(r).split(sizes[:, 1].tolist())
        physical = (self.physical(pair).flatten() + pair @ self.pair_prior).split(
            (sizes[:, 0]*sizes[:, 1]).tolist())
        modes = self.gate(glimpse).reshape(-1, 3, 5)
        gr, gs = self.guard(r).flatten().split(sizes[:, 1].tolist()), self.guard(s).flatten().split(sizes[:, 2].tolist())
        return [(a, q[j] @ k[j].T / 32**.5 + physical[j].reshape(len(q[j]), len(k[j])),
                 modes[j], torch.cat((gr[j], gs[j])), self.calendar.clamp(.05, 8.))
                for j, a in enumerate(mu.split(sizes[:, 0].tolist()))]


@dataclass
class Decision:
    priority: np.ndarray
    slot_tasks: np.ndarray
    members: np.ndarray
    legal: np.ndarray
    calendar: np.ndarray
    gate_features: np.ndarray
    gates: np.ndarray
    gate: int
    resources: np.ndarray
    guard: int


def host_scores(output):
    """One synchronized transfer per decision, including the GPU path."""
    sizes = [a.numel() for a in output]
    data = torch.cat([a.detach().flatten() for a in output]).cpu().numpy()
    return [a.reshape(tuple(v.shape)) for a, v in zip(np.split(data, np.cumsum(sizes)[:-1]), output)]


def rank_priorities(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    levels = np.empty_like(order)
    np.put_along_axis(levels, order, (16*np.arange(scores.shape[1])//max(1, scores.shape[1]))[None, :], axis=1)
    return order, levels


def decode_teams(graph, output, rng, samples=1, record=False, teacher=None, ablation="full",
                 *, sigma=SIGMA, temperature=TEMPERATURE):
    """Batched sample dimension, serial task order, role-feasible masked categorical slots."""
    mu, logits, _, _, scale = output
    ids = graph.pending
    n, nr = len(ids), len(graph.role)
    priority = np.broadcast_to(mu[ids], (samples, n)).copy()
    if rng is not None:
        priority += rng.normal(0, sigma, (samples, n))
    if teacher is not None:
        # Teacher forcing uses executable dispatch ordering for the coalition calendar.
        priority[:] = [-teacher[i].priority for i in ids]
    if ablation == "no_learned_prio":
        priority[:] = [15. if graph.task[i, 13] else 14. if graph.task[i, 14]
                       else -graph.old[i].priority for i in ids]
    order, levels = rank_priorities(priority)
    if ablation == "no_learned_prio":
        levels[:] = [0 if graph.task[i, 13] else 1 if graph.task[i, 14]
                     else graph.old[i].priority for i in ids]
    order = ids[order]
    plans = [list(graph.old) for _ in range(samples)]
    batch = np.arange(samples)
    rob = np.arange(nr)
    free = np.broadcast_to(graph.available, (samples, nr)).copy()
    pos = np.broadcast_to(graph.pos, (samples, nr)).copy()
    station = np.broadcast_to(graph.station[:, 2], (samples, len(graph.station))).copy()
    maxslots = max(map(len, graph.req))
    priorities = np.empty((samples,len(graph.req)), dtype=levels.dtype)
    priorities[:,ids] = levels
    noise = rng.gumbel(size=(samples, n, maxslots, nr)) if rng is not None else None
    path = ([], [], [], [])
    if samples == 1:
        # One-row path avoids allocating batched scatter indices for each slot.
        pools = [np.flatnonzero(graph.role == k) for k in range(3)]
        ready, location, busy = free[0], pos[0], station[0]
        # Most tasks reuse resident robots. Update only the travel columns
        # whose origin changes, sharing every station's row across decisions.
        travel_by_site = np.ascontiguousarray(graph.travel[rob, location].T)
        weighted_travel = scale[1] * travel_by_site
        for j, i in enumerate(order[0]):
            s = graph.site[i]
            transit = travel_by_site[s]
            arrival = ready + transit
            excess = np.maximum(0., arrival-busy[s])
            score = logits[i] - scale[0]*excess - weighted_travel[s]
            team = []
            for slot, role in enumerate(graph.req[i]):
                pool = pools[role]
                if role in graph.req[i][:slot]:
                    pool = pool[~np.isin(pool, team)]
                if teacher is not None or ablation == "no_learned_team":
                    wanted = teacher[i] if teacher is not None else graph.old[i]
                    r = next(r for r in wanted.team if graph.role[r] == role and r not in team)
                else:
                    values = score[pool] if noise is None else score[pool]+temperature*noise[0, j, slot, pool]
                    r = int(pool[values.argmax()])
                if record:
                    legal = np.zeros(nr, dtype=bool)
                    legal[pool] = True
                    for store, value in zip(path, (i, r, legal, np.stack([excess, transit], axis=1))):
                        store.append(value)
                team.append(r)
            end = max(busy[s], max(arrival[r] for r in team)) + graph.nominal[i]
            busy[s] = end
            for r in team:
                ready[r] = end
                if location[r] != s:
                    location[r] = s
                    travel_by_site[:,r] = graph.travel[r,s]
                    weighted_travel[:,r] = scale[1] * graph.travel[r,s]
            row_team = graph.old[i].team if ablation == "no_learned_team" else tuple(team)
            plans[0][i] = Row(int(priorities[0, i]), row_team)
    else:
        req = np.full((len(graph.req), maxslots), -1, int)
        for i in ids:
            req[i, :len(graph.req[i])] = graph.req[i]
        for j, tasks in enumerate(order.T):
            sites = graph.site[tasks]
            transit = graph.travel[rob, pos, sites[:, None]]
            arrival = free+transit
            excess = np.maximum(0., arrival-station[batch, sites, None])
            scores = logits[tasks] - scale[0]*excess - scale[1]*transit
            teams = [[] for _ in batch]
            used = np.zeros_like(scores, bool)
            for slot, roles in enumerate(req[tasks].T):
                active = roles >= 0
                if not active.any():
                    continue
                legal = (graph.role == roles[:, None]) & ~used
                values = scores if noise is None else scores + temperature*noise[:, j, slot]
                chosen = np.where(legal, values, -np.inf).argmax(1)
                for b in batch[active]:
                    if ablation == "no_learned_team":
                        chosen[b] = next(r for r in graph.old[tasks[b]].team
                                         if legal[b, r])
                    teams[b].append(int(chosen[b]))
                    used[b, chosen[b]] = True
            end = np.maximum(station[batch, sites], np.where(used, arrival, -np.inf).max(1)) + graph.nominal[tasks]
            free = np.where(used, end[:, None], free)
            pos = np.where(used, sites[:, None], pos)
            station[batch, sites] = end
            pri = priorities[batch,tasks]
            for b in batch:
                row_team = graph.old[tasks[b]].team if ablation == "no_learned_team" else tuple(teams[b])
                plans[b][tasks[b]] = Row(int(pri[b]), row_team)
    return [tuple(x) for x in plans], priority, path


def candidate_masks(p, snap, tm, g, plan):
    changed = np.fromiter((a != b for a, b in zip(snap.plan, plan)), bool, len(plan))
    horizon = tm.prep(p, snap.now + tm.c*p.median, 1) - snap.now
    race = changed & (g.lower <= horizon + EPS)
    mask = np.zeros(len(p.robots)+len(p.stations), bool)
    for i in np.flatnonzero(race & ~g.task[:, 13].astype(bool)):
        mask[list(p.resources(i, snap.plan[i]))] = True
    denom = max(1, len(g.pending))
    features = np.array([1., changed.sum()/denom, race.sum()/denom,
                         (race & (g.task[:, 14]>0)).sum()/denom, mask.mean()], "f")
    return features, np.array([True, mask.any(), race.any()]), mask, changed


def fixed_cover(p, snap, tm, graph, changed, scores, all_changes=False):
    # At a measured clock the return-time overhead is unknowable at hook entry.
    # Cover all changed rows then. A logical clock permits exact cardinality/horizon verification.
    universal = all_changes or tm.ms_per_unit is not None
    weights = dict(enumerate(np.exp(-np.clip(scores, -3, 3))))
    def edges(k):
        horizon = tm.prep(p, snap.now+tm.c*p.median, k) - snap.now
        mask = changed if universal else changed & (graph.lower <= horizon + EPS)
        return [p.resources(i, snap.plan[i]) for i in np.flatnonzero(mask)]
    k = 0
    while True:
        guards = solve_direct_cover(edges(k), "weighted_greedy", weights)
        if len(guards) <= k:
            break
        k = len(guards)
    while True:
        subset = minimal_cover(guards, edges(len(guards)))
        if subset != guards:
            guards = subset
            continue
        # A deletion can shorten PREPARE and remove its own last witness.
        shorter = edges(max(0, len(guards)-1))
        removable = next((r for r in guards if all(set(guards).difference((r,)).intersection(e)
                                                    for e in shorter)), None)
        if removable is None:
            return guards
        guards = tuple(r for r in guards if r != removable)


def draw(logits, legal, rng):
    values = logits if rng is None else logits + rng.gumbel(size=logits.shape)
    return int(np.where(legal, values, -np.inf).argmax())


def admit(p, snap, tm, g, plan, out, rng, ablation, teacher=None):
    features, legal, resources, changed = candidate_masks(p, snap, tm, g, plan)
    modes, guard = out[2:4]
    chosen = -1
    if teacher is not None:
        # The portfolio may select a surgical resource on a nominally unchanged teacher row.
        # Supervise only a guard actually legal under the sampled action space.
        chosen = next((r for r in teacher[2] if resources[r]), -1)
        mode = int(chosen >= 0)
    elif ablation in ("no_reconcile", "no_imminence", "always_guard"):
        mode = 2
    else:
        mode = draw(modes @ features, legal, rng)
    if mode == 1 and chosen < 0:
        chosen = draw(guard, resources, rng)
    guards = (chosen,) if mode == 1 else ()
    if mode == 2:
        guards = fixed_cover(p, snap, tm, g, changed, guard, ablation == "no_imminence")
    wire = "strict" if ablation in ("no_reconcile", "no_imminence") else ("optimistic" if mode == 0 else "selective")
    if not changed.any():
        wire = "none"
    return (plan, wire, guards, tm), (features, legal, mode, resources, chosen)


def make_trace(priority, path, gate):
    i, r, masks, physical = path
    return Decision(priority.astype("f"), np.asarray(i, dtype=np.int64), np.asarray(r, dtype=np.int64),
                    np.asarray(masks, bool), np.asarray(physical, "f"), *gate)


def likelihood(g, out, d):
    """Exact log density of sampled raw scores, masked slots and gate, plus conditional entropies."""
    mu, logits, gate, guards, scale = out
    def tensor(x):
        return torch.as_tensor(x, device=mu.device)
    dev = mu.device
    obs = tensor(d.priority)
    lp = (-.5*((obs-mu[tensor(g.pending)])/SIGMA)**2 - log(SIGMA)-.5*log(2*pi)).sum()
    ent = mu.new_tensor(len(obs) * (.5*(1+log(2*pi)) + log(SIGMA)))
    if len(d.members):
        conditional = (logits[tensor(d.slot_tasks)] - tensor(d.calendar) @ scale) / TEMPERATURE
        legal = tensor(d.legal)
        logs = conditional.masked_fill(~legal, -1e9).log_softmax(-1)
        lp = lp + logs[torch.arange(len(logs), device=dev), tensor(d.members)].sum()
        ent = ent - (logs.exp()*logs).sum()
    logs = (gate @ tensor(d.gate_features)).masked_fill(~tensor(d.gates), -1e9).log_softmax(0)
    lp, ent = lp+logs[d.gate], ent-(logs.exp()*logs).sum()
    if d.guard >= 0:
        logs = guards.masked_fill(~tensor(d.resources), -1e9).log_softmax(0)
        lp, ent = lp+logs[d.guard], ent-(logs.exp()*logs).sum()
    return lp, ent


class CoGuardRepairPolicy:
    def __init__(self, checkpoint=None, variant="coguard_g", device="cpu", ablation="full",
                 *, seed=0, stochastic=False, record=False, model=None):
        if variant not in ("coguard_g", "coguard_s") or ablation not in ABLATIONS:
            raise ValueError((variant, ablation))
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if self.device.index not in (None, 0):
                raise ValueError("GPU 0 only")
            torch.cuda.set_per_process_memory_fraction(.20, 0)
        self.model = (HGATRepairNet() if model is None else model).to(self.device).eval()
        if checkpoint:
            self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        self.ablation, self.variant, self.record = ablation, variant, record
        self.focused_inference = variant == "coguard_s" and not stochastic and not record
        self.rng = np.random.default_rng(seed) if stochastic or variant == "coguard_s" else None
        self.trajectory = []

    @torch.inference_mode()
    def __call__(self, public, snap, timing):
        g = build_repair_graph(public, snap, timing)
        if not len(g.pending):
            return snap.plan, "none", (), timing
        device_out = self.model([g])[0]
        out = host_scores(device_out)
        if self.focused_inference:
            greedy, _, _ = decode_teams(g, out, None, ablation=self.ablation)
            neighbors, _, _ = decode_teams(g, out, self.rng, samples=5, ablation=self.ablation,
                                           sigma=.30*SIGMA, temperature=.30*TEMPERATURE)
            # min keeps the first candidate when public forecast costs tie.
            plan = min(greedy + neighbors, key=lambda candidate: forecast(public, snap, candidate).wt)
            return admit(public, snap, timing, g, plan, out, None, self.ablation)[0]
        count = 6 if self.variant == "coguard_s" else 1
        plans, scores, path = decode_teams(g, out, self.rng, count, self.record, ablation=self.ablation)
        selected = (min(range(count), key=lambda b: forecast(public, snap, plans[b]).wt) if count > 1 else 0)
        action, gate = admit(public, snap, timing, g, plans[selected], out, self.rng, self.ablation)
        if self.record:
            if count != 1:
                raise ValueError("trajectory records require one on-policy sample")
            trace = make_trace(scores[0], path, gate)
            self.trajectory.append((g, trace, float(likelihood(g, device_out, trace)[0])))
        return action

