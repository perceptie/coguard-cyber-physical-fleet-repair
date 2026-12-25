"""Heterogeneous repair graph, calibrated physical channels and bounded admission."""
from dataclasses import dataclass, replace
from math import log, pi
import numpy as np
import torch
from torch import nn
from coguard.hgat_repair import (TypedAttention, RepairGraph, topology, physical_features,
    public_start_bounds, host_scores, decode_teams, candidate_masks, draw, SIGMA, TEMPERATURE)
from coguard.lns_baseline import urgency
from coguard.forecast import initial_calendars
from coguard.formal import minimal_cover, solve_direct_cover
from coguard.instances import EPS
from .lease_channel import risk_lease, lease_horizon

def relative_travel(raw, median):
    return (raw / max(median, float(np.median(raw)))).astype(np.float32)

def local_scales(site, nom, pending, due, median, ns):
    work = np.bincount(site, weights=nom*pending, minlength=ns)
    horizon = max(median, work.max(initial=0.))
    rank = np.zeros(len(site))
    for s in range(ns):
        ids = np.flatnonzero((site==s)&pending)
        if len(ids)>1:
            order = ids[np.argsort(due[ids],kind="stable")]
            # Equal deadlines get the same lower quantile.
            rank[order] = np.searchsorted(due[order], due[order])/(len(order)-1)
    return horizon, rank

def build_repair_graph(public, snap, timing, pd=0., kappa=1., bounds=None):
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
    if bounds is not None:
        for i, at in bounds.items():
            lower[i] = at - now
    prep = timing.prep(p, now + timing.c * m, 1) - now
    imminent = pending & (lower <= prep + EPS)
    work = np.bincount(desc[0], weights=remain[desc[1]], minlength=nt)
    horizon, rank = local_scales(site, nom, pending, due, m, ns)
    task = np.asarray((nom / m, elapsed / nom, remain / nom, lower / m, (lower - prep) / m,
                       np.clip((np.asarray(snap.deadlines)-now-nom)/horizon,-2.,4.), np.clip((due-now-nom)/horizon,-2.,4.),
                       np.log1p(weights), log_weight, work / m, depth, active, pending,
                       urgent, ancestors, imminent, critical, [row.priority / 15 for row in snap.plan], rank),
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
               np.count_nonzero(urgent)/count, np.count_nonzero(outage)/nr, max(load), nr/(3*ns), 1-fraction, pd, np.log(kappa),
               np.clip(float(np.min(lower[pending],initial=np.inf))/m-timing.c,-1,4))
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
    travel = travel * kappa
    pair = physical_features(site, travel, current, available, outage, slots, members, imminent, load, affinity)
    pair[:, :, 4] = (home[None, :] == site[:, None])
    raw = travel[np.arange(nr),current,:].T * m
    rel = relative_travel(raw, m)[site]
    pair = np.concatenate((pair, rel[:, :, None]),axis=2).astype(np.float32)
    return RepairGraph(task, robot, station.astype("f"), np.array(context, "f"),
                       edge, np.repeat(np.arange(8), sizes), distance, site, pair, lower,
                       np.flatnonzero(pending), role, req,
                       snap.plan, travel, pos, nom/m, available)


class HGATRepairNetV2(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        self.inputs = nn.ModuleList(nn.Linear(n, width) for n in (19, 14, 10))
        self.layers = nn.ModuleList(TypedAttention(width, heads) for _ in range(2))
        self.glimpse = nn.Sequential(nn.Linear(3*width + 13, width), nn.GELU())
        self.prio = nn.Sequential(nn.Linear(3*width, 48), nn.GELU(), nn.Linear(48, 1))
        self.query = nn.Linear(2*width, 32)
        self.key = nn.Linear(width, 32)
        self.physical = nn.Sequential(nn.Linear(9, 12), nn.GELU(), nn.Linear(12, 1))
        self.gate = nn.Linear(width, 3*5)
        self.guard = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
        self.pair_prior = nn.Parameter(torch.tensor([-1., -.4, -1., .35, 1.8, 0., 0., .2, -.5]))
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
                (g.task,g.robot,g.station,g.distance,g.context[None],g.pair.reshape(-1,9)))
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
            pair = tensor(np.ascontiguousarray(np.concatenate([g.pair.reshape(-1,9) for g in graphs])))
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
        mu = mu + 1.5*x[0][:, 14] - .8*x[0][:, 6].clamp(-1.,2.) - .35*x[0][:,18] - .12*x[0][:, 0]
        q, k = self.query(ts).split(sizes[:, 0].tolist()), self.key(r).split(sizes[:, 1].tolist())
        physical = self.physical(pair).flatten() + pair @ self.pair_prior
        if getattr(graphs[0],"pair_codes",None) is not None:
            offsets=np.cumsum([0]+[len(g.pair) for g in graphs[:-1]])
            codes=np.concatenate([g.pair_codes.ravel()+np.int32(off) for g,off in zip(graphs,offsets)])
            physical=physical[tensor(codes)]
        physical=physical.split((sizes[:,0]*sizes[:,1]).tolist())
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
    log_survival: np.ndarray

def fixed_cover(p, snap, tm, graph, changed, scores, all_changes=False, lease=None, pd=0.):
    # At a measured clock the return-time overhead is unknowable at hook entry.
    # Cover all changed rows then. A logical clock permits exact cardinality/horizon verification.
    universal = all_changes or tm.ms_per_unit is not None
    weights = dict(enumerate(np.exp(-np.clip(scores, -3, 3))))
    def edges(k):
        horizon = tm.prep(p, snap.now+tm.c*p.median, k) - snap.now
        if lease is not None:
            duration = risk_lease(pd,k,tm,p.median)[1] if lease == "adaptive" else lease
            horizon = max(horizon, lease_horizon(tm,p.median,k,duration))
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


def admit(p, snap, tm, g, plan, out, rng, ablation, teacher=None, lease=None):
    features, legal, resources, changed = candidate_masks(p, snap, tm, g, plan)
    modes, guard = out[2:4]
    pd = float(g.context[10])
    cover = fixed_cover(p,snap,tm,g,changed,guard,lease=lease,pd=pd) if pd and legal[2] else ()
    log_survival = np.array([0.,1.,len(cover)],dtype=np.float32) * np.log1p(-min(pd,1.-1e-7))
    chosen = -1
    if teacher is not None:
        # The portfolio may select a surgical resource on a nominally unchanged teacher row.
        # Supervise only a guard actually legal under the sampled action space.
        chosen = next((r for r in teacher[2] if resources[r]), -1)
        mode = int(chosen >= 0)
    elif ablation in ("no_reconcile", "no_imminence", "always_guard"):
        mode = 2
    else:
        mode = draw(modes @ features + log_survival, legal, rng)
    if mode == 1 and chosen < 0:
        chosen = draw(guard, resources, rng)
    guards = (chosen,) if mode == 1 else ()
    if mode == 2:
        guards = cover if pd else fixed_cover(p,snap,tm,g,changed,guard,lease=lease,pd=pd)
    wire = "strict" if ablation in ("no_reconcile", "no_imminence") else ("optimistic" if mode == 0 else "selective")
    if not changed.any():
        wire = "none"
    return (plan, wire, guards, tm), (features, legal, mode, resources, chosen, log_survival)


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
    logs = (gate @ tensor(d.gate_features) + tensor(d.log_survival)).masked_fill(~tensor(d.gates), -1e9).log_softmax(0)
    lp, ent = lp+logs[d.gate], ent-(logs.exp()*logs).sum()
    if d.guard >= 0:
        logs = guards.masked_fill(~tensor(d.resources), -1e9).log_softmax(0)
        lp, ent = lp+logs[d.guard], ent-(logs.exp()*logs).sum()
    return lp, ent


def safe_window(g, plan, timing, median):
    changed = [i for i in g.pending if g.old[i] != plan[i]]
    return min((g.lower[i] for i in changed), default=0.) - timing.c * median

class CoGuard2Policy:
    def __init__(self, checkpoint=None, variant="coguard2_g", device="cpu", *, seed=0,
                 stochastic=False, record=False, model=None, layout="balanced", ms_per_unit=4.):
        if variant not in ("coguard2_g","coguard2_s","coguard2_anytime","coguard2_zone_g",
                           "coguard2_zone_s","coguard2_lease","coguard2_full","adaptive_lease_opt"):
            raise ValueError(variant)
        if record and (not stochastic or variant!="coguard2_g"):
            raise ValueError("PPO requires single sampled decisions")
        if torch.device(device).type=="cuda":
            import os
            if (torch.device(device).index not in (None,0) or os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or os.environ.get("CUDA_DEVICE_ORDER")!="PCI_BUS_ID" or "2080 Ti" not in torch.cuda.get_device_name(0)):
                raise ValueError("GPU deployment requires the designated PCI-ordered RTX 2080 Ti")
            torch.cuda.set_per_process_memory_fraction(.30,0)
        self.model = (HGATRepairNetV2() if model is None else model).to(device).eval()
        if checkpoint:
            self.model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
        self.device, self.variant, self.layout = device, variant, layout
        self.record, self.stochastic = record, stochastic
        self.rng = np.random.default_rng(seed)
        self.trajectory, self.bursts, self.search_log = [], [], []
        self.channel = self.lease = self.physical = self.zone = None
        self.ms_per_unit = ms_per_unit
        self.seed = seed

    def set_channel(self, channel, lease):
        self.channel, self.lease = channel, lease

    @torch.inference_mode()
    def __call__(self,p,snap,tm):
        pd = self.channel.observe(snap.now) if self.channel else 0.
        kappa, bounds = self.physical() if self.physical else (1., None)
        if self.variant.startswith("coguard2_zone"):
            from .zone_policy import ZonePolicy
            if self.zone is None or self.zone.a.p is not p:
                self.zone = ZonePolicy(p,self.layout,self.model,self.variant,self.device,self.seed)
            return self.zone(p,snap,tm,pd,kappa,self.lease)
        g = build_repair_graph(p,snap,tm,pd,kappa,bounds)
        if not len(g.pending):
            return snap.plan,"none",(),tm
        device_out = self.model([g])[0]
        out = host_scores(device_out)
        rng = self.rng if self.stochastic else None
        if rng is None:
            from .batch_decoder import greedy_plan
            plan=greedy_plan(g,out)
        else:
            sampled,scores,path=decode_teams(g,out,rng,record=self.record)
            plan=sampled[0]
        greedy=plan
        window = safe_window(g,plan,tm,p.median)
        clock = tm.ms_per_unit or self.ms_per_unit
        certified = tm.ms_per_unit is None and window*clock > 5.5
        if self.variant=="coguard2_s" or (self.variant=="coguard2_anytime" and certified):
            from .batch_decoder import focused_burst
            burst=focused_burst(p,snap,g,out,plan,self.rng)
            if self.variant=="coguard2_s":
                plan=burst.plan(int(np.argmin(burst.costs)))
            else:
                for candidate in np.argsort(burst.costs,kind="stable"):
                    proposed=burst.plan(candidate)
                    if safe_window(g,proposed,tm,p.median)*clock>5.5:
                        plan=proposed
                        break
            self.bursts.append((snap.epoch,window))
            if self.variant=="coguard2_anytime":
                start=snap.now+tm.c*p.median
                scope=[i for i in g.pending.tolist() if snap.plan[i]!=greedy[i] or snap.plan[i]!=plan[i]]
                self.search_log.append(dict(epoch=snap.epoch,start=start,end=start+3.5/clock,
                                            scope=scope,certified_window=window,margin=2./clock))
            if self.variant=="coguard2_anytime" and tm.ms_per_unit is None:
                tm = replace(tm,c=tm.c+3.5/(clock*p.median))
        action, gate = admit(p,snap,tm,g,plan,out,rng,"full",lease=self.lease)
        if self.variant=="adaptive_lease_opt":
            action = plan,("optimistic" if plan!=snap.plan else "none"),(),tm
        if self.record:
            trace = make_trace(scores[0],path,gate)
            self.trajectory.append((g,trace,float(likelihood(g,device_out,trace)[0])))
        return action
