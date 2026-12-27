"""Public graph for the shared spatial planner and admission controller."""
from dataclasses import dataclass

import numpy as np

from .formal import compute_active_race_set
from .instances import EPS
from .planner import prepare

TASK_DIM, ROBOT_DIM, STATION_DIM, CONTEXT_DIM = 16, 18, 13, 10


@dataclass
class Graph:
    task: np.ndarray
    robot: np.ndarray
    station: np.ndarray
    context: np.ndarray
    pred: np.ndarray
    old: np.ndarray
    new: np.ndarray
    site: np.ndarray
    # Eligibility uses old-plan lower bounds relative to observation, in time units.
    earliest: np.ndarray
    changed: np.ndarray
    trimmable: np.ndarray
    race: np.ndarray
    resources: tuple
    surgical_pools: tuple
    ancestors: np.ndarray


def edge_array(pairs):
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T.copy()


_STATIC_PUBLIC = None
_STATIC_FEATURES = None


def topology_features(public):
    global _STATIC_PUBLIC, _STATIC_FEATURES
    if _STATIC_PUBLIC is public:
        return _STATIC_FEATURES
    topics = public.tasks
    n = len(topics)
    ids = np.arange(n)
    counts = [len(t.roles) for t in topics]
    stations = np.fromiter((t.station for t in topics),int,n)
    pred = edge_array([(p,i) for i,t in enumerate(topics) for p in t.pred])
    site = np.stack((ids,stations))
    site_pos = np.asarray(public.stations,dtype=np.float32)/100
    role = np.fromiter((r.role for r in public.robots),int)
    speed = np.fromiter((r.speed/30 for r in public.robots),np.float32)
    no_successors = [i for i in reversed(range(n)) if public.successors[i]]
    _STATIC_PUBLIC = public
    _STATIC_FEATURES = (stations,pred,site,np.repeat(ids,counts),
                        np.fromiter((t.nominal for t in topics),np.float64,n),
                        site_pos,role,speed,no_successors)
    return _STATIC_FEATURES


def build_graph(public, snap, candidate, tm, frame, retry=0, *, prune=True):
    from itertools import chain
    stations,pred,site,task_index,nominal,xy,roles,speeds,parents = topology_features(public)
    t,n,m = len(candidate),len(public.robots),len(public.stations)
    unit,now = public.median,snap.now
    prep = tm.prep(public,now+tm.c*unit,0)-now
    starts = np.asarray(snap.starts,dtype=np.float64)
    pending = np.isnan(starts)
    active = ~pending & np.isnan(np.asarray(snap.finishes,dtype=np.float64))
    count = max(1,int(pending.sum()))
    weights = np.asarray(snap.weights)
    urgent = weights >= 10
    rows = snap.plan
    old_teams = [row.team for row in rows]
    new_teams = [row.team for row in candidate]
    old_r = np.fromiter(chain.from_iterable(old_teams),np.int64,len(task_index))
    new_r = np.fromiter(chain.from_iterable(new_teams),np.int64,len(task_index))
    old = np.stack((task_index,old_r))
    new = np.stack((task_index,new_r))
    team_change = np.fromiter((a!=b for a,b in zip(old_teams,new_teams)),bool,t)
    priority = np.fromiter((r.priority for r in rows),int,t)
    priority_change = priority != np.fromiter((r.priority for r in candidate),int,t)
    changed = team_change | priority_change
    earliest = np.full(t,np.inf)
    earliest[pending] = np.fromiter(frame.earliest.values(),np.float64,int(pending.sum()))
    lb = np.where(pending,earliest,starts-now)
    race = changed & (earliest <= prep+EPS) if prune else changed & pending
    unch = pending & ~changed & (lb <= prep+EPS)
    elapsed = np.where(active,now-starts,0.)
    remaining = np.where(active,np.maximum(0.,nominal-elapsed),0.)
    old_end = np.asarray(frame.old.ends)
    due_slack = np.asarray(snap.deadlines)-old_end
    anc = np.zeros(t,dtype=bool)
    anc[list(frame.ancestors)] = True
    task = np.column_stack((nominal/unit,elapsed/nominal,remaining/nominal,lb/unit,(lb-prep)/unit,
                            due_slack/unit,(old_end-np.asarray(frame.new.ends))/unit,np.log1p(weights),
                            active,pending,urgent,priority_change,team_change,race,anc & ~urgent,
                            priority/15.)).astype(np.float32)
    robot = np.zeros((n,ROBOT_DIM),np.float32)
    robot[np.arange(n),roles] = 1
    live_edges = active[task_index]
    robot[old_r[live_edges],3] = remaining[task_index[live_edges]]/unit
    robot[:,4] = [max(0.,leg[1]-now)/unit if leg else 0. for leg in snap.legs]
    robot[:,5] = np.maximum(0.,np.asarray(snap.unavailable_until)-now)/unit
    robot[:,6] = speeds
    for col,ids,mask in ((7,old_r,pending),(8,old_r,changed),(9,new_r,changed),(10,old_r,race),
                         (11,old_r,unch),(12,old_r,urgent & pending)):
        robot[:,col] = np.bincount(ids,weights=mask[task_index],minlength=n)/count
    station = np.zeros((m,STATION_DIM),np.float32)
    station[:,:2] = xy
    station[stations[active],2] = remaining[active]/unit
    downstream = np.where(pending & (due_slack<0),weights,0.).tolist()
    for i in parents:
        if pending[i]:
            downstream[i] = max(downstream[i],*(downstream[j] for j in public.successors[i]))
    for col,values in enumerate((pending,unch,race,pending & urgent,downstream),3):
        station[:,col] = np.bincount(stations,weights=values,minlength=m)/count
    context = np.array((tm.c,tm.g,tm.w_wait,tm.delta_phase/unit,changed.sum()/count,race.sum()/count,
                        station[:,3].max(),(urgent & pending).sum()/count,retry/max(1,tm.max_retries),
                        (frame.old.wt-frame.new.wt)/max(1.,frame.old.wt)),np.float32)
    resources = tuple((*team,s+n) for team,s in zip(old_teams,stations.tolist()))
    # Lower bounds for candidate teams retain the immutable physical prefix.
    _, new_lb = compute_active_race_set(public, snap, None, now, resource_plan=candidate)
    new_resources = [(*row.team, n + stations[i]) for i, row in enumerate(candidate)]
    resource_count = n + m
    features = np.zeros((resource_count, 5), dtype=np.float32)
    pools = []
    inherited = weights.copy()
    for i in reversed(range(t)):
        if anc[i]:
            for parent in public.tasks[i].pred:
                if pending[parent]:
                    inherited[parent] = max(inherited[parent], inherited[i])
    for budget in (1, 2):
        horizon = tm.prep(public, now + tm.c*unit, budget) - now
        support, contenders = [set() for _ in range(resource_count)], [set() for _ in range(resource_count)]
        for i in np.flatnonzero(pending):
            if anc[i]:
                for r in new_resources[i]:
                    support[r].add(i)
                    if budget == 1 and new_lb[i] <= horizon + 2*unit + EPS:
                        features[r, 0] += inherited[i]
            for r in resources[i]:
                if changed[i] and (not prune or earliest[i] <= horizon + EPS):
                    support[r].add(i)
                if earliest[i] <= horizon + EPS:
                    if not urgent[i]:
                        contenders[r].add(i)
                        if budget == 1:
                            features[r, 1] += 1
                            features[r, 2] = max(features[r, 2], nominal[i]/unit)
                if budget == 1 and not changed[i]:
                    features[r, 3] += 1
                    features[r, 4] += downstream[i]
        # A contender cannot hijack a resource from itself.
        pools.append(np.array([bool(ss and cs and len(ss | cs) > 1)
                               for ss, cs in zip(support, contenders)]))
    features[:, [0, 1, 3, 4]] /= count
    robot[:, -5:], station[:, -5:] = features[:n], features[n:]
    return Graph(task,robot,station,context,pred,old,new,site,earliest,changed,pending & ~urgent & race,
                 race,resources,tuple(pools),anc)
