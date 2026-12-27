"""Packed public rows, prefix calendars and exact global suffix reconciliation."""
import ctypes
from itertools import chain
from pathlib import Path

import numpy as np
from coguard.formal import reconcile_suffix
from coguard.instances import EPS

I = lambda x: np.ascontiguousarray(x, dtype=np.int32)
D = lambda x: np.ascontiguousarray(x, dtype=np.float64)
F = lambda x: np.ascontiguousarray(x, dtype=np.float32)
B = lambda x: np.ascontiguousarray(x, dtype=np.uint8)
LIB = ctypes.CDLL(str(Path(__file__).with_name("lib_coguard_v2.so")))
ptr = ctypes.c_void_p
LIB.forecast_kernel.argtypes = [ctypes.c_int]*4 + [ptr]*15
LIB.decode_kernel.argtypes = [ctypes.c_int]*4 + [ptr]*13 + [ctypes.c_double, ptr]
LIB.decode_kernel.restype = None


def kernel(fn, sizes, arrays, *suffix):
    # The tuple owns all NumPy buffers until the native call returns.
    return fn(*sizes, *[a.ctypes.data if a is not None else None for a in arrays], *suffix)


def csr(rows):
    lengths = I([len(row) for row in rows])
    return I(np.r_[0, np.cumsum(lengths)]), I(list(chain.from_iterable(rows)))


class Static:
    def __init__(self, p):
        self.p = p
        self.n, self.nr, self.ns = len(p.tasks), len(p.robots), len(p.stations)
        self.site = I([t.station for t in p.tasks])
        self.nom = D([t.nominal for t in p.tasks])
        self.role = I([r.role for r in p.robots])
        self.speed = D([r.speed for r in p.robots])
        self.home = I([r.home for r in p.robots])
        self.distance = D(p.distances)
        self.xy = D(p.stations)
        req = [t.roles for t in p.tasks]
        self.width = max(map(len,req))
        self.req = I([list(t)+[-1]*(self.width-len(t)) for t in req])
        self.slots, self.columns = np.nonzero(self.req>=0)
        self.unique_roles = all(len(set(t))==len(t) for t in req)
        self.pre, self.parents = csr([t.pred for t in p.tasks])
        self.succ, self.children = csr(p.successors)
        self.cache = []

    def remember(self, plan, packed):
        self.cache = [(plan, packed)] + [(k,v) for k,v in self.cache if k is not plan][:3]
        return packed

    def pack(self, plan):
        for key, value in self.cache:
            if key is plan:
                return value
        if len(plan) != self.n or any(type(row.priority) is not int or not 0<=row.priority<16
                or len(row.team)!=len(t.roles) or any(type(r) is not int or not 0<=r<self.nr for r in row.team)
                for row,t in zip(plan,self.p.tasks)):
            raise ValueError("noncanonical rows")
        team = np.full(self.req.shape,-1,np.int32)
        team[self.slots,self.columns] = np.fromiter(chain.from_iterable(row.team for row in plan),np.int32,len(self.slots))
        return self.remember(plan,(I([row.priority for row in plan]),team))

    def legal(self, priority, team):
        mask = self.req>=0
        if np.any((priority<0)|(priority>=16)) or np.any((team[mask]<0)|(team[mask]>=self.nr)):
            return False
        actual = np.where(mask,self.role[team],-1)
        if self.unique_roles and np.array_equal(actual,self.req):
            return True
        sort_team = np.sort(team,axis=1)
        return (not np.any((sort_team[:,1:]==sort_team[:,:-1])&(sort_team[:,1:]>=0))
                and np.array_equal(np.sort(actual,axis=1),np.sort(self.req,axis=1)))


class View:
    def __init__(self, a, snap):
        self.now = now = snap.now
        self.starts, self.ends = D(snap.starts), D(snap.finishes)
        self.pending = np.isnan(self.starts)
        self.active = ~self.pending & np.isnan(self.ends)
        self.current = I(snap.positions)
        self.pos = self.current.copy()
        self.outage = np.maximum(0.,D(snap.unavailable_until)-now)
        self.transit = np.zeros(a.nr)
        self.free = np.maximum(D(snap.unavailable_until),now)
        self.leg = np.zeros(a.nr, bool)
        for r,leg in enumerate(snap.legs):
            if leg is not None:
                dest, at = leg
                self.leg[r] = True
                self.pos[r] = dest
                self.free[r] = max(self.free[r], at)
                self.transit[r] = max(0., at-now)
        self.priority, self.team = a.pack(snap.plan)
        self.weights, self.deadlines = D(snap.weights), D(snap.deadlines)
        self.blocked = self.leg | (self.outage>0.)
        held = list(snap.reservations) + np.flatnonzero(self.active).tolist()
        if held:
            members = self.team[held]
            self.blocked[members[members>=0]] = True
        self.available, self.busy, self.nom_ends = self.calendars(a,1.)

    def calendars(self,a,factor):
        free = self.free.copy()
        busy = np.full(a.ns,self.now,dtype=np.float64)
        ends = self.ends.copy()
        active = np.flatnonzero(self.active)
        ends[active] = np.maximum(self.now,self.starts[active]+factor*a.nom[active])
        busy[a.site[active]] = ends[active]
        owners = self.team[active]
        rows, cols = np.nonzero(owners>=0)
        members = owners[rows,cols]
        np.maximum.at(free,members,ends[active[rows]])
        self.pos[members] = a.site[active[rows]]
        return free, busy, ends


def forecast_wt(a, v, priority, team):
    ends = v.nom_ends.copy()
    done = kernel(LIB.forecast_kernel,(a.n,a.nr,a.ns,a.width),(a.site,a.nom,a.distance,a.speed,
        a.pre,a.parents,a.succ,a.children,priority,team,B(v.pending),v.available,v.pos,v.busy,ends))
    if done!=v.pending.sum() or not np.isfinite(ends).all():
        raise ValueError("incomplete global topological schedule")
    # CPython's sum semantics are also used in v1, including compensated
    # summation on Python 3.12. Keep original task order and float64 products.
    return sum((v.weights*np.maximum(0.,ends-v.deadlines)).tolist())


def fast_reconcile(a, snap, old, candidate, started):
    try:
        cp, ct = a.pack(candidate)
        if not a.legal(cp,ct):
            return old,False,{"reason":"invalid_row"}
    except (OverflowError,ValueError,TypeError):
        return reconcile_suffix(a.p,snap,old,candidate,started)
    op, ot = a.pack(old)
    v = View(a,snap)
    fixed = np.zeros(a.n,bool)
    fixed[list(started)] = True
    team_changed = (ot!=ct).any(axis=1)
    changed = team_changed | (op!=cp)
    stats = dict(priority_absorbed=int((fixed&changed&~team_changed).sum()),
                 teams_restored=int((fixed&team_changed).sum()))
    if not (changed&~fixed).any():
        return old,False,dict(stats,reason="empty_suffix")
    restore = np.flatnonzero(fixed&changed)
    rows = candidate
    if len(restore):
        cp,ct = cp.copy(),ct.copy()
        cp[restore],ct[restore] = op[restore],ot[restore]
        rows = list(candidate)
        for i in restore:
            rows[i] = old[i]
        rows = tuple(rows)
    delta = forecast_wt(a,v,cp,ct)-forecast_wt(a,v,op,ot)
    ok = delta<=EPS
    if ok:
        a.remember(rows,(cp,ct))
    return rows if ok else old,ok,dict(stats,forecast_delta=delta,reason="compatible" if ok else "degrading")
