"""Thin, single-threaded CPU calendar kernel; NumPy retains the frozen RNG."""
import ctypes
from functools import lru_cache
import numpy as np
from coguard.hgat_repair import rank_priorities, SIGMA, TEMPERATURE
from coguard.instances import Row
from pathlib import Path


@lru_cache(None)
def kernel():
    f=ctypes.CDLL(str(Path(__file__).with_name("lib_coguard_v2.so"))).decode_batch
    f.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*13
    f.restype=None
    return f


def five_neighbors(g,out,rng):
    mu,logits,_,_,scale=out
    ids=g.pending
    b,nr,ns=5,len(g.role),len(g.station)
    priorities=np.broadcast_to(mu[ids],(b,len(ids))).copy()
    priorities+=rng.normal(0,.3*SIGMA,priorities.shape)
    order,levels=rank_priorities(priorities)
    width=max(map(len,g.req))
    req=np.asarray([q+(-1,)*(width-len(q)) for q in g.req],dtype=np.int32)
    noise=(.3*TEMPERATURE)*rng.gumbel(size=(b,len(ids),width,nr))
    selected=np.full((b,len(g.old),width),-1,dtype=np.int32)
    arrays=(np.ascontiguousarray(ids[order],dtype=np.int32),np.ascontiguousarray(g.site,dtype=np.int32),
            np.ascontiguousarray(g.role,dtype=np.int32),req,np.ascontiguousarray(logits,dtype=np.float32),
            np.ascontiguousarray(scale,dtype=np.float32),np.ascontiguousarray(g.travel,dtype=np.float64),
            np.ascontiguousarray(g.nominal,dtype=np.float64),noise,np.tile(g.available,(b,1)).astype(np.float64),
            np.tile(g.pos,(b,1)).astype(np.int32),np.tile(g.station[:,2],(b,1)).astype(np.float32),selected)
    kernel()(b,len(ids),nr,ns,width,len(g.old),*(a.ctypes.data for a in arrays))
    assert (selected[:,ids,0]>=0).all()
    plans=[]
    ids_list=ids.tolist()
    for sample in range(b):
        plan=list(g.old)
        for i,priority,team in zip(ids_list,levels[sample].tolist(),selected[sample,ids].tolist()):
            plan[i]=Row(priority,tuple(team[:len(g.req[i])]))
        plans.append(tuple(plan))
    return plans



class _FocusedBurst(ctypes.Structure):
    _fields_ = [(k,ctypes.c_int) for k in ("n","nr","ns","width","pending")]+[
        (k,ctypes.c_void_p) for k in (
        "order","site","role","req","logits","scale","travel","nominal_scaled","noise",
        "decoder_free","decoder_pos","decoder_busy","nom","dist","speed","pre","parents",
        "succ","children","priority","teams","pending_mask","free","pos","busy","ends")]


class PackedCandidates:
    def __init__(self, graph, greedy, levels, teams, costs):
        self.g, self.greedy = graph,greedy
        self.levels,self.teams,self.costs=levels,teams,costs

    def plan(self, candidate):
        if candidate==0:
            return self.greedy
        rows=list(self.g.old)
        idx=self.g.pending
        for i,level,team in zip(idx.tolist(),self.levels[candidate,idx].tolist(),self.teams[candidate,idx].tolist()):
            rows[i]=Row(level,tuple(team[:len(self.g.req[i])]))
        return tuple(rows)


_static=None


def focused_burst(p,snap,g,out,greedy,rng):
    """One native call decodes five sampled coalitions and scores all six plans."""
    from .arrays import B,D,F,I,LIB,Static,View
    global _static
    if _static is None or _static.p is not p:
        _static=Static(p)
    a=_static
    v=View(a,snap)
    mu,logits,_,_,scale=out
    ids=g.pending
    priorities=np.broadcast_to(mu[ids],(5,len(ids))).copy()
    priorities+=rng.normal(0.,.3*SIGMA,priorities.shape)
    order,levels=rank_priorities(priorities)
    noise=(.3*TEMPERATURE)*rng.gumbel(size=(5,len(ids),a.width,a.nr))
    levels_all=np.tile(v.priority,(6,1))
    teams=np.tile(v.team,(6,1,1))
    levels_all[0],teams[0]=a.pack(greedy)
    levels_all[1:,ids]=levels
    ends=D(np.tile(v.nom_ends,(6,1)))
    arrays=(I(ids[order]),a.site,a.role,a.req,F(logits),F(scale),D(g.travel),D(g.nominal),noise,
            D(np.tile(g.available,(5,1))),I(np.tile(g.pos,(5,1))),F(np.tile(g.station[:,2],(5,1))),
            a.nom,a.distance,a.speed,a.pre,a.parents,a.succ,a.children,levels_all,teams,B(v.pending),
            v.available,v.pos,v.busy,ends)
    packed=_FocusedBurst(a.n,a.nr,a.ns,a.width,len(ids),*(x.ctypes.data for x in arrays))
    fn=LIB.focused_burst
    fn.argtypes=[ctypes.POINTER(_FocusedBurst)]
    fn.restype=ctypes.c_int
    if fn(ctypes.byref(packed)) or not np.isfinite(ends).all():
        raise ValueError("incomplete fused candidate calendar")
    costs=np.asarray([sum(row) for row in (v.weights*np.maximum(0.,ends-v.deadlines)).tolist()])
    return PackedCandidates(g,greedy,levels_all,teams,costs)


def greedy_plan(g,out):
    """Deterministic role-calendar decode with the same station float32 writeback."""
    from .arrays import D,F,I
    mu,logits,_,_,scale=out
    ids=g.pending
    order,levels=rank_priorities(mu[ids][None,:])
    width=max(map(len,g.req))
    req=I([q+(-1,)*(width-len(q)) for q in g.req])
    teams=np.full((len(g.old),width),-1,np.int32)
    arrays=(I(ids[order]),I(g.site),I(g.role),req,F(logits),F(scale),D(g.travel),D(g.nominal),None,
            g.available.astype(np.float64,copy=True),g.pos.astype(np.int32,copy=True),g.station[:,2].copy(),teams)
    kernel()(1,len(ids),len(g.role),len(g.station),width,len(g.old),
             *(x.ctypes.data if x is not None else None for x in arrays))
    if (teams[ids,0]<0).any():
        raise ValueError("infeasible role calendar")
    rows=list(g.old)
    for i,level,team in zip(ids.tolist(),levels[0].tolist(),teams[ids].tolist()):
        rows[i]=Row(level,tuple(team[:len(g.req[i])]))
    return tuple(rows)
