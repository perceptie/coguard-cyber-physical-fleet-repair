"""Fused native forecast calendars with reference-order float64 WT reduction."""
import ctypes
import numpy as np
from .arrays import B, D, I, LIB, Static, View, kernel

LIB.forecast_batch.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*15
_cache = None

def fast_batch_forecast_wt(p,snap,plans):
    global _cache
    if not 1<=len(plans)<=6:
        raise ValueError("expected one to six candidate plans")
    if _cache is None or _cache.p is not p:
        _cache=Static(p)
    a=_cache
    v=View(a,snap)
    packed=[a.pack(plan) for plan in plans]
    priorities=I([entry[0] for entry in packed])
    teams=I([entry[1] for entry in packed])
    ends=D(np.tile(v.nom_ends,(len(plans),1)))
    count=kernel(LIB.forecast_batch,(len(plans),a.n,a.nr,a.ns,a.width),
            (a.site,a.nom,a.distance,a.speed,a.pre,a.parents,a.succ,a.children,priorities,teams,
             B(v.pending),v.available,v.pos,v.busy,ends))
    if count!=np.count_nonzero(v.pending) or not np.isfinite(ends).all():
        raise ValueError("incomplete candidate calendar")
    return np.asarray([sum(row) for row in (v.weights*np.maximum(0.,ends-v.deadlines)).tolist()])
