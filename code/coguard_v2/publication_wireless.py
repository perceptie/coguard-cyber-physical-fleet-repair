"""Held-out wireless executions and independent event/trajectory evidence."""
from collections import Counter
from dataclasses import asdict, is_dataclass
import json
import math
import sys
from pathlib import Path
import coguard
from coguard.simulator import initial_snapshot
from .coupled_motion import WirelessMotionFloor, certified_bounds, routed_public
from .instances_v2 import generate_instance, Timing
from .lease_channel import Channel, ChannelFloor, run_floor
from .publication_core import controller

from .unbounded_baseline import UnreliableFloor

class Unbounded:
    configure = UnreliableFloor.configure
    acquire = UnreliableFloor.acquire
    publish = UnreliableFloor.publish

class NaiveLogical(Unbounded, ChannelFloor):
    pass

class AuditedMotion(WirelessMotionFloor):
    def __init__(self, *args, **kwargs):
        self.snap_bounds = {}
        self.motion_audit = Counter()
        super().__init__(*args, **kwargs)

    def emit(self, kind, **fields):
        if kind in ("WAVE","DECISION"):
            bounds = certified_bounds(self)
            if kind=="WAVE":
                self.motion_audit["outage_during_transit"] += sum(r in self.traffic.legs for r,_ in fields["outages"])
            for i, at in bounds.items():
                key = self.epoch, i
                self.snap_bounds[key] = max(at, self.snap_bounds.get(key, at))
        elif kind=="START":
            bound = self.snap_bounds.get((self.epoch, fields["task"]))
            if bound is not None:
                self.motion_audit["start_checks"] += 1
                self.motion_audit["violations"] += self.now + 1.e-8 < bound
        super().emit(kind, **fields)

class NaiveMotion(Unbounded, AuditedMotion):
    pass

def encode(obj):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(type(obj).__name__)

def trace_file(path, floor, case, m, horizons):
    tr = floor.traffic
    ticks = math.ceil((floor.now-1.e-9)/tr.dt)
    trajectories=[]
    yields=[]
    doors=[]
    for r, legs in enumerate(tr.paths):
        cells=[tr.berth(r,floor.p.robots[r].home)]*(ticks+1)
        seen=0
        for leg in legs:
            assert seen <= leg.begin and leg.end <= ticks
            cells[seen:leg.begin]=[cells[seen]]*(leg.begin-seen)
            cells[leg.begin:leg.end+1]=leg.cells
            for j,(a,b) in enumerate(zip(leg.cells,leg.cells[1:]),1):
                tick=leg.begin+j
                if a==b:
                    yields.append(dict(robot=r,task=leg.task,tick=tick,cell=a))
                if a>=0 and b>=0 and {a%40,b%40}=={18,19}:
                    assert a//40==b//40 and a//40 in (20,31,32)
                    doors.append(dict(robot=r,task=leg.task,tick=tick,from_cell=a,to_cell=b,
                                      width=1 if a//40==20 else 2))
            seen=leg.end
        cells[seen:]=[cells[seen]]*(ticks+1-seen)
        xy=[[(cell%40+.5)*2.5,(cell//40+.5)*2.5] if cell>=0 else None for cell in cells]
        trajectories.append(dict(robot=r,cells_by_tick=cells,xy_metres_by_tick=xy,legs=legs))
    assert len(yields)==m["wait_steps"]
    finishes={e["task"]:e["t"] for e in floor.events if e["event"]=="FINISH"}
    gantt=[dict(task=e["task"],station=e["station"],team=e["team"],start=e["t"],finish=finishes.get(e["task"]))
           for e in floor.events if e["event"]=="START"]
    data=dict(case=asdict(case),metrics=m,cell_metres=2.5,dt=tr.dt,grid_width=40,
              coordinates="floor cell = 40*y+x; private berth = -1-station*robots-robot; metric XY is null inside a private berth",
              traversable_cells=sorted(tr.adj),docks=tr.docks,doorways=[[18,20],[19,20],[18,31],[19,31],[18,32],[19,32]],
              trajectories=trajectories,yield_steps=yields,doorway_crossings=doors,redirect_base_horizon=horizons,gantt=gantt,
              events=floor.events,channel_feedback=floor.channel.feedback)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,default=encode,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)

def wireless(case, trace=None):
    assert 30000 <= case.seed <= 39999
    motion = case.exp == "exp7_coupled_narrow_aisle"
    p,q=generate_instance(case.seed,case.size,case.topology,case.disturbance,held_out=True,
                          speed_range=(10,10) if motion else (24,34))
    hook=controller(case.method,case.seed)
    naive=case.method in ("naive_unbounded","naive_v1_coguard")
    length=None if naive else (float(case.method.rsplit("_",1)[1][:-1]) if case.method.startswith("fixed_lease")
                               else "adaptive" if case.method.startswith("coguard2") else 2.5)
    tm=Timing()
    channel=Channel()
    if hasattr(hook,"set_channel"):
        hook.set_channel(channel,length)
    horizons=[]
    if motion:
        routed=routed_public(p,case.topology,"narrow")
        cls=NaiveMotion if naive else AuditedMotion
        f=cls(routed,q,hook,tm,case.topology,"narrow",case.method=="coguard2_full")
        if trace:
            redirect=f.traffic.redirect
            def record(r,dest,task,epoch,now):
                old=f.traffic.legs[r]
                old_cells=list(old.cells)
                end=redirect(r,dest,task,epoch,now)
                if end is not None:
                    new=f.traffic.legs[r]
                    index=new.begin-old.begin
                    horizons.append(dict(robot=r,at=now,boundary_tick=new.begin,old_task=old.task,new_task=task,
                                         old_base=old_cells[:index+1],withdrawn_horizon=old_cells[index:],
                                         new_horizon=new.cells.copy()))
                return end
            f.traffic.redirect=record
    else:
        cls=NaiveLogical if naive else ChannelFloor
        f=cls(p,initial_snapshot(p),q.actual_durations,q.waves,hook,tm)
    f.arm_channel(case.seed,case.drop,length,channel)
    f.audit_bounds=not naive
    m=run_floor(f,q)
    m["bound_audit"]=dict(f.bound_counts)
    m["makespan"]=None if m["completed"]!=len(p.tasks) else max(f.finishes)
    if motion:
        physical=f.traffic.audit(f.now)
        m.update(traffic_deadlocks=physical.pop("deadlocks"),**physical)
        m.update(outage_start_checks=f.motion_audit["start_checks"],outage_lower_violations=f.motion_audit["violations"],
                 outages_in_transit=f.motion_audit["outage_during_transit"],certified_bursts=len(getattr(hook,"search_log",[])))
        sends={tuple(e["token"]):e for e in f.events if e["event"]=="ORDER_SEND"}
        deliveries={tuple(e["token"]):e for e in f.events if e["event"]=="ORDER_DELIVER"}
        assert {k for k,e in sends.items() if not e["drop"]}==set(deliveries)
        assert all(abs(e["t"]-sends[k]["t"]-sends[k]["delay"])<1.e-7 for k,e in deliveries.items())
        assert m["redirects"]==sum(e["accepted"] for e in deliveries.values())
        m.update(redirect_packets=len(sends),redirect_drops=sum(e["drop"] for e in sends.values()))
    if trace:
        trace_file(trace,f,case,m,horizons)
    return m
