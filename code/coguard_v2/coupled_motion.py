"""Synchronous four-neighbour floor with rolling, whole-leg space-time reservations."""
from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq
import itertools
import math

from coguard.kinematic_2d import _layout, _center
from coguard.instances import EPS, generate_instance
from coguard.simulator import Floor, initial_snapshot
from .lease_channel import ChannelFloor
from coguard.forecast import initial_calendars

CELL = 2.5


@lru_cache(None)
def layout(topology, style, ns):
    grid, base = _layout(topology)
    grid = [list(row) for row in grid]
    extra = ((4,12),(35,12),(4,28),(35,28)) if topology=="balanced" else ((5,19),(33,36),(34,3),(20,8))
    if style == "narrow":
        # An unbroken dividing wall forces cross-zone traffic through two gates.
        # Docks stay on opposite sides. The 2-cell wall is orthogonal to traffic.
        for y in range(1,39):
            for x in (18,19):
                grid[y][x] = "." if y in (20,31,32) else "#"
        for y in (20,31,32):
            for x in range(14,24):
                grid[y][x] = "."
    free = {40*y+x for y,row in enumerate(grid) for x,ch in enumerate(row) if ch=="."}
    docks = []
    for x,y in (*base,*extra)[:ns]:
        choices = (a for a in free if a not in docks)
        docks.append(min(choices,key=lambda a:(abs(a%40-x)+abs(a//40-y),a)))
    adj = {a:tuple(b for b in (a-40,a+1,a+40,a-1) if b in free) for a in free}
    fields = []
    for g in docks:
        q, dist = deque([g]), {g:0}
        while q:
            a=q.popleft()
            for b in adj[a]:
                if b not in dist:
                    dist[b]=dist[a]+1
                    q.append(b)
        assert all(a in dist for a in docks)
        fields.append(dist)
    return tuple(docks),adj,fields


def routed_public(p, topology, style):
    if style not in ("standard","narrow"):
        raise ValueError(style)
    if len(set(r.speed for r in p.robots)) != 1:
        raise ValueError("synchronous cell executor requires one fleet speed")
    docks,_,fields=layout(topology,style,len(p.stations))
    if len(docks)!=len(p.stations):
        raise ValueError("coupled floor supports up to eight stations")
    xy=tuple(_center((a%40,a//40)) for a in docks)
    dd=tuple(tuple(0. if s==d else (fields[d][a]+2)*CELL for d in range(len(docks))) for s,a in enumerate(docks))
    return replace(p,stations=xy,distances=dd)


@dataclass
class Leg:
    begin: int
    cells: list
    task: int
    dest: int
    epoch: int
    min_steps: int
    start_time: float

    @property
    def end(self):
        return self.begin+len(self.cells)-1


class Traffic:
    def __init__(self,p,topology,style):
        self.p=p
        self.dt=CELL/p.robots[0].speed
        self.docks,self.adj,self.fields=layout(topology,style,len(p.stations))
        self.resv,self.edges={},{}
        self.legs={}
        self.paths=[[] for _ in p.robots]
        self.ratios=[]
        self.ema=1.
        self.yields=self.detours=self.redirects=0
        self.redirect_receipts=[]
        self.partial_steps=0

    def berth(self,r,s):
        return -1-s*len(self.p.robots)-r

    def route(self,r,origin,start,dest,source):
        target=self.docks[dest]
        berth=self.berth(r,dest)
        d=self.fields[dest]
        def lower(a):
            if a==berth: return 0
            return d[self.docks[source]]+2 if a<0 else d[a]+1
        # Once earlier finite paths clear, an undisturbed static route is possible
        # from a berth. A live redirection can decline and keep its old reservation.
        until=max([start,*(v.end for v in self.legs.values())])+lower(origin)+8
        counter=itertools.count()
        queue=[(lower(origin),0,next(counter),origin)]
        parent={(origin,start):None}
        while queue:
            _,neg,_,a=heapq.heappop(queue)
            t=start-neg
            if a==berth:
                cells=[]
                while a is not None:
                    cells.append(a)
                    a=parent[a,t]
                    t-=1
                return list(reversed(cells)),lower(origin)
            if t>=until:
                continue
            choices=((self.docks[source],a) if a<0 else
                     ((berth,) if a==target else ()) + self.adj[a]+(a,))
            for b in choices:
                if b>=0 and self.resv.get((t+1,b),r)!=r:
                    continue
                if a>=0 and b>=0 and self.edges.get((t+1,b,a),r)!=r:
                    continue
                if (b,t+1) not in parent:
                    parent[b,t+1]=a
                    heapq.heappush(queue,(t+1-start+lower(b),neg-1,next(counter),b))
        return None

    def reserve(self,r,leg):
        for j,b in enumerate(leg.cells):
            t=leg.begin+j
            if b>=0: self.resv[t,b]=r
            if j and b>=0 and leg.cells[j-1]>=0: self.edges[t,leg.cells[j-1],b]=r
        self.legs[r]=leg
        self.paths[r].append(leg)
        return leg.end*self.dt

    def release(self,r,leg,after):
        for j,b in enumerate(leg.cells):
            t=leg.begin+j
            if t<=after: continue
            if b>=0: self.resv.pop((t,b),None)
            if j and b>=0 and leg.cells[j-1]>=0: self.edges.pop((t,leg.cells[j-1],b),None)

    def depart(self,r,source,dest,task,epoch,now):
        begin=math.ceil((now-EPS)/self.dt)
        result=self.route(r,self.berth(r,source),begin,dest,source)
        if result is None:
            raise RuntimeError("no berth-to-berth route")
        cells,dist=result
        return self.reserve(r,Leg(begin,cells,task,dest,epoch,dist,now))

    def redirect(self,r,dest,task,epoch,now):
        old=self.legs[r]
        # Retain the edge already released to the robot. Its next grid vertex is
        # the earliest horizon boundary that the updated order can replace.
        tick=math.ceil((now-EPS)/self.dt)
        if not old.begin<=tick<old.end or old.cells[tick-old.begin]<0: return None
        cell=old.cells[tick-old.begin]
        result=self.route(r,cell,tick,dest,None)
        if result is None: return None
        cells,dist=result
        self.release(r,old,tick)
        old.cells=old.cells[:tick-old.begin+1]
        self.partial_steps+=len(old.cells)-1
        self.redirects+=1
        self.redirect_receipts.append((r,old.task,task,cell,tick))
        return self.reserve(r,Leg(tick,cells,task,dest,epoch,dist,tick*self.dt))

    def arrive(self,r,now):
        leg=self.legs.pop(r)
        ratio=(now-leg.start_time)/(leg.min_steps*self.dt)
        assert ratio>=1-1e-8
        self.ratios.append(ratio)
        self.ema=.8*self.ema+.2*ratio
        self.release(r,leg,-1)

    def audit(self,until):
        # Replay finalized trajectories independently, including truncated legs.
        # Unique stationary (station, robot) berths never collide with grid cells.
        vertices,edges={},{}
        faults=Counter()
        waits=detours=0
        for r,paths in enumerate(self.paths):
            last=self.berth(r,self.p.robots[r].home)
            prev_t=0
            for leg in paths:
                assert leg.begin>=prev_t and leg.cells[0]==last
                if last>=0: assert leg.begin==prev_t
                prev_t=leg.end
                for j,b in enumerate(leg.cells):
                    t=leg.begin+j
                    if b>=0:
                        faults["obstacle"]+=b not in self.adj
                        other=vertices.setdefault((t,b),r)
                        faults["vertex"]+=other!=r
                    if not j: continue
                    a=leg.cells[j-1]
                    if a==b:
                        waits+=1
                    elif a>=0 and b>=0:
                        faults["obstacle"]+=b not in self.adj.get(a,())
                        faults["edge_swap"]+=edges.get((t,b,a),r)!=r
                        edges[t,a,b]=r
                        dist=self.fields[leg.dest]
                        if b in dist and a in dist:
                            detours+=dist[b]>=dist[a]
                    elif a!=b:
                        where=a if a<0 else b
                        s,owner=divmod(-where-1,len(self.p.robots))
                        assert owner==r and self.docks[s]==max(a,b)
                last=leg.cells[-1]
            assert last<0
        return dict(robot_steps=int(math.ceil((until-EPS)/self.dt))*len(self.p.robots),
                    grid_vertex_samples=len(vertices),fixed_obstacle=faults["obstacle"],
                    vertex=faults["vertex"],edge_swap=faults["edge_swap"],wait_steps=waits,
                    detour_steps=detours,yield_detour_steps=waits+detours,
                    redirects=self.redirects,redirect_receipts=self.redirect_receipts,
                    inflation_sum=sum(self.ratios),legs_completed=len(self.ratios),
                    partial_leg_steps=self.partial_steps,deadlocks=int(bool(self.legs)))


def outage_arrival(earliest_arrival, outage_until):
    return max(earliest_arrival, outage_until)

def certified_bounds(plant):
    # Only the released edge endpoint, map, public arrivals and observed outages
    # enter this relaxation. The changeable route suffix is excluded.
    p,snap,tr=plant.p,plant.snapshot(),plant.traffic
    factor=p.alpha_min if p.tail=="bounded" else 0.
    free,pos,station,ends=initial_calendars(p,snap,factor)
    base={}
    for r,leg in tr.legs.items():
        tick=min(leg.end,max(leg.begin,math.ceil((snap.now-EPS)/tr.dt)))
        base[r]=(tick*tr.dt,leg.cells[tick-leg.begin])
    bounds={}
    for i,task in enumerate(p.tasks):
        if snap.starts[i] is not None:
            continue
        team=snap.plan[i].team
        at=station[task.station]
        for r in team:
            if r in base:
                t,cell=base[r]
                travel=((tr.fields[task.station][cell]+1)*tr.dt if cell>=0 else
                        p.travel(r,(-cell-1)//len(p.robots),task.station))
                arrival=outage_arrival(t+travel,snap.unavailable_until[r])
            else:
                arrival=free[r]+p.travel(r,pos[r],task.station)
            at=max(at,arrival)
        for parent in task.pred:
            at=max(at,ends[parent])
            for r in team:
                if r in snap.plan[parent].team:
                    at=max(at,ends[parent]+p.travel(r,p.tasks[parent].station,task.station))
        bounds[i]=at
        ends[i]=at+factor*task.nominal
    return bounds

class WirelessMotionFloor(ChannelFloor):
    def __init__(self,p,q,hook,timing,topology,style,redirect):
        self.traffic=Traffic(p,topology,style)
        self.wire_redirect=redirect
        self.order_requests=[]
        super().__init__(p,initial_snapshot(p),q.actual_durations,q.waves,hook,timing)
        if hasattr(hook,"physical"):
            hook.physical=lambda: (self.traffic.ema,certified_bounds(self))

    def push(self,t,kind,arg):
        if kind=="arrive":
            r,dest=arg
            t=self.traffic.depart(r,self.pos[r],dest,self.new_task,self.epoch,self.now)
            self.legs[r]=dest,t
            self.events[-1]["eta"]=t
        super().push(t,kind,arg)

    def request_orders(self,i):
        if self.weights[i]<10:
            return
        dst=self.p.tasks[i].station
        for r in self.plan[i].team:
            old=self.traffic.legs.get(r)
            if (old is None or old.dest==dst or old.epoch>=self.epoch or
                (self.weights[i],-self.plan[i].priority,-self.deadlines[i]) <=
                (self.weights[old.task],-self.plan[old.task].priority,-self.deadlines[old.task])):
                continue
            token=(self.epoch,i,r,len(self.order_requests))
            dropped=self.u("ORDER_UPDATE",*token,"drop")<self.drop
            delay=(.02+.43*self.u("ORDER_UPDATE",*token,"jitter"))*self.p.median
            self.order_requests.append(token)
            self.channel.sends[(-1,self.epoch,"ORDER_UPDATE",token[-1])]=[self.now+.45*self.p.median,None]
            Floor.emit(self,"ORDER_SEND",token=token,drop=dropped,delay=delay)
            if not dropped:
                self.call_at(self.now+delay,self.receive_order,token,old,dst)

    def receive_order(self,token,old,dst):
        epoch,i,r,_=token
        self.channel.sends[(-1,epoch,"ORDER_UPDATE",token[-1])][1]=self.now
        current=(self.epoch==epoch and i in self.reserved and r in self.plan[i].team
                 and self.traffic.legs.get(r) is old)
        end=self.traffic.redirect(r,dst,i,epoch,self.now) if current else None
        Floor.emit(self,"ORDER_DELIVER",token=token,current=current,accepted=end is not None)
        if end is None:
            return
        # The old base edge survives. Only its replaceable suffix and ETA change.
        self.queue=[e for e in self.queue if not (e[3]=="arrive" and e[4][0]==r)]
        heapq.heapify(self.queue)
        self.legs[r]=dst,end
        Floor.push(self,end,"arrive",(r,dst))
        Floor.emit(self,"REDIRECT",robot=r,dest=dst,origin_dest=old.dest,eta=end,task=i,token=token)

    def emit(self,kind,**fields):
        if kind=="DEPART":
            self.new_task=fields["task"]
        if kind=="ARRIVE":
            self.traffic.arrive(fields["robot"],self.now)
        super().emit(kind,**fields)
        if kind=="DISPATCH" and self.wire_redirect:
            self.request_orders(fields["task"])


def make_floor(p,q,hook,timing,motion):
    topology,style,redirect=motion
    return WirelessMotionFloor(routed_public(p,topology,style),q,hook,timing,topology,style,redirect)
