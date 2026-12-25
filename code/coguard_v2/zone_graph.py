"""Spatial partitions and frozen HGAT input features from public plant state."""
from types import SimpleNamespace

import numpy as np
from coguard.instances import EPS
import ctypes
from .arrays import B, D, F, I, LIB, Static
from .hgat_v2 import relative_travel

LIB.zone_bounds.argtypes = [ctypes.c_int]*3+[ctypes.c_void_p]*11+[ctypes.c_double]*2+[ctypes.c_void_p]*5
LIB.zone_bounds.restype = None
LIB.zone_pair_features.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*7
LIB.zone_pair_features.restype=None
LIB.zone_pair_codes.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
LIB.zone_pair_codes.restype=None
LIB.zone_task_columns.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_double]*2+[ctypes.c_void_p]
LIB.zone_task_columns.restype=None


class ZoneTopology(Static):
    def __init__(self,p,layout,zones=None):
        super().__init__(p)
        self.z = max(1,round(self.ns/5)) if zones is None else zones
        if type(self.z) is not int or not 1 <= self.z <= self.ns:
            raise ValueError("zone count must be an integer within the station count")
        ids = np.arange(self.ns)
        if layout=="hub" and self.z>1:
            # Ring stations are equidistant from the hub. Break numerical ties
            # by ring index so selected peripheral stations stay contiguous.
            near = np.lexsort((ids[1:],np.round(self.distance[0,1:],9)))[:round(self.ns/self.z)-1]+1
            first = np.r_[0,near]
            self.sites = [first,*np.array_split(np.setdiff1d(ids,first),self.z-1)]
        else:
            path=[]
            for j,y in enumerate(np.unique(self.xy[:,1])):
                row=ids[self.xy[:,1]==y]
                ordered=row[np.argsort(self.xy[row,0],kind="stable")]
                path.extend(ordered[::-1] if j%2 else ordered)
            self.sites = np.array_split(path,self.z)
        self.zone = np.empty(self.ns,np.int32)
        self.local_site = np.empty(self.ns,np.int32)
        for z,sites in enumerate(self.sites):
            self.zone[sites]=z
            self.local_site[sites]=np.arange(len(sites))
        self.base = self.zone[self.home]
        self.task_zone = self.zone[self.site]
        self.tasks = [np.flatnonzero(self.task_zone==z) for z in range(self.z)]
        self.task_ids = [I(t) for t in self.tasks]
        self.local_task = np.empty(self.n,int)
        for tasks in self.tasks:
            self.local_task[tasks]=np.arange(len(tasks))
        self.local_pred = []
        self.local_sites = [self.local_site[self.site[t]] for t in self.tasks]
        self.local_sites_global = [I(self.site[t]) for t in self.tasks]
        self.local_req = [I(self.req[t]) for t in self.tasks]
        self.local_nom = [D(self.nom[t]/p.median) for t in self.tasks]
        child = np.repeat(np.arange(self.n),np.diff(self.pre))
        self.depth = np.zeros(self.n,int)
        descendants = [set() for _ in p.tasks]
        for i in range(self.n):
            if p.tasks[i].pred:
                self.depth[i]=1+max(self.depth[j] for j in p.tasks[i].pred)
        for i in reversed(range(self.n)):
            for j in p.successors[i]:
                descendants[i].add(j)
                descendants[i].update(descendants[j])
        self.desc_a = np.repeat(np.arange(self.n),[len(v) for v in descendants])
        self.desc_b = I([j for group in descendants for j in sorted(group)])
        self.levels = [(self.parents[m],child[m]) for h in range(1,self.depth.max()+1)
                       if (m:=self.depth[child]==h).any()]
        self.cross_edges = int((self.task_zone[self.parents]!=self.task_zone[child]).sum())
        for z in range(self.z):
            m=(self.task_zone[self.parents]==z)&(self.task_zone[child]==z)
            self.local_pred.append(np.stack((self.local_task[self.parents[m]],self.local_task[child[m]])))
        self.neighbors=np.asarray([[self.distance[np.ix_(u,v)].min() for v in self.sites] for u in self.sites])
        self.population=np.bincount(self.base,minlength=self.z)
        self.requirements=np.asarray([(self.req==c).sum(1) for c in range(3)]).T


def allocate(a,v,borrow):
    owner=a.base.copy()
    demand=np.bincount(a.task_zone,weights=v.pending*a.nom,minlength=a.z)
    need=np.zeros((a.z,3),np.int32)
    np.maximum.at(need,a.task_zone,a.requirements*v.pending[:,None])
    idle=~v.blocked
    counts=np.bincount(owner[idle]*3+a.role[idle],minlength=3*a.z).reshape(-1,3)
    load=demand/np.maximum(1,a.population)
    if borrow:
        # Keep surplus moves bounded by each home-zone inventory. Physical
        # distance determines donors within the lighter-loaded eligible zones.
        balance=demand/max(1.,demand.sum())*a.nr
        target=np.minimum(np.ceil(1.40*a.population),np.ceil(balance)).astype(int)
        total=a.population.copy()
        moved=np.zeros(a.nr,bool)
        for z in np.argsort(-load,kind="stable"):
            shortage=need[z]>counts[z]
            minimum=np.maximum(target,np.ceil(.75*a.population).astype(int))
            candidate=((total>minimum)&(load<load[z])&(total[z]<target[z]))|np.any(shortage&(counts>need),axis=1)
            donors=np.flatnonzero(candidate)
            donors=donors[np.lexsort((donors,load[donors],a.neighbors[z,donors]))]
            for d in donors:
                if d==z:
                    continue
                shortage=np.maximum(0,need[z]-counts[z])
                wanted=max(0,int(target[z]-total[z]))
                if not wanted and not shortage.any():
                    break
                floor=max(target[d],int(np.ceil(.75*a.population[d])))
                can_share=load[d]<load[z] and total[d]>floor
                if not can_share and not np.any((shortage>0)&(counts[d]>need[d])):
                    continue
                eligible=np.flatnonzero((owner==d)&idle&~moved)
                near=a.distance[np.ix_(v.pos[eligible],a.sites[z])].min(1)
                for r in eligible[np.argsort(near,kind="stable")]:
                    c=a.role[r]
                    if counts[d,c]<=need[d,c]:
                        continue
                    role_short=counts[z,c]<need[z,c]
                    surplus=(load[d]<load[z] and total[d]>floor)
                    if not role_short and (total[z]>=target[z] or not surplus):
                        continue
                    owner[r]=z
                    moved[r]=True
                    total[z]+=1
                    total[d]-=1
                    counts[z,c]+=1
                    counts[d,c]-=1
                    if total[z]>=target[z] and np.all(counts[z]>=need[z]):
                        break
        assert not np.any((owner!=a.base)&v.blocked)
    capacity=np.bincount(owner*3+a.role,minlength=3*a.z).reshape(-1,3)
    if np.any(capacity<need):
        raise ValueError("infeasible zonal role inventory")
    return owner,demand,int((counts<need).sum())


def reference_features(a,v):
    p=a.p
    floor=p.alpha_min if p.tail=="bounded" else 0.
    free,busy,ends=v.calendars(a,floor)
    lower=busy[a.site].copy()
    members=v.team[a.slots,a.columns]
    arrivals=free[members]+a.distance[v.pos[members],a.site[a.slots]]/a.speed[members]
    np.maximum.at(lower,a.slots,arrivals)
    ends[v.pending]=lower[v.pending]+floor*a.nom[v.pending]
    due,weight=v.deadlines.copy(),v.weights.copy()
    critical=np.zeros(a.n,bool)
    for pred,child in reversed(a.levels):
        m=v.pending[child]
        x,y=pred[m],child[m]
        np.minimum.at(due,x,due[y]-a.nom[y])
        np.maximum.at(weight,x,weight[y])
    for pred,child in a.levels:
        m=v.pending[child]
        x,y=pred[m],child[m]
        # Lower bounds include old shared-robot travel even on cross-zone arcs.
        same=(v.team[x,:,None]==v.team[y,None,:])&(v.team[x,:,None]>=0)
        shared=same.any(axis=2)
        extra=np.max(np.where(shared,a.distance[a.site[x],a.site[y]][:,None]/a.speed[v.team[x]],0.),axis=1)
        np.maximum.at(lower,y,ends[x]+extra)
        ends[y]=lower[y]+floor*a.nom[y]
        tight=(weight[x]>=10)&(weight[y]>=10)&v.pending[x]&(due[x]>=due[y]-a.nom[y]-EPS)
        critical[x[tight]]=critical[y[tight]]=True
    lower=np.where(v.pending,lower-v.now,0.)
    return lower,due,weight,critical


def public_features(a,v):
    floor=a.p.alpha_min if a.p.tail=="bounded" else 0.
    free,busy,ends=v.calendars(a,floor)
    lower=np.zeros(a.n)
    critical=np.zeros(a.n,np.uint8)
    due,weight=v.deadlines.copy(),v.weights.copy()
    inputs=(a.site,a.pre,a.parents,v.team,v.pos,a.nom,a.speed,a.distance,B(v.pending),free,busy)
    outputs=(ends,due,weight,lower,critical)
    LIB.zone_bounds(a.n,a.ns,a.width,*(x.ctypes.data for x in inputs),v.now,floor,
                    *(x.ctypes.data for x in outputs))
    return lower,due,weight,critical.astype(bool)


def build_zone_graphs(a,v,snap,tm,borrow,pd=0.,kappa=1.,compact=False):
    p,m=a.p,a.p.median
    owner,demand,short=allocate(a,v,borrow)
    lower,due,effw,critical=public_features(a,v)
    prep=tm.prep(p,v.now+tm.c*m,1)-v.now
    imminent=v.pending&(lower<=prep+EPS)
    urgent=(v.weights>=10)&v.pending
    elapsed=np.where(v.active,v.now-v.starts,0.)
    remain=np.where(v.active,np.maximum(0.,a.nom-elapsed),np.where(v.pending,a.nom,0.))
    work=np.bincount(a.desc_a,weights=remain[a.desc_b],minlength=a.n)
    task=F(np.asarray([a.nom/m,elapsed/a.nom,remain/a.nom,lower/m,(lower-prep)/m,
            (v.deadlines-v.now-a.nom)/m,(due-v.now-a.nom)/m,np.log1p(v.weights),np.log1p(effw),
            work/m,a.depth/max(1,a.depth.max()),v.active,v.pending,urgent,(effw>=10)&v.pending,
            imminent,critical|urgent,v.priority/15,np.zeros(a.n)]).T)
    columns=np.empty((a.n,3),np.float32)
    args=(a.site,a.zone,B(v.pending),a.nom,due,v.deadlines)
    LIB.zone_task_columns(a.n,a.ns,*(x.ctypes.data for x in args),v.now,m,columns.ctypes.data)
    task[:,5:7]=columns[:,:2]
    task[:,18]=columns[:,2]
    nr=a.nr
    team=v.team[a.slots,a.columns]
    counts=np.bincount(team,weights=v.pending[a.slots],minlength=nr)
    totals=np.bincount(team,weights=(a.nom*v.pending)[a.slots],minlength=nr)
    urgency=np.bincount(team,weights=urgent[a.slots],minlength=nr)
    immed=np.bincount(team,weights=imminent[a.slots],minlength=nr)
    affinity=np.bincount(team*a.ns+a.site[a.slots],weights=v.pending[a.slots],
                      minlength=nr*a.ns).reshape(nr,a.ns)/np.maximum(1,counts[:,None])
    site_count=np.bincount(a.site,weights=v.pending,minlength=a.ns)
    site_work=np.bincount(a.site,weights=a.nom*v.pending,minlength=a.ns)
    site_urgent=np.bincount(a.site,weights=a.nom*urgent,minlength=a.ns)
    nonurgent=imminent&~urgent
    site_non=np.bincount(a.site,weights=nonurgent,minlength=a.ns)
    longest=np.zeros(a.ns)
    np.maximum.at(longest,a.site,a.nom*nonurgent/m)
    mean_w=np.bincount(a.site,weights=np.log1p(effw)*v.pending,minlength=a.ns)/np.maximum(1,site_count)
    available=(v.available-v.now)/m
    current=v.current
    legacy=np.zeros(nr,np.int64)
    for z in range(a.z):
        ids=np.flatnonzero(owner==z)
        legacy[ids]=np.arange(len(ids))
    graphs=[]
    for z,(ids,sites) in enumerate(zip(a.tasks,a.sites)):
        robots=np.flatnonzero(owner==z)
        nt,nr,ns=len(ids),len(robots),len(sites)
        s=a.local_sites[z]
        count=max(1,site_count[sites].sum())
        pw=max(1.,site_work[sites].sum())
        home=a.home[robots]
        pos=v.pos[robots]
        load=site_work[sites]/pw
        station=F(np.column_stack((a.xy[sites]/100,(v.busy[sites]-v.now)/m,site_count[sites]/count,load,
                 site_urgent[sites]/pw,site_non[sites]/count,longest[sites],mean_w[sites],
                 np.bincount(home,minlength=a.ns)[sites]/nr)))
        role=a.role[robots]
        robot=F(np.column_stack((role==0,role==1,role==2,available[robots],v.transit[robots]/m,
                 v.outage[robots]/m,a.speed[robots]/30,a.xy[pos]/100,counts[robots]/count,totals[robots]/pw,
                 urgency[robots]/count,immed[robots]/count,site_count[home]/count)))
        fraction=v.pending[ids].mean()
        context=F([tm.c,tm.g,tm.w_wait,tm.delta_phase/m,fraction,urgent[ids].sum()/count,
                np.count_nonzero(v.outage[robots])/nr,load.max(),nr/(3*ns),1-fraction,pd,np.log(kappa),
                np.clip(lower[ids][v.pending[ids]].min(initial=np.inf)/m-tm.c,-1,4)])
        old=v.team[ids]
        row,col=np.nonzero((old>=0)&(owner[old]==z))
        member=legacy[old[row,col]]
        dist=a.distance[np.ix_(pos,sites)]
        # Link to closest other owned station and owned home/physical/destination links.
        near=np.where(dist>EPS,dist,np.inf)
        links=(near<=near.min(1)[:,None]+1.e-7*np.maximum(1.,near.min(1)[:,None]))
        links|=(pos[:,None]==sites)|(current[robots,None]==sites)|(home[:,None]==sites)
        rob,st=np.nonzero(links)
        costs=dist[rob,st]/(a.speed[robots[rob]]*m)
        forward=(a.local_pred[z],np.stack((row,nt+member)),np.stack((np.arange(nt),nt+nr+s)),
                 np.stack((nt+rob,nt+nr+st)))
        edges=[e for pair in forward for e in (pair,pair[::-1])]
        sizes=[e.shape[1] for e in edges]
        edge=np.concatenate(edges,axis=1)
        distance=np.concatenate((np.zeros(sum(sizes[:-2]),np.float32),F(costs),F(costs)))
        proto=np.zeros((ns,nr,9),np.float32)
        proto[:,:,0]=(a.distance[np.ix_(current[robots],sites)]/(a.speed[robots,None]*m)).T*kappa
        proto[:,:,1]=available[robots]
        proto[:,:,2]=v.outage[robots]/m
        proto[:,:,4]=sites[:,None]==home
        proto[:,:,6]=load[:,None]
        proto[:,:,7]=affinity[np.ix_(robots,sites)].T
        proto[:,:,8]=relative_travel(proto[:,:,0].astype(float)*m,m)
        local_robots=np.full(a.nr,-1,np.int32)
        local_robots[robots]=np.arange(nr)
        codes=None
        if compact:
            variants=np.repeat(proto[:,None,:,:],4,axis=1)
            variants[:,1::2,:,3]=1
            variants[:,2:,:,5]=1
            pair=variants.reshape(-1,9)
            codes=np.empty((nt,nr),np.int32)
            args=(a.task_ids[z],s,v.team,local_robots,imminent,codes)
            LIB.zone_pair_codes(nt,nr,a.width,*(x.ctypes.data for x in args))
        else:
            pair=np.empty((nt,nr,9),np.float32)
            args=(a.task_ids[z],s,v.team,local_robots,imminent,proto,pair)
            LIB.zone_pair_features(nt,nr,ns,a.width,*(x.ctypes.data for x in args))
        graphs.append(SimpleNamespace(task=task[ids],robot=robot,station=station,context=context,edge=edge,
                relation=np.repeat(np.arange(8),sizes),distance=distance,site=s,pair=pair,pair_codes=codes,ids=ids,robots=robots,
                z=z,kappa=kappa,pending=np.flatnonzero(v.pending[ids]),role=role))
    return graphs,owner,demand,lower,short
