"""Single frozen disjoint HGAT forward, per-zone calendar decode, global protocol."""
from itertools import chain
from time import perf_counter_ns

import numpy as np
import torch
from coguard.instances import EPS, Row
from coguard.hgat_repair import SIGMA, TEMPERATURE, rank_priorities
from .indexed_floor import IndexedFloor
from .lease_channel import lease_horizon,risk_lease
from .arrays import D, F, I, LIB, View, fast_reconcile, forecast_wt, kernel
from .zone_graph import ZoneTopology, build_zone_graphs


def host_batch(outputs):
    shapes=[[(tuple(x.shape),x.numel()) for x in group] for group in outputs]
    packed=torch.cat([x.detach().reshape(-1) for x in chain.from_iterable(outputs)]).cpu().numpy()
    start=0
    groups=[]
    for group in shapes:
        tensors=[]
        for shape,size in group:
            end=start+size
            tensors.append(packed[start:end].reshape(shape))
            start=end
        groups.append(tensors)
    return groups


def decode(a,v,g,out,rng=None):
    ids,robots,pend=g.ids,g.robots,g.pending
    mu,logits,_,_,scale=out
    score=mu[pend].copy()
    noise=None
    if rng is not None:
        score+=rng.normal(0,.30*SIGMA,len(pend))
        uniforms=rng.random((len(pend),a.width,len(robots)))
        np.subtract(1.,uniforms,out=uniforms)
        np.maximum(np.finfo(float).eps,np.minimum(uniforms,np.nextafter(1.,0.)),out=uniforms)
        np.log(uniforms,out=uniforms)
        np.negative(uniforms,out=uniforms)
        np.log(uniforms,out=uniforms)
        noise=F(-uniforms)
    order,levels=rank_priorities(score[None,:])
    result=np.full((len(ids),a.width),-1,np.int32)
    if not hasattr(g,"decode_inputs"):
        g.decode_inputs=(a.local_sites_global[g.z],a.local_req[g.z],I(g.role),a.local_nom[g.z],
            D((v.available[robots]-v.now)/a.p.median),I(v.pos[robots]),D((v.busy-v.now)/a.p.median),
            a.distance,D(g.kappa/(a.speed[robots]*a.p.median)),F(logits),F(scale))
    kernel(LIB.decode_kernel,(len(pend),len(robots),a.ns,a.width),
           (I(pend[order[0]]),*g.decode_inputs,noise),.30*TEMPERATURE,result.ctypes.data)
    team=result[pend]
    if np.any((team<0)!=(a.req[ids[pend]]<0)):
        raise ValueError("unfilled role slot")
    return ids[pend],I(levels[0]),I(np.where(team>=0,robots[team],-1))


def zone_admission(a,v,tm,changed,lower,graphs,outputs,pd,lease):
    # Every learned choice is local. The global executor checks the composed
    # suffix. Old teams may include robots owned by other zones.
    def horizon_for(k):
        nominal=tm.prep(a.p,v.now+tm.c*a.p.median,k)-v.now
        if lease is None:
            return nominal
        duration=risk_lease(pd,k,tm,a.p.median)[1] if lease=="adaptive" else lease
        return max(nominal,lease_horizon(tm,a.p.median,k,duration))
    horizon=horizon_for(1)
    race=changed & v.pending & (lower<=horizon+EPS)
    guards=set()
    full=[]
    for g,out in zip(graphs,outputs):
        ids=g.ids
        local=race[ids]
        eligible=ids[local & (v.weights[ids]<10)]
        n=max(1,len(g.pending))
        robots=np.unique(v.team[eligible])
        options=np.r_[np.intersect1d(robots,g.robots),a.nr+np.unique(a.site[eligible])]
        features=np.array([1.,changed[ids].sum()/n,local.sum()/n,
                           (local & (g.task[:,14]>0)).sum()/n,len(options)/(len(g.robots)+len(g.station))],"f")
        cover=np.unique(a.site[ids[local]])
        logits=out[2]@features+np.array([0,1,len(cover)])*np.log1p(-min(pd,1.-1e-7))
        mode=np.where([True,len(options)>0,len(cover)>0],logits,-np.inf).argmax()
        if mode==1:
            resources=np.r_[g.robots,a.nr+a.sites[g.z]]
            legal=np.isin(resources,options)
            guards.add(int(resources[np.where(legal,out[3],-np.inf).argmax()]))
        elif mode==2:
            full.append(g.z)
    while full:
        k=len(guards)
        h=horizon_for(k)
        mask=changed & v.pending & (lower<=h+EPS) & np.isin(a.task_zone,full)
        guards.update((a.nr+np.unique(a.site[mask])).tolist())
        if len(guards)==k:
            break
    h=horizon_for(len(guards))
    scope=np.flatnonzero(changed & v.pending & (lower<=h+EPS))
    protected=np.isin(a.nr+a.site[scope],list(guards)) | np.isin(v.team[scope],list(guards)).any(1)
    return tuple(sorted(guards)),len(scope),int((~protected).sum())


class ZonePolicy:
    def __init__(self,p,layout,model,method,device,seed,zones=None):
        before=perf_counter_ns()
        self.a=ZoneTopology(p,layout,zones)
        self.a.pack(p.initial_plan)
        self.topology_ms=(perf_counter_ns()-before)/1e6
        self.model,self.method,self.device=model,method,device
        self.rng=np.random.default_rng(seed)
        self.decisions=[]

    @torch.inference_mode()
    def warm(self,snap,tm):
        graphs,*_=build_zone_graphs(self.a,View(self.a,snap),snap,tm,True,compact=True)
        for _ in range(2):
            host_batch(self.model(graphs))
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(0)

    @torch.inference_mode()
    def __call__(self,p,snap,tm,pd=0.,kappa=1.,lease=None):
        start=perf_counter_ns()
        a=self.a
        v=View(a,snap)
        graphs,owner,demand,lower,short=build_zone_graphs(a,v,snap,tm,True,pd,kappa,compact=True)
        extracted=perf_counter_ns()
        tensors=self.model(graphs)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(0)
        encoded=perf_counter_ns()
        outputs=host_batch(tensors)
        cp,ct=v.priority.copy(),v.team.copy()
        seen=np.zeros(a.n,np.int8)
        for g,out in zip(graphs,outputs):
            ids,prior,team=decode(a,v,g,out)
            cp[ids],ct[ids]=prior,team
            seen[ids]+=1
        focus=[]
        if self.method=="coguard2_zone_s":
            congestion=demand/np.bincount(owner,minlength=a.z)
            candidates=[int(z) for z in np.argsort(-congestion,kind="stable") if len(graphs[z].pending)]
            focus=candidates[:2]
            best_cost=forecast_wt(a,v,cp,ct)
            for z in focus:
                g,out=graphs[z],outputs[z]
                ids=g.ids[g.pending]
                best_prio,best_team=cp[ids],ct[ids]
                for _ in range(5):
                    _,prior,team=decode(a,v,g,out,self.rng)
                    cp[ids],ct[ids]=prior,team
                    cost=forecast_wt(a,v,cp,ct)
                    if cost<best_cost:
                        best_prio,best_team,best_cost=prior,team,cost
                cp[ids],ct[ids]=best_prio,best_team
        assert np.array_equal(seen,v.pending)
        cross=(ct>=0)&(owner[ct]!=a.task_zone[:,None])
        if cross[v.pending].any() or not a.legal(cp,ct):
            raise AssertionError("cross-zone ownership or global role violation")
        changed=(cp!=v.priority)|(ct!=v.team).any(1)
        active=np.flatnonzero(changed)
        rows=list(snap.plan)
        for i,level,team,length in zip(active.tolist(),cp[active].tolist(),ct[active].tolist(),
                                      (a.req[active]>=0).sum(1).tolist()):
            rows[i]=Row(level,tuple(team[:length]))
        plan=tuple(rows)
        a.remember(plan,(cp,ct))
        guards,race,uncovered=zone_admission(a,v,tm,changed,lower,graphs,outputs,pd,lease)
        incumb_cross=(v.team>=0)&(owner[v.team]!=a.task_zone[:,None])
        urgent=(v.weights>=10)&v.pending
        row=dict(t=snap.now,epoch=snap.epoch,zones=len(graphs),forwards=1,changed=len(active),
            task_count=a.n,pending=int(v.pending.sum()),included=int(seen.sum()),urgent=int(urgent.sum()),
            urgent_included=int(seen[urgent].sum()),urgent_changed=int((urgent&changed).sum()),
            stations=sum(len(s) for s in a.sites),robots=sum(len(g.robots) for g in graphs),
            max_zone_robots=max(len(g.robots) for g in graphs),max_zone_tasks=max(len(g.ids) for g in graphs),
            borrowed_idle=int((owner!=a.base).sum()),immediate_role_shortfalls=short,
            old_cross_zone_rows=int(incumb_cross[v.pending].any(1).sum()),cross_zone_proposed_rows=0,
            cross_precedences=a.cross_edges,guards=len(guards),race_rows=race,uncovered_old_race_rows=uncovered,
            focused_zones=focus,samples_per_focused_zone=5 if focus else 0,fast_global_reconcile_ms=[])
        done=perf_counter_ns()
        row.update(zone_extract_ms=(extracted-start)/1e6,batched_encoder_ms=(encoded-extracted)/1e6,
                   batched_gpu_encoder_ms=(encoded-extracted)/1e6 if str(self.device).startswith("cuda") else None,
                   decode_compose_ms=(done-encoded)/1e6,policy_ms=(done-start)/1e6)
        self.decisions.append(row)
        return plan,("selective" if guards else "optimistic") if len(active) else "none",guards,tm


class ZoneFloor(IndexedFloor):
    def __init__(self,*args,compare=False,**kwargs):
        self.compare=compare
        self.equivalence=0
        super().__init__(*args,**kwargs)

    def observe(self):
        # Measure the complete synchronous issuer, including the public plan
        # checks and transaction registration, separately from logical waits.
        while self.waiting and self.tx is None:
            wave,retry=self.waiting.popleft()
            before=perf_counter_ns()
            snap=self.snapshot()
            hook_start=perf_counter_ns()
            plan,mode,guards,timing=self.hook(self.p,snap,self.timing)
            hook_ms=(perf_counter_ns()-hook_start)/1e6
            self.emit("DECISION",wave=wave,retry=retry,ms=hook_ms,mode=mode)
            if mode!="none" and plan!=self.plan:
                self.begin(plan,mode,guards,timing,wave,retry,hook_ms)
            self.hook.decisions[-1]["issue_ms"]=(perf_counter_ns()-before)/1e6

    def validate(self):
        tx=self.tx
        start=perf_counter_ns()
        if tx["epoch"]!=self.epoch or tx["old"]!=self.plan:
            result=(self.plan,False)
        else:
            if not tx["reconcile"]:
                raise ValueError("zone protocol requires suffix reconciliation")
            snap=self.snapshot()
            fixed=set(range(len(self.plan)))-self.pending
            candidate,ok,info=fast_reconcile(self.hook.a,snap,self.plan,tx["candidate"],fixed)
            result=candidate,ok
        elapsed=(perf_counter_ns()-start)/1e6
        self.hook.decisions[-1]["fast_global_reconcile_ms"].append(elapsed)
        if self.compare:
            reference=super().validate()
            if reference!=result:
                raise AssertionError("frozen validator mismatch")
            self.equivalence+=1
        return result
