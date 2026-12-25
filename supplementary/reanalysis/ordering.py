"""Check event and forecast ordering and greedy decoding in the pinned release.

Run from a disposable CPU build of the public tree. Alternative event orders
and priority ties are diagnostic only. This does not rerun a benchmark.
"""
from pathlib import Path
import json, sys, os, heapq
from tempfile import TemporaryDirectory
import numpy as np

if not __debug__:
    raise SystemExit("Assertions are required.")
root = Path.cwd()
sys.dont_write_bytecode=True
sys.path.insert(0,str(root/"code"))
os.environ.update(COGUARD_TRAINING=str(root/"checkpoints"), CUDA_VISIBLE_DEVICES="0",
                  CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
from coguard.instances import EPS, Robot, Row, Task, Timing, Wave, make_public
from coguard.formal import reconcile_suffix
from coguard.forecast import forecast
from coguard.simulator import Floor, initial_snapshot
from coguard_v2.arrays import Static, fast_reconcile
from coguard_v2.instances_v2 import generate_instance


def event_priority():
    class QueueOnly(Floor):
        def push(self,t,kind,arg):
            assert t >= self.now - EPS
            heapq.heappush(self.queue,(max(t,self.now),0,next(self.seq),kind,arg))
    p=make_public([(0,0)],[Robot(0,1.,0),Robot(1,1.,0)],
                  [Task(0,(0,1),1.,(),1.,due) for due in (1.,2.)],
                  [Row(i,(0,1)) for i in range(2)])
    out={}
    for impl in (Floor,QueueOnly):
        f=impl(p,initial_snapshot(p),[1.,1.],(Wave(1.,(1,),1.,(),((0,1.4),)),))
        f.run()
        wt=sum(w*max(0.,x-y) for w,x,y in zip(f.weights,f.finishes,f.deadlines))
        out[impl.__name__]=dict(order=[e["event"] for e in f.events if e["t"]==1.],
                                finishes=f.finishes,WT=wt)
    assert out['Floor']['WT']==0. and abs(out['QueueOnly']['WT']-5.2)<1e-12
    return out


def by_id(p,s,rows):
    todo={i for i,x in enumerate(s.starts) if x is None}
    while todo:
        winner=min((i for i in todo if todo.isdisjoint(p.tasks[i].pred)),
                   key=lambda i:(rows[i].priority,i))
        yield winner
        todo.remove(winner)


def order_check(p,s,candidate):
    started={i for i,x in enumerate(s.starts) if x is not None}
    old=s.plan
    rebuilt=tuple(old[i] if i in started else x for i,x in enumerate(candidate))
    py=reconcile_suffix(p,s,old,candidate,started)
    native=fast_reconcile(Static(p),s,old,candidate,started)
    assert py[:2]==native[:2] and old!=rebuilt
    d={}
    for name in ('fifo','identifier'):
        pair=[forecast(p,s,a,order=None if name=='fifo' else list(by_id(p,s,a))) for a in (old,rebuilt)]
        d[name]=dict(costs=[x.wt for x in pair],admitted=bool(pair[1].wt-pair[0].wt<=EPS))
        if len(p.tasks)<=3:
            d[name]["orders"]=[x.order for x in pair]
    assert py[1]==d["fifo"]["admitted"]
    return d


def queue_example():
    p=make_public([(0,0)],[Robot(0,1.,0),Robot(1,1.,0)],
                  [Task(0,(0,1),1.,pred,1.,d) for pred,d in (((),100.),((0,),2.),((),100.))],
                  [Row(i,(0,1)) for i in range(3)])
    candidate=tuple(Row(k,(0,1)) for k in (0,2,2))
    out=order_check(p,initial_snapshot(p),candidate)
    assert out['fifo']['costs']==[0.,1.] and out['identifier']['costs']==[0.,0.]
    return out


def greedy(g,out,proposal):
    mu,z,_,_,scale=out
    free,site,busy=g.available.astype(float).copy(), g.pos.copy(), g.station[:,2].copy()
    jobs=sorted(g.pending.tolist(),key=lambda i:-float(mu[i]))
    rows=list(g.old)
    raw_different=slots=0
    examples=[]
    for j,i in enumerate(jobs):
        station=g.site[i]
        order=[]
        end=float(busy[station])
        for slot,role in enumerate(g.req[i]):
            available=[r for r,tag in enumerate(g.role) if tag==role and r not in order]
            def trip(r):
                return float(g.travel[r,site[r],station])
            def score(r):
                travel=trip(r)
                return (float(z[i,r])-float(scale[0])*max(0.,free[r]+travel-float(busy[station]))
                        -float(scale[1])*travel)
            a=max(available,key=lambda r:z[i,r])
            b=max(available,key=score)
            order.append(b)
            end=max(end,float(free[b])+trip(b))
            if a!=b:
                raw_different+=1
                examples.append([i,slot,a,b,float(z[i,a]),float(z[i,b]),float(score(a)),float(score(b))])
            slots+=1
        rows[i]=Row(16*j//len(jobs),tuple(order))
        end+=float(g.nominal[i])
        busy[station]=end
        free[order]=end
        site[order]=station
    assert tuple(rows)==proposal
    return dict(pending=len(jobs),role_slots=slots,different_first_choices=raw_different,
                final_rows=len(rows),adjusted_choice_examples=examples)


def test_release():
    from coguard_v2 import publication_core as core, jsa_suite
    import torch
    jsa_suite.environment()
    ctrl=core.controller("coguard2_g",32000)
    p,q=generate_instance(32000,"medium","balanced","multi_wave",held_out=True)
    output={}
    class Trace(Floor):
        def prepare(self):
            if self.tx["wave"]==2 and self.tx["retry"]==0:
                x=self.snapshot()
                output["last_prepare"]=dict(when=x.now,**order_check(p,x,self.tx["candidate"]))
            super().prepare()
    @torch.inference_mode()
    def probe(pub,s,tm):
        a=ctrl(pub,s,tm)
        if not output:
            g=core.build_repair_graph(pub,s,tm)
            output["first_decision"]=dict(when=s.now,**greedy(g,core.host_scores(ctrl.model([g])[0]),a[0]))
        return a
    f=Trace(p,initial_snapshot(p),q.actual_durations,q.waves,probe,Timing())
    f.run()
    assert output['last_prepare']['fifo']['admitted']
    assert not output['last_prepare']['identifier']['admitted']
    return output


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        os.environ["COGUARD_OUTPUT"]=tmp
        print(json.dumps(dict(tie=event_priority(),forecast=queue_example(),sample_32000=test_release()),
                         indent=2,sort_keys=True,allow_nan=False))
