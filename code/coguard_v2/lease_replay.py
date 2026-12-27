"""P1 independent transaction replay extended for per-attempt leases and routed ETAs."""
from collections import Counter
from coguard.forecast import forecast
from coguard.formal import changed_rows
from coguard.instances import EPS, valid_plan

def replay(p,events,length,skew,cutoff):
    """Reconstruct physical state and check token-specific delivery, lease and publication predicates."""
    from coguard.instances import Snapshot
    n=len(p.tasks)
    plan=p.initial_plan
    starts=[None]*n
    finishes=[None]*n
    pos=[r.home for r in p.robots]
    legs=[None]*len(pos)
    reserved=set()
    busy={}
    holds={}
    txs={}
    deliveries=Counter()
    sent={}
    epoch=0
    last=0.
    weights=[t.weight for t in p.tasks]
    deadlines=[t.deadline for t in p.tasks]
    outages=[0.]*len(pos)
    rt=0.
    for e in events:
        t,k=e["t"],e["event"]
        assert t>=last-EPS
        last=t
        aid=e.get("id")
        if k=="WAVE":
            for i in e["urgent"]:
                if starts[i] is None:
                    weights[i]=12.
                    deadlines[i]=min(deadlines[i],t+e["due_after"])
            for r,d in e["outages"]:
                outages[r]=max(outages[r],t+d)
        elif k=="OBSERVE":
            assert not holds and e["epoch"]==epoch and e["old"]==plan and valid_plan(p,e["candidate"])
            txs[aid]=dict(obs=e,required=set(),selected=set())
        elif k=="DISPATCH":
            i=e["task"]
            resources=set(p.resources(i,plan[i]))
            assert i not in reserved and starts[i] is None and all(starts[j] is not None for j in p.tasks[i].pred)
            assert all(resources.isdisjoint(p.resources(j,plan[j])) for j in reserved)
            assert e["epoch"]==epoch and e["team"]==plan[i].team
            reserved.add(i)
        elif k=="DEPART":
            r,i=e["robot"],e["task"]
            assert i in reserved and r in plan[i].team and legs[r] is None and pos[r]==e["origin"]
            assert r not in busy and outages[r]<=t+EPS and e["dest"]==p.tasks[i].station
            eta=e.get("eta",t+p.travel(r,pos[r],e["dest"]))
            assert eta+EPS>=t+p.travel(r,pos[r],e["dest"])
            legs[r]=(e["dest"],eta)
        elif k=="REDIRECT":
            r,i=e["robot"],e["task"]
            assert i in reserved and r in plan[i].team and weights[i]>=10 and r not in busy
            assert legs[r] is not None and legs[r][0]==e["origin_dest"] and e["eta"]>t
            assert e["dest"]==p.tasks[i].station
            legs[r]=(e["dest"],e["eta"])
        elif k=="ARRIVE":
            r=e["robot"]
            dest,end=legs[r]
            assert dest==e["dest"] and abs(end-t)<1e-7
            pos[r],legs[r]=dest,None
        elif k=="START":
            i=e["task"]
            edge=p.resources(i,plan[i])
            assert i in reserved and e["team"]==plan[i].team and starts[i] is None and e["epoch"]==epoch
            assert all(finishes[j] is not None for j in p.tasks[i].pred),"precedence violation"
            assert all(r not in holds for r in edge),"guard bypass"
            assert all(r not in busy for r in edge),"occupancy overlap"
            assert all(pos[r]==e["station"] and legs[r] is None and outages[r]<=t+EPS for r in e["team"])
            reserved.remove(i)
            starts[i]=t
            busy.update((r,i) for r in edge)
        elif k=="FINISH":
            i=e["task"]
            assert starts[i] is not None and finishes[i] is None
            finishes[i]=t
            for r in p.resources(i,plan[i]):
                assert busy.pop(r)==i
        elif k=="SEND":
            token=(aid,e["epoch"],e["message"],e["key"])
            assert txs[aid]["obs"]["epoch"]==e["epoch"] and token not in sent
            sent[token]=(t,e["drop"],e["delay"])
        elif k=="DELIVER":
            token=(aid,e["epoch"],e["message"],e["key"])
            start,drop,delay=sent[token]
            assert not drop and abs(t-start-delay)<1e-7
            deliveries[token]+=1
            assert deliveries[token]==1
        elif k=="LOCK":
            r=e["r"]
            tx=txs[aid]
            assert e["epoch"]==tx["obs"]["epoch"] and not tx.get("closed")
            if e["category"]=="selected":
                assert r in tx["obs"]["guards"]
                tx["selected"].add(r)
            else:
                assert r in tx["participants"]
            if r in holds:
                assert holds[r]==(aid,e["acquired"],e["expiry"])
            else:
                assert e["acquired"]==t
                holds[r]=(aid,t,e["expiry"])
            if length is not None:
                duration=tx["obs"]["lease"]
                assert duration>0 and (length=="adaptive" or duration==length)
                assert abs(e["expiry"]-e["acquired"]-duration*p.median)<1e-7
                assert abs(e["local_expiry"]-e["expiry"])<=skew+EPS
            tx["required"].add(r)
        elif k in ("PREPARED","COMMIT"):
            tx=txs[aid]
            ob=tx["obs"]
            assert epoch==ob["epoch"] and plan==ob["old"] and not tx.get("closed")
            assert set(ob["guards"])==tx["selected"]
            assert all(deliveries[aid,epoch,"ACQUIRE_ACK",r] and holds[r][0]==aid for r in ob["guards"])
            snap=Snapshot(t,epoch,plan,tuple(starts),tuple(finishes),tuple(pos),tuple(legs),tuple(sorted(reserved)),
                          tuple(outages),tuple(weights),tuple(deadlines))
            rows=tuple(old if s is not None else cand for old,s,cand in zip(plan,starts,ob["candidate"]))
            good=rows!=plan and valid_plan(p,rows) and forecast(p,snap,rows).wt<=forecast(p,snap,plan).wt+EPS
            if k=="PREPARED":
                assert e["positive"]==good and e["rows"]==(rows if good else plan)
                tx["prepared"]=rows if good else None
                tx["participants"]={r for i in changed_rows(plan,rows) for row in (rows[i],plan[i]) for r in p.resources(i,row)} if good else set()
            else:
                assert good and rows==e["plan"]==tx["prepared"] and epoch+1==e["epoch"]
                assert deliveries[aid,epoch,"PREPARE_ACK",-1] and deliveries[aid,epoch,"COMMIT",-1]
                assert tx["required"]==tx["participants"]|set(ob["guards"])
                assert all(r in holds and holds[r][0]==aid for r in tx["required"])
                assert length is None or all(t<holds[r][2]-skew for r in tx["required"])
                epoch+=1
                plan=rows
                reserved.clear()
        elif k=="TERMINAL":
            assert not txs[aid].get("closed")
            txs[aid]["closed"]=True
        elif k=="UNLOCK":
            owner,a,b=holds.pop(e["r"])
            assert owner==aid
            if e["why"]=="expiry":
                assert length is not None and abs(b-t)<1e-7
            else:
                assert deliveries[aid,txs[aid]["obs"]["epoch"],"RELEASE",-1]
            rt+=t-a
    if length is not None:
        assert not holds and all(f is not None for f in finishes) and not busy
    rt+=sum(cutoff-a for _,a,_ in holds.values())
    wt=sum(w*max(0.,f-d) for w,f,d in zip(weights,finishes,deadlines)) if all(f is not None for f in finishes) else None
    # Time-censored WT lower bound, useful even for an indefinitely hung incomplete fleet.
    lower=sum(w*max(0.,(f if f is not None else cutoff)-d) for w,f,d in zip(weights,finishes,deadlines))
    urgent=[i for i,w in enumerate(weights) if w>=10]
    urgent_ok=sum(finishes[i] is not None and finishes[i]<=deadlines[i]+EPS for i in urgent)
    return dict(urgent_total=len(urgent),urgent_on_time=urgent_ok,
                urgent_on_time_rate=urgent_ok/len(urgent) if urgent and wt is not None else None,WT=wt,WT_censored_lower=lower,RT_total=None if holds else rt,RT_censored=rt,
                completed=sum(f is not None for f in finishes),audit_pass=True,occupancy_overlaps=0,
                precedence_violations=0,guard_bypasses=0,invalid_commits=0,open_guards=len(holds),
                commits=epoch)

