"""Bounded transactions under synthetic random packet delay and loss."""
import hashlib
from collections import Counter, defaultdict
from coguard.simulator import Floor
from coguard.instances import EPS
from coguard.formal import changed_rows
from .lease_replay import replay

JMIN, JMAX, SKEW = .02, .45, .04  # Frozen P1 transport, in median-duration units.
PRIOR, EMA_GAIN = .05, 2 / 17  # EMA span 16 observed packets.
class Channel:
    """End-to-end sequence receipts or absence after the public delivery deadline."""
    def __init__(self):
        self.p = PRIOR
        self.sends = {}
        self.feedback = []
        self.count = 0

    def observe(self, now):
        matured = [(s[1] if s[1] is not None else s[0], key, s[1] is None)
                   for key,s in self.sends.items() if ((s[1] is not None and s[1] <= now) or (s[1] is None and s[0] <= now))]
        for at,key,loss in sorted(matured):
            assert at <= now
            self.p += EMA_GAIN*(float(loss)-self.p)
            self.count += 1
            self.feedback.append((at,key,loss,self.p))
            del self.sends[key]
        return self.p


def risk_lease(p_drop, k, tm, median):
    # Under the design prior, residual healthy delay X ~ Uniform(0,H) beyond
    # the nominal completion floor. Balanced pinball loss charges a truncated
    # healthy operation for (X-x)+ and a stranded lock for (x-X)+.
    floor = tm.w_wait + (tm.g*(1+(k-1)/2) if k else 0.)
    floor += tm.delta_phase/median + .5*(JMIN+JMAX) + 2*SKEW
    h = 3*JMAX  # ACQUIRE_ACK, PREPARE_ACK, COMMIT maximum cumulative jitter.
    healthy = (1-p_drop)**(k+3)  # selected ACKs and PREPARE_ACK/COMMIT/RELEASE.
    orphan_weight = tm.w_wait/(2*JMAX)
    quantile = healthy / (healthy + (1-healthy)*orphan_weight)
    return floor, floor + h*quantile


def lease_horizon(tm, median, k, length):
    """Observation to last possible end of a selected guard's live interval."""
    latest_lock = tm.g * (1 + (k-1)/2) if k else 0.
    return (tm.c + latest_lock + length + SKEW) * median


def unbounded_reference(directory, seed, topology, drop):
    """Retrieve a matched, previously observed unbounded-control trajectory summary."""
    import json
    from pathlib import Path
    from .instances_v2 import validate_seed
    validate_seed(seed,"mega_dev")
    if topology not in ("balanced","hub") or drop not in (0.,.05,.15,.25):
        raise ValueError("no matched unbounded control for this regime")
    path=Path(directory)/f"{seed}_{topology}_{drop}_naive_v1.json"
    data=path.read_bytes()
    record=json.loads(data)
    if (record["seed"],record["topology"],record["drop"],record["method"])!=(seed,topology,drop,"naive_v1"):
        raise ValueError("unmatched unbounded control")
    # Rebuild immutable rows before independently integrating the event history.
    import gzip
    from coguard.instances import Row
    from .instances_v2 import generate_instance
    trace=Path(directory).parents[1]/"traces"/"A"/(path.stem+".json.gz")
    compressed=trace.read_bytes()
    events=json.loads(gzip.decompress(compressed))["events"]
    for event in events:
        for name in ("old","candidate","rows","plan"):
            if name in event:
                event[name]=tuple(Row(row["priority"],tuple(row["team"])) for row in event[name])
        if "team" in event:
            event["team"]=tuple(event["team"])
    public,_=generate_instance(seed,"medium",topology)
    measured=replay(public,events,None,SKEW*public.median,record["censor_time"])
    deadlock=bool(measured["completed"]<len(public.tasks) and measured["open_guards"])
    for key in ("WT","RT_censored","completed","open_guards"):
        if measured[key]!=record[key]:
            raise ValueError(f"unbounded trace disagrees on {key}")
    if deadlock!=record["deadlock"]:
        raise ValueError("unbounded deadlock classification disagrees")
    return {**record,**measured,"deadlock":deadlock,"source":str(path),"source_sha256":hashlib.sha256(data).hexdigest(),
            "trace_sha256":hashlib.sha256(compressed).hexdigest()}


class BoundedWirelessFloor(Floor):
    """Single outstanding attempt. Delivery callbacks carry immutable (attempt, epoch) tokens."""
    def configure(self,seed,drop,length):
        if not 0 <= drop <= .25 or (length != "adaptive" and not (isinstance(length, (int,float)) and 0 < length < float("inf"))):
            raise ValueError("wireless trials require a bounded lease and loss in [0,.25]")
        self.seed,self.drop,self.length=seed,drop,length
        self.callbacks=defaultdict(list)
        self.holds={}
        self.skew=.04*self.p.median
        self.network=[]
        self.max_hold=0.
        self.censor=8*7*max(Counter(t.station for t in self.p.tasks).values())
        self.completed_attempts=[]
        self.truncated=False

    def u(self,*key):
        data=repr((self.seed,*key)).encode()
        return int.from_bytes(hashlib.blake2b(data,digest_size=8).digest(),"big")/2**64

    def call_at(self,t,fn,*args):
        self.callbacks[t].append((fn,args))
        self.push(t,"wake",None)

    def net(self,event,**kw):
        self.network.append(dict(t=self.now,event=event,**kw))
        self.emit(event,**kw)

    def token(self):
        return (self.tx["id"],self.tx["epoch"])

    def current(self,token):
        return self.tx is not None and self.token()==token

    def packet(self,kind,key,fn,*args):
        tx=self.tx
        token=self.token()
        common=(tx["wave"],tx["retry"],kind,key)
        dropped=self.u(*common,"drop")<self.drop
        delay=(.02+.43*self.u(*common,"jitter"))*self.p.median
        self.net("SEND",id=token[0],epoch=token[1],message=kind,key=key,drop=dropped,delay=delay)
        if not dropped:
            self.call_at(self.now+delay,self.deliver,token,kind,key,fn,args)

    def deliver(self,token,kind,key,fn,args):
        current=self.current(token)
        self.net("DELIVER",id=token[0],epoch=token[1],message=kind,key=key,current=current)
        if current:
            fn(*args)

    def install(self):
        tx=self.tx
        tx.update(ack=set(),required=set(),prepared=False,prepare_ack=False,outcome=None)
        self.emit("INSTALL",id=tx["id"])
        for rank,r in enumerate(tx["guards"]):
            self.call_at(self.now+tx["timing"].g*self.p.median*(1+rank/2),self.acquire_selected,self.token(),r)
        self.call_at(tx["prep"],self.maybe_prepare,self.token())

    def acquire(self,r,cat):
        tx=self.tx
        if r not in self.holds:
            expiry=self.now+self.length*self.p.median
            self.holds[r]=(self.now,expiry)
            self.call_at(expiry,self.expire,self.token(),r)
        acquired,expiry=self.holds[r]
        tx["required"].add(r)
        (self.selected if cat=="selected" else self.participant).add(r)
        offset=self.skew*(2*self.u("clock",r)-1)
        self.net("LOCK",id=tx["id"],epoch=tx["epoch"],r=r,category=cat,acquired=acquired,
                 expiry=expiry,local_expiry=expiry+offset,offset=offset)

    def acquire_selected(self,token,r):
        if self.current(token) and self.tx["outcome"] is None:
            self.acquire(r,"selected")
            self.packet("ACQUIRE_ACK",r,self.on_acquire_ack,r)

    def on_acquire_ack(self,r):
        if self.tx["outcome"] is None and r in self.holds:
            self.tx["ack"].add(r)
            self.maybe_prepare(self.token())

    def maybe_prepare(self,token):
        if not self.current(token):
            return
        tx=self.tx
        if tx["outcome"] is not None or tx["prepared"] or self.now+EPS<tx["prep"] or tx["ack"]!=set(tx["guards"]):
            return
        rows,ok=self.validate()
        tx["prepared"]=True
        tx["prepared_rows"]=rows
        self.net("PREPARED",id=tx["id"],positive=ok,rows=rows)
        if not ok:
            self.end(False,"validator")
            return
        touched={r for i in changed_rows(self.plan,rows) for row in (self.plan[i],rows[i]) for r in self.p.resources(i,row)}
        for r in sorted(touched):
            self.acquire(r,"participant")
        self.packet("PREPARE_ACK",-1,self.on_prepare_ack)

    def on_prepare_ack(self):
        if self.tx["outcome"] is None and self.tx["prepared"]:
            self.tx["prepare_ack"]=True
            self.packet("COMMIT",-1,self.publish)

    def publish(self):
        tx=self.tx
        if tx["outcome"] is not None:
            return
        covered=tx["required"]<=self.holds.keys() and tx["ack"]==set(tx["guards"]) and tx["prepare_ack"]
        in_time=all(self.now<self.holds[r][1]-self.skew for r in tx["required"] if r in self.holds)
        rows,ok=self.validate()
        if not (covered and in_time and ok and self.epoch==tx["epoch"] and rows==tx["prepared_rows"]):
            self.end(False,"commit_check")
            return
        self.epoch+=1
        self.emit("COMMIT",id=tx["id"],epoch=self.epoch,plan=rows)
        self.reserved.clear()
        self.plan=rows
        self.order=sorted(self.pending,key=lambda i:(rows[i].priority,i))
        self._resource_cache()
        self.end(True,"published")

    def unlock(self,r,why):
        started,expiry=self.holds.pop(r)
        self.max_hold=max(self.max_hold,self.now-started)
        self.selected.discard(r)
        self.participant.discard(r)
        self.net("UNLOCK",id=self.tx["id"],epoch=self.tx["epoch"],r=r,why=why,expiry=expiry)

    def expire(self,token,r):
        if not self.current(token) or r not in self.holds:
            return
        self.unlock(r,"expiry")
        if self.tx["outcome"] is None:
            self.end(False,"lease_expired",send_release=False)
        else:
            self.finish_if_clear()

    def release(self):
        for r in sorted(self.holds):
            self.unlock(r,"release")
        self.finish_if_clear()

    def end(self,success,reason,send_release=True):
        tx=self.tx
        if tx["outcome"] is not None:
            return
        tx["outcome"]=success
        self.net("TERMINAL",id=tx["id"],epoch=tx["epoch"],success=success,reason=reason)
        self.completed_attempts.append((tx["wave"],tx["retry"],success,reason))
        if self.holds and send_release:
            self.packet("RELEASE",-1,self.release)
        self.finish_if_clear()

    def finish_if_clear(self):
        if self.holds or self.tx["outcome"] is None:
            return
        tx=self.tx
        if not tx["outcome"] and tx["retry"]<tx["timing"].max_retries:
            self.waiting.appendleft((tx["wave"],tx["retry"]+1))
        self.tx=None

    def dispatch(self):
        while self.now in self.callbacks:
            for fn,args in self.callbacks.pop(self.now):
                fn(*args)
        super().dispatch()
        # A completed callback may have made a retry/wave runnable at this same cut.
        if self.waiting and self.tx is None:
            self.push(self.now,"wake",None)


class ChannelFloor(BoundedWirelessFloor):
    def arm_channel(self,seed,drop,length,channel):
        self.configure(seed,drop,length)
        self.channel,self.design = channel,length
        self.admissions = []
        self.bound_counts = Counter()
        self.watch = None

    def net(self,event,**fields):
        if event in ("SEND","DELIVER"):
            token = fields["id"],fields["epoch"],fields["message"],fields["key"]
            if event=="SEND":
                self.channel.sends[token] = [self.now+JMAX*self.p.median,None]
            else:
                self.channel.sends[token][1] = self.now
        return super().net(event,**fields)

    def begin(self,plan,mode,guards,timing,*args,**kwargs):
        pd = self.channel.observe(self.now)
        floor,length = risk_lease(pd,len(guards),timing,self.p.median)
        self.length = length if self.design=="adaptive" else self.design
        self.admissions.append(dict(at=self.now,p=pd,k=len(guards),floor=floor,lease=self.length,
                                    observations=self.channel.count))
        return super().begin(plan,mode,guards,timing,*args,**kwargs)

    def emit(self,kind,**fields):
        if kind=="OBSERVE":
            fields.update(lease=self.length,p_est=self.channel.p)
        if getattr(self,"audit_bounds",False):
            if kind=="OBSERVE":
                if hasattr(self,"traffic"):
                    from .coupled_motion import certified_bounds
                    bounds=certified_bounds(self)
                else:
                    from coguard.formal import compute_active_race_set
                    _,bounds=compute_active_race_set(self.p,self.snapshot(),None,0.)
                stop=fields["inst"]-fields["timing"].c*self.p.median+lease_horizon(
                    fields["timing"],self.p.median,len(fields["guards"]),self.length)
                target={i for i in fields["changes"] if bounds[i]<=stop+EPS}
                self.watch=dict(bounds=bounds,epoch=self.epoch,changes=set(fields["changes"]),
                                edges=[self.resources[i] for i in target],live=True,covered=False)
            elif self.watch and kind=="LOCK" and fields["category"]=="selected":
                edges=self.watch["edges"]
                covered=bool(edges) and all(not self.selected.isdisjoint(edge) for edge in edges)
                self.bound_counts["covered_intervals"]+=covered and not self.watch["covered"]
                self.watch["covered"]=covered
            elif self.watch and kind in ("PREPARED","TERMINAL"):
                self.watch["live"]=False
            elif self.watch and kind=="START" and self.epoch==self.watch["epoch"]:
                i=fields["task"]
                if i in self.watch["bounds"]:
                    self.bound_counts["start_checks"]+=1
                    self.bound_counts["lower_violations"]+=self.now+1e-8<self.watch["bounds"][i]
                if self.watch["live"] and self.watch["covered"] and i in self.watch["changes"]:
                    self.bound_counts["covered_start_violations"]+=1
        return super().emit(kind,**fields)


def run_floor(f, q):
    try:
        f.run()
    except RuntimeError as exc:
        if str(exc)!="executor stalled" or f.design is not None or f.queue or f.callbacks or f.tx is None:
            raise
        f.truncated=True
    cutoff = max(f.now,f.censor) if f.truncated else f.now
    m = replay(f.p,f.events, f.design, f.skew,cutoff)
    failed = {w for w,_,ok,_ in f.completed_attempts if not ok}
    if f.truncated and f.tx["outcome"] is None:
        failed.add(f.tx["wave"])
    saved = {w for w,_,ok,_ in f.completed_attempts if ok}
    retried = {w for w,r,ok,_ in f.completed_attempts if r and ok}
    reason = Counter(reason for _,_,ok,reason in f.completed_attempts if not ok)
    sends = [e for e in f.network if e["event"]=="SEND"]
    m.update(deadlock=bool(f.truncated and f.pending and f.holds),hang=f.truncated,
             waves=len(q.waves),commit_waves=len(saved),failed_waves=len(failed),recovered_waves=len(retried),
             admissions=f.admissions,packets=len(sends),dropped=sum(e["drop"] for e in sends),
             reasons=dict(reason),censor_time=cutoff,terminal_time=f.now,
             loss_by_message=dict(Counter(e["message"] for e in sends if e["drop"])),
             expired_holds=sum(e["event"]=="UNLOCK" and e["why"]=="expiry" for e in f.events))
    return m


