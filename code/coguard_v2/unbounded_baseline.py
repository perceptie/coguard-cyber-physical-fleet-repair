"""Unbounded-hold unreliable wireless floor baseline for lease ablation comparisons."""
from collections import Counter, defaultdict
import hashlib

from coguard.formal import changed_rows
from coguard.instances import EPS
from coguard.simulator import Floor


class UnreliableFloor(Floor):
    """Single outstanding attempt. Delivery callbacks carry immutable (attempt, epoch) tokens."""
    def configure(self,seed,drop,length):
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
            expiry=self.now+self.length*self.p.median if self.length is not None else None
            self.holds[r]=(self.now,expiry)
            if expiry is not None:
                self.call_at(expiry,self.expire,self.token(),r)
        acquired,expiry=self.holds[r]
        tx["required"].add(r)
        (self.selected if cat=="selected" else self.participant).add(r)
        offset=self.skew*(2*self.u("clock",r)-1)
        self.net("LOCK",id=tx["id"],epoch=tx["epoch"],r=r,category=cat,acquired=acquired,
                 expiry=expiry,local_expiry=None if expiry is None else expiry+offset,offset=offset)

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
        in_time=self.length is None or all(self.now<self.holds[r][1]-self.skew for r in tx["required"] if r in self.holds)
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
