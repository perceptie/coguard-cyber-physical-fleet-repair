"""Run with python -B /path/to/event_cuts.py at the root of the replication release.
Inspect one saved trace and two small examples on the released executors.
No trace, policy or data file is changed. These are not performance trials.
"""
import json
import sys
from pathlib import Path
if not __debug__:
    raise RuntimeError("Enable assertions")
root = Path.cwd()
sys.path[:0] = [str(root / "code"), str(root / "supplementary")]
from executor_examples import instance, unit, late
from coguard.instances import Row, Timing
from coguard.simulator import Floor
from coguard_v2.indexed_floor import IndexedFloor
from coguard_v2.lease_channel import BoundedWirelessFloor

events = json.loads((root/"data/case_study/medium_hub_36005_coguard2_full.json").read_text())["events"]
group = events[239:247]
assert len({e["t"] for e in group}) == 1
assert [e["event"] for e in group] == ["UNLOCK"]*4 + ["START","DISPATCH","DECISION","OBSERVE"]
assert (group[4]["task"], group[5]["task"]) == (13, 16)
assert all((e["wave"],e["retry"]) == (1,1) for e in group[6:])
print("Saved Hub trace", group[0]['t'], "events 239-246:", [e["event"] for e in group])

tasks = [unit(0,1,12), unit(1,1,12,(0,)), unit(1,5,12)]
model, start = instance(tasks, [2,1,3], 0)
for executor in (Floor, IndexedFloor):
    f = executor(model, start, [1.,1.,5.])
    f.run()
    assert tuple(f.starts) == (0.,5.,0.)
    print(executor.__name__, "no rescan in an ongoing dispatch pass:", f.starts)

# The two protocols free the same station at 0.75 for different reasons.
# This tests observation order only, not the relative merits of either policy.
model, start = instance([unit(0,1,1),unit(0,2,3)], [1,2], 0)
prop = (Row(2,(0,)),Row(1,(0,)))
station = len(model.robots)
for executor in (Floor, BoundedWirelessFloor):
    received = []
    def hook(model,x,timing):
        received.append(x)
        return x.plan, "none", (), timing
    timing = Timing(c=0.,g=0.,w_wait=0. if executor is Floor else 1.,
                    delta_phase=.75, max_retries=1)
    f = executor(model, start, [1.,2.], hook=hook, timing=timing)
    if executor is BoundedWirelessFloor:
        for seed in range(100):
            f.configure(seed,.25,.5)
            if f.u(0,0,"ACQUIRE_ACK",station,"drop") < .25:
                break
        print("Wireless case: first seed with selected acknowledgment loss", seed)
    f.begin(prop,"selective",(station,),timing)
    f.run()
    assert f.starts == [.75,1.75] and len(received)==1
    obs, = received
    assert obs.now == .75
    if executor is Floor:
        assert tuple(obs.starts) == (None,None) and obs.reservations == (0,)
        assert any(e['event']=='NEGATIVE_ACK' and e['t']==.75 for e in f.events)
    else:
        assert tuple(obs.starts) == (.75,None) and obs.reservations == (1,)
        assert any(e['event']=='UNLOCK' and e['why']=='expiry' and e['t']==.75 for e in f.network)
    print(executor.__name__, "retry observes", obs.now, obs.starts, obs.reservations)
for delta in (.5,1.,4.):
    for n in (1,3,12):
        late(n,delta)
print("Late-guard construction with phase interval Delta/4 verified for 3 x 3 inputs.")

# At positive prepare, job 0 is edited from robot 0 to 1. Job 1 at another
# station could start immediately with robot 1. Compare only the next
# dispatch cut. The station-only arm is a hypothetical, weaker contract.
class AfterPass(Exception):
    pass

class Probe(Floor):
    def dispatch(self):
        assert self.now==0 and self.tx is not None
        assert self.participant=={0,1,2}
        if self.station_only:
            self.participant.intersection_update({2})
        super().dispatch()
        raise AfterPass()

model, start = instance([unit(0,1,100),unit(1,5,100)], [1,2], 0)
change = (Row(1,(1,)), start.plan[1])
for weak in (False, True):
    f = Probe(model,start,[1.,5.])
    f.station_only = weak
    timing = Timing(c=0.,g=0.,w_wait=0.,delta_phase=.5)
    f.begin(change,"optimistic",(),timing)
    try:
        f.run()
    except AfterPass:
        assert f.starts[0] is None and f.starts[1] == (0. if weak else None)
        print("First dispatch after prepare:", "station only" if weak else "old and new resources", f.starts)
    else:
        raise AssertionError("Dispatch not observed")
