"""Post hoc checks on the original 3A inputs. See the accompanying README.md.
Use a built, disposable copy of the CPU release as the working directory.
Print a JSON summary. If specified, create a new CSV and never replace it.
"""
import csv
import json
import os
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not __debug__:
    raise SystemExit("Run with assertions enabled.")
root = Path.cwd()
sys.path.insert(0, str(root/"code"))
os.environ.update(COGUARD_TRAINING=str(root/"checkpoints"), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                  CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
from coguard.forecast import forecast
from coguard.instances import EPS
from coguard.simulator import Floor

KEY = ("seed","size","topology")
METRICS = ("WT","urgent_on_time_rate","RT_total","RT_selected","RT_participant","commit_rate","attempts")
LABELS = ("G","staged","immediate")


def check_frozen(row,frozen):
    assert set(row)==set(frozen)
    for k,v in row.items():
        if k not in {"seconds","mean_decision_ms","decision_ms"}:
            assert (v==json.loads(frozen[k]) if isinstance(v,(list,dict))
                    else ("" if v is None else str(v))==frozen[k]),(k,v,frozen[k])


def replay():
    # The release reads its output directory while importing the suite.
    # __main__ creates a private directory before entering this function.
    from coguard_v2 import publication_core as core, jsa_suite as suite
    suite.environment()
    def key(r):
        return (r["method"],int(r["seed"]),r["size"],r["topology"])
    with (root/"data/exp3_ablation_episodes.csv").open(newline="") as f:
        base = {key(r):r for r in csv.DictReader(f) if r["method"] in {"coguard2_g","no_reconcile"}}
    assert len(base)==400
    original=core.controller
    validation=Floor.validate
    details=Counter()
    rows=[]

    def override(method, seed, *args,**kwargs):
        assert method=="coguard2_g"
        policy=original(method,seed,*args,**kwargs)
        def run(p,snapshot,timing):
            action=policy(p,snapshot,timing)
            plan,mode,guards,tm=action
            if not initial:
                initial.append((snapshot,plan,tm))
            if branch=="G" or mode=="none":
                return action
            assert mode in {"selective","optimistic"} and plan != snapshot.plan
            return (plan,"optimistic" if branch=="staged" else "atomic",(),tm)
        return run

    def strict_gain(self):
        result,ok=validation(self)
        assert not self.tx["reconcile"]
        details["strict_cuts"]+=1
        if ok:
            snap=self.snapshot()
            assert result==self.tx["candidate"] and result!=self.plan
            delta=forecast(self.p,snap,result).wt-forecast(self.p,snap,self.plan).wt
            details["positive_strict_cuts"]+=1
            details["changed_with_cost_test"]+=int(delta>EPS)
        return result,ok

    for case in suite.core_cases():
        if case.exp!="exp3_ablation":
            continue
        if case.method=="no_reconcile":
            with patch.object(Floor,"validate",strict_gain):
                row=json.loads(suite.episode(case)[2])
            check_frozen(row,base.pop(key(row)))
            details["matched_strict_episodes"]+=1
            continue
        if case.method!="coguard2_g":
            continue
        first=None
        for branch in LABELS:
            initial=[]
            with patch.object(core,"controller",override):
                row=json.loads(suite.episode(case)[2])
            assert row["audit_pass"] and not row["invalid_commits"] and len(initial)==1
            if branch=="G":
                check_frozen(row,base.pop(key(row)))
                first,=initial
                details["matched_G_episodes"]+=1
            else:
                assert initial[0]==first
                assert row["RT_selected"]==0
                if branch=="immediate":
                    assert row["RT_total"]==row["RT_participant"]==0
                else:
                    assert row["RT_total"]==row["RT_participant"]
                details["matched_first_calls"]+=1
            row["attempts"]=row["commits"]+row["aborts"]
            assert row["commit_rate"]==row["commits"]/row["attempts"]
            count=row["urgent_count"]
            row["on_time"]=round(row["urgent_on_time_rate"]*count)
            assert count>0 and row["urgent_on_time_rate"]==row["on_time"]/count
            rows.append(dict(branch=branch,**{k:row[k] for k in KEY+METRICS+("commits","aborts","urgent_count","on_time")}))
    assert len(rows)==600 and not base
    return rows,details


def summarize(rows):
    roster={b:{tuple(r[k] for k in KEY):r for r in rows if r["branch"]==b} for b in LABELS}
    ids=sorted(roster["G"])
    assert all(sorted(roster[b])==ids for b in LABELS)
    assert len(ids)==200 and sorted(set(i[0] for i in ids))==list(range(32000,32050))
    assert {i[1:] for i in ids}==set((x,y) for x in ("medium","large") for y in ("hub","balanced"))
    def get(row,metric):
        if metric=="urgent_on_time_rate":
            return Fraction(row["on_time"],row["urgent_count"])
        if metric=="commit_rate":
            return Fraction(row["commits"],row["attempts"])
        return row[metric]
    indices=np.random.default_rng(20261210).integers(0,50,size=(10000,50))
    result={}
    for b in LABELS[1:]:
        stats={}
        for field in METRICS:
            left=[get(roster["G"][i],field) for i in ids]
            right=[get(roster[b][i],field) for i in ids]
            seedblock=defaultdict(list)
            cells=defaultdict(list)
            for k,a,c in zip(ids,left,right):
                seedblock[k[0]].append(a-c)
                cells["_".join(k[1:])].append(a-c)
            assert set(map(len,seedblock.values()))=={4}
            diff=np.array([float(sum(v)/4) for _,v in sorted(seedblock.items())])
            lo,hi=np.percentile(diff[indices].mean(1),[2.5,97.5])
            stats[field]=dict(G=float(sum(left)/200),control=float(sum(right)/200),G_minus_control=float(diff.mean()),
                              pointwise95=[float(lo),float(hi)],
                              negative_equal_positive=[int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())],
                              by_layout_and_size={k:float(sum(v)/50) for k,v in sorted(cells.items())})
        result[b]=stats
    return result


if __name__=="__main__":
    with TemporaryDirectory() as scratch:
        os.environ["COGUARD_OUTPUT"]=scratch
        rows,checks=replay()
    result=dict(verification=checks, paired=summarize(rows))
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open("x",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    print(json.dumps(result,indent=2,allow_nan=False))
