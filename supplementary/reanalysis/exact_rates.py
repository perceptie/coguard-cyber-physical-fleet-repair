"""Reconstruct ties in bounded count-based endpoints without changing the frozen files.
Run with the public replication package as working directory (Python and NumPy).
An optional argument is a new file for the full set of rate comparisons.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import csv
import gzip
import json
import sys

if not __debug__:
    sys.exit("Run without -O.")
sys.path.insert(0,str(Path.cwd()/"supplementary"))
import check_contrasts as cc
import numpy as np

metrics=set(cc.RATIO)|{"commit_rate","urgent_on_time_rate"}
numeric={"c","w_wait","drop","clock","target_rho","burst_length","skew"}


def exact(row, metric):
    if metric in row.get("_exact",{}):
        return row["_exact"][metric]
    value=cc.value(row,metric)
    if value is None:
        return None
    if metric in cc.RATIO:
        u,v=cc.RATIO[metric]
        num,den=int(row[u]),int(row[v])
    elif metric=="commit_rate":
        num=int(row["commits"])
        den=num+int(row["aborts"])
    elif metric=="urgent_on_time_rate":
        if "urgent_total" in row:
            num,den=int(row["urgent_on_time"]),int(row["urgent_total"])
        else:
            den=int(row["urgent_count"])
            num=round(den*value)
    else:
        raise KeyError(metric)
    assert den>0 and 0<=num<=den and num/den==value,(metric,num,den,value)
    return F(num,den)


@lru_cache(None)
def sign_probability(ranks, limit):
    # Integer rank-sum distribution. Denominator includes every sign pattern.
    if not ranks:
        return F(1)
    cnt=[1]+[0]*limit
    for r in ranks:
        for s in range(limit,r-1,-1):
            cnt[s]+=cnt[s-r]
    return min(F(1),F(2*sum(cnt),1<<len(ranks)))


def test(diff):
    freqs=Counter(abs(d) for d in diff)
    seen=0
    weights={}
    for mag,n in sorted(freqs.items()):
        weights[mag]=2*seen+n+1
        seen+=n
    pos=sum(weights[d] for d in diff if d>0)
    neg=sum(weights[-d] for d in diff if d<0)
    return sign_probability(tuple(sorted(weights[abs(d)] for d in diff if d)), min(pos,neg))


def one_group(exp,contrast,tests):
    axes=tuple(next(t["scope"] for t in tests if isinstance(t["scope"],dict)))
    def cell(r):
        return tuple(float(r[k]) if k in numeric else r[k] for k in axes)
    rows=cc.read(exp+"_episodes")
    selected={t["metric"] for t in tests}
    if exp=="exp3_multiseed":
        runs=defaultdict(list)
        for r in rows:
            if r["method"].startswith("rl_seed"):
                runs[(r["seed"],cell(r),r["method"][-1])].append(r)
        for (_,_,letter),batch in runs.items():
            assert len(batch)==3
            values={}
            for metric in selected:
                vals=[exact(r,metric) for r in batch]
                values[metric]=None if None in vals else sum(vals)/3
            rows.append(dict(batch[0],method="rl_mean3_"+letter,_exact=values))
    cells=defaultdict(dict)
    for label,row in cc.levels(rows,contrast):
        key=(int(row["seed"]),cell(row))
        for scope in ("pooled",key[1]):
            data=cells[scope,label]
            assert key not in data
            data[key]=row
    for t in tests:
        name=t["metric"]
        scope=t["scope"] if not isinstance(t["scope"],dict) else cell(t["scope"])
        a,b=cells[scope,t["lhs"]],cells[scope,t["rhs"]]
        pairs=sorted(a.keys() & b.keys())
        assert len(pairs)==t["matched_instances"]
        dif=defaultdict(list)
        for key in pairs:
            l,r=exact(a[key],name),exact(b[key],name)
            if l is not None and r is not None:
                dif[key[0]].append(l-r)
        assert sum(map(len,dif.values()))==t["finite_instances"] and len(dif)==t["seed_blocks"]
        if not dif:
            assert t["p_pratt"] is None
            t["exact_p"]=t["exact_holm"]=None
            continue
        blocks=[sum(d)/len(d) for _,d in sorted(dif.items())]
        assert cc.close(float(sum(blocks)/len(blocks)),t["paired_difference"])
        t["exact_p"]=test(blocks)
        assert float(t["exact_p"])==cc.pratt(blocks)
        t["zero_blocks"]=blocks.count(0)


def run(csv_path=None):
    with gzip.open(cc.DATA/"statistical_tests.json.gz") as f:
        tests=json.load(f)["comparisons"]
    groups=defaultdict(list)
    family=defaultdict(list)
    for i,t in enumerate(tests):
        if t["metric"] in metrics:
            t["index"]=i
            groups[t["experiment"],t["contrast"]].append(t)
            if t["p_pratt"] is not None:
                family[t["experiment"],t["metric"]].append(t)
    for (exp,contrast),group in groups.items():
        one_group(exp,contrast,group)
    report={}
    for (exp,met),items in family.items():
        top=F(0)
        counts=Counter(valid=len(items),p_changed=0,holm_changed=0,crossed=0)
        for i,t in enumerate(sorted(items,key=lambda t:t["exact_p"])):
            assert t["holm_family_size"]==len(items)
            top=min(F(1),max(top,t["exact_p"]*(len(items)-i)))
            t["exact_holm"]=top
            counts["p_changed"]+=int(float(t["exact_p"])!=t["p_pratt"])
            counts["holm_changed"]+=int(float(top)!=t["holm_p"])
            counts["crossed"]+=int((top<=F(1,20))!=(t["holm_p"]<=.05))
        report[exp+" "+met]=dict(counts)
    records=[]
    for t in tests:
        if t["metric"] not in metrics: continue
        rec={k:t[k] for k in ("index","experiment","contrast","scope","metric","lhs","rhs","seed_blocks","p_pratt","holm_p")}
        rec["scope"]=json.dumps(rec["scope"],sort_keys=True)
        rec["zero_blocks"]=t.get("zero_blocks")
        for key in ("exact_p","exact_holm"):
            rec[key]=float(t[key]) if t[key] is not None else None
        rec["crosses_0.05"]=int(rec["exact_holm"] is not None and
                                 (t["exact_holm"]<=F(1,20)) != (t["holm_p"]<=0.05))
        records.append(rec)
    assert len(records)==sum(map(len,groups.values()))
    if csv_path:
        with Path(csv_path).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    total=sum((Counter(v) for v in report.values()),Counter())
    print(json.dumps(dict(comparisons=len(records),families=len(family),total=total,detail=report,
                          crossings=[r for r in records if r["crosses_0.05"]]),indent=2))


if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else None)
