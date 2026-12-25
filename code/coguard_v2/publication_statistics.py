"""Seed-block percentile bootstrap and exact conditional Pratt signed-rank tests."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import numpy as np

DRAW_SEED=20261201
METRICS={
    "logical":("WT","urgent_on_time_rate","RT_total","commit_rate"),
    "exp4_wireless_lease":("WT","WT_censored_lower","RT_total","RT_censored","wave_commit_fraction",
                           "recovery_fraction","deadlock","hang","urgent_on_time_rate"),
    "exp5_mega_scaling":("WT","urgent_on_time_rate","RT_total","commit_rate","pending_fraction","urgent_fraction"),
    "exp6_live_clock":("WT","urgent_on_time_rate","decision_ms","obs_to_install_ms","ipc_overhead_ms",
                       "executor_lag_ms","decision_ms_p95","obs_to_install_ms_p95","ipc_overhead_ms_p95","executor_lag_ms_p95",
                       "certified_bursts","certified_races"),
    "exp7_coupled_narrow_aisle":("WT","WT_censored_lower","urgent_on_time_rate","RT_total","RT_censored","deadlock","traffic_deadlocks",
                                "wave_commit_fraction","recovery_fraction","redirects","wait_steps","yield_detour_steps",
                                "fixed_obstacle","vertex","edge_swap","outage_lower_violations"),
    "exp5_runtime":("decision_ms","total_ms","extract_ms","gpu_encode_ms","decode_ms","global_reconcile_ms"),
}
HIGH={"urgent_on_time_rate","commit_rate","wave_commit_fraction","recovery_fraction","pending_fraction",
      "urgent_fraction","certified_bursts","redirects"}
AXES=("size","topology","disturbance","c","w_wait","tail","drop","clock")

def ratio(a,b):
    return a/b if b else None

def extract(row,metric):
    if metric=="wave_commit_fraction":
        return ratio(row.get("commit_waves",0),row.get("waves",0))
    if metric=="recovery_fraction":
        return ratio(row.get("recovered_waves",0),row.get("failed_waves",0))
    if metric in ("urgent_fraction","pending_fraction"):
        a,b=("urgent_included","urgent") if metric=="urgent_fraction" else ("included","pending")
        return ratio(row.get(a,0),row.get(b,0))
    if metric.endswith("_p95"):
        value=row.get(metric[:-4],[])
        return float(np.percentile(value,95)) if len(value) else None
    value=row.get(metric)
    if isinstance(value,list):
        return float(np.median(value)) if value else None
    return float(value) if value is not None else None

@lru_cache(maxsize=64)
def block_weights(n):
    rng=np.random.default_rng(DRAW_SEED)
    indices=rng.integers(0,n,(10000,n))
    hist=np.zeros((10000,n),dtype=np.int16)
    np.add.at(hist,(np.arange(10000)[:,None],indices),1)
    return hist.astype(float)/n

@lru_cache(maxsize=700)
def null_counts(weights):
    # Weights are doubled midranks. Zero differences keep their ranks and have no sign.
    counts=np.zeros(sum(weights)+1,dtype=np.int64)
    counts[0]=1
    for weight in weights:
        counts[weight:]+=counts[:-weight].copy()
    return counts.cumsum()

def pratt(diff):
    magnitude=np.abs(diff)
    rank2=np.searchsorted(np.sort(magnitude),magnitude,"left")+np.searchsorted(np.sort(magnitude),magnitude,"right")+1
    nonzero=diff!=0
    if not nonzero.any():
        return 1.
    weights=tuple(sorted(rank2[nonzero].tolist()))
    signed=min(int(rank2[diff>0].sum()),int(rank2[diff<0].sum()))
    return min(1.,2.*int(null_counts(weights)[signed])/(2**len(weights)))

def cliffs(left,right):
    sorted_right=np.sort(right)
    return float((np.searchsorted(sorted_right,left,"left")-(len(right)-np.searchsorted(sorted_right,left,"right"))).sum()/len(left)**2)

def compare(first,second,metric):
    keys=sorted(first.keys()&second.keys())
    if not keys:
        return None
    blocks=defaultdict(list)
    for key in keys:
        v,w=first[key],second[key]
        if v is not None and w is not None:
            blocks[key[0]].append((v,w))
    if not blocks:
        return dict(matched_instances=len(keys),finite_instances=0,seed_blocks=0,paired_difference=None,
                    bootstrap95=None,p_pratt=None,cliffs_delta=None,wins_ties_losses=None)
    means=np.array([np.mean(blocks[s],axis=0) for s in sorted(blocks)])
    a,b=means.T
    dif=a-b
    bs=block_weights(len(dif))@dif
    direction=dif if metric in HIGH else -dif
    return dict(matched_instances=len(keys),finite_instances=sum(map(len,blocks.values())),seed_blocks=len(blocks),
                lhs_mean=float(a.mean()),rhs_mean=float(b.mean()),paired_difference=float(dif.mean()),
                bootstrap95=np.percentile(bs,[2.5,97.5]).tolist(),p_pratt=pratt(dif),cliffs_delta=cliffs(a,b),
                wins_ties_losses=[int((direction>0).sum()),int((direction==0).sum()),int((direction<0).sum())])

def holm(tests):
    families=defaultdict(list)
    for t in tests:
        if t["p_pratt"] is not None:
            families[t["experiment"],t["metric"]].append(t)
    for ts in families.values():
        maximum=0.
        for i,t in enumerate(sorted(ts,key=lambda t:t["p_pratt"])):
            maximum=max(maximum,(len(ts)-i)*t["p_pratt"])
            t["holm_p"]=min(1.,maximum)
            t["holm_family_size"]=len(ts)
    return tests

def tests_for(exp,rows):
    metrics=METRICS.get(exp,METRICS["logical"])
    cells=defaultdict(list)
    for row in rows:
        cell=tuple(row.get(k) for k in AXES)
        cells[cell].append(row)
    output=[]
    for metric in metrics:
        full=defaultdict(dict)
        for cell,cohort in cells.items():
            scores=defaultdict(dict)
            for row in cohort:
                method=row["method"]
                key=(row["seed"],cell)
                assert key not in scores[method]
                val=extract(row,metric)
                scores[method][key]=val
                full[method][key]=val
            for a,b in combinations(sorted(scores),2):
                stat=compare(scores[a],scores[b],metric)
                if stat is not None:
                    output.append(dict(experiment=exp,scope=dict(zip(AXES,cell)),metric=metric,lhs=a,rhs=b,**stat))
        for a,b in combinations(sorted(full),2):
            stat=compare(full[a],full[b],metric)
            if stat is not None:
                output.append(dict(experiment=exp,scope="pooled",metric=metric,lhs=a,rhs=b,**stat))
    return holm(output)
