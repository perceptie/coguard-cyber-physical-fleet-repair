"""Paired validation pilot. Only validation seed ranges are accepted by this CLI."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from coguard.runtime_limits import configure_environment, worker_limits
from coguard.baselines import POLICIES
from coguard.instances import Timing, generate_instance
from coguard.planner import commit_aware_repair
from coguard.simulator import initial_snapshot, simulate
from dataclasses import replace


def run(job):
    topo, seed, strategy, timing = job
    p, q = generate_instance(seed, "medium", topo, "multi_wave")
    metrics = simulate(p, q, strategy, timing).metrics
    return dict(seed=seed, topology=topo, policy=strategy, **metrics)


def aggregate(rows):
    out = []
    for topo in ("balanced", "hub"):
        for policy in POLICIES:
            group = [r for r in rows if r["topology"] == topo and r["policy"] == policy]
            if not group:
                continue
            row = {"topology": topo, "policy": policy, "episodes": len(group)}
            for key in ("WT", "makespan", "RT_total", "RT_selected", "RT_participant",
                        "collateral_delay_A_plus", "aborts", "retries", "urgent_on_time_rate"):
                row[key] = mean(x[key] for x in group if x[key] is not None)
            commits = sum(x["commits"] for x in group)
            attempts = commits+sum(x["aborts"] for x in group)
            values = [t for x in group for t in x["decision_ms"]]
            row.update(commit_rate=commits/attempts if attempts else None,
                       mean_decision_ms=mean(values), decision_p95_ms=quantiles(values,n=20)[18],
                       audit_pass=all(x["audit_pass"] for x in group))
            out.append(row)
    return out


def planner_profile():
    out = {}
    for size in ("medium","large"):
        elapsed = []
        for seed in range(20000,20020):
            p, _ = generate_instance(seed,size,"hub")
            snap = initial_snapshot(p)
            snap = replace(snap,weights=tuple(10. if i%9==0 else 1. for i in range(len(p.tasks))))
            for _ in range(3):
                start = perf_counter_ns()
                commit_aware_repair(p,snap,9.)
                elapsed.append((perf_counter_ns()-start)/1.e6)
        out[size] = dict(n=len(elapsed),mean_ms=mean(elapsed),p95_ms=quantiles(elapsed,n=20)[18],
                         max_ms=max(elapsed))
    return out


def main():
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--first-seed",type=int,default=20000)
    parser.add_argument("--count",type=int,default=20)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if not (20000 <= args.first_seed and args.count>=2 and args.first_seed+args.count <=20020):
        parser.error("pilot requires validation seeds 20000..20019")
    args.workers = worker_limits(args.workers)["workers"]
    seeds = list(range(args.first_seed,args.first_seed+args.count))
    timing = Timing()
    jobs = [(t,s,p,timing) for s in seeds for t in ("balanced","hub") for p in POLICIES]
    low, high = Timing(c=.05,g=.075,w_wait=.1), Timing(c=.85,g=.075,w_wait=1.3)
    with mp.Pool(args.workers) as pool:
        rows = pool.map(run,jobs,chunksize=1)
        sensitivity = {}
        for label, tm in (("low",low),("high",high)):
            rs = pool.map(run,[(t,s,"occ_retry",tm) for s in seeds for t in ("balanced","hub")])
            sensitivity[label] = dict(timing=asdict(tm), summary=aggregate(rs), episodes=rs)
    files = sorted([*ROOT.glob("*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob("scripts/*.py")])
    out = dict(preset="medium", disturbance="multi_wave", topologies=["balanced","hub"],
               seeds=seeds, roles=3, tail="bounded", alpha_min=.75, alpha_max=1.9,
               timing=asdict(timing), uncertainty="paired validation pilot, descriptive only",
               environment=dict(python=sys.version, host=platform.node(), platform=platform.platform(),
                                workers=args.workers, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")),
               source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
               aggregation="WT, A+, urgent rate and aborts are episode means; commit rate and decision time pool attempts/decisions",
               planner_runtime=planner_profile(), summary=aggregate(rows), episodes=rows,
               occ_latency_sensitivity=sensitivity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    temp.replace(args.output)
    for row in out["summary"]:
        print(row["topology"], row["policy"], f'WT={row["WT"]:.2f}', f'aborts={row["aborts"]:.2f}',
              f'A+={row["collateral_delay_A_plus"]:.2f}', f'ms={row["mean_decision_ms"]:.2f}')
    print("planner runtime",out["planner_runtime"])


if __name__ == "__main__":
    main()
