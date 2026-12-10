"""Full design checks, matched tests, deterministic case exports and publication report."""
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
from fractions import Fraction
from itertools import product
import json
import os
from pathlib import Path
import statistics
import numpy as np
from .publication_design import design, SCALES, AMR
from .publication_runtime import methods
from .publication_suite import OUT, db_open, digest, dump
from .publication_statistics import AXES, METRICS, extract, tests_for
from .publication_wireless import wireless

def distribution(values):
    v=list(values)
    return dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)),p95=float(np.percentile(v,95))) if v else dict(n=0,mean=None,median=None,p95=None)

def export_csv(path,rows):
    names=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                        if isinstance(v,(list,dict)) else v for k,v in row.items()})
    tmp.replace(path)

def summary(exp,rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r["method"],*(r.get(k) for k in AXES))].append(r)
    ms=METRICS.get(exp,METRICS["logical"])
    groups_out=[]
    for key,rs in groups.items():
        metrics={k:distribution(v for r in rs if (v:=extract(r,k)) is not None) for k in ms}
        for col in ("decision_ms","obs_to_install_ms","ipc_overhead_ms","executor_lag_ms"):
            if exp=="exp6_live_clock":
                metrics[col+"_all_decisions"]=distribution(v for r in rs for v in r[col])
        groups_out.append(dict(method=key[0],**dict(zip(AXES,key[1:])),episodes=len(rs),metrics=metrics))
    return dict(experiment=exp,rows=len(rows),methods=dict(Counter(r["method"] for r in rows)),cells=groups_out)

def sumcol(rows, name):
    return sum(r.get(name,0) for r in rows)

def safety(rows):
    return {k:sumcol(rows,k) for k in ("occupancy_overlaps","precedence_violations","guard_bypasses","invalid_commits")}

def wireless_results(rs):
    failed=sumcol(rs,"failed_waves")
    return dict(episodes=len(rs),completed=sumcol(rs,"completed"),finite_WT=distribution(r["WT"] for r in rs if r["WT"] is not None),
                censored_WT_lower=distribution(r["WT_censored_lower"] for r in rs if r["hang"]),
                hangs=sumcol(rs,"hang"),deadlocks=sumcol(rs,"deadlock"),RT_censored=distribution(r["RT_censored"] for r in rs),
                RT_total=distribution(r["RT_total"] for r in rs if r["RT_total"] is not None),
                commit_waves=sumcol(rs,"commit_waves"),waves=sumcol(rs,"waves"),
                commit_pct=100*sumcol(rs,"commit_waves")/sumcol(rs,"waves"),
                recovered=sumcol(rs,"recovered_waves"),failed_waves=failed,
                recovery_pct=100*sumcol(rs,"recovered_waves")/failed if failed else None,safety=safety(rs),
                lease_bound_audit={k:sum(r["bound_audit"].get(k,0) for r in rs) for k in
                    ("covered_intervals","start_checks","lower_violations","covered_start_violations")})

def verify(rows):
    wire=rows["exp4_wireless_lease"]
    bounded=[r for r in wire if r["method"]!="naive_unbounded"]
    assert len(bounded)==1200
    mega=[r for r in rows["exp5_mega_scaling"] if r["size"]=="mega1000"]
    live=rows["exp6_live_clock"]
    coupled=rows["exp7_coupled_narrow_aisle"]
    result=dict(logical_safety=safety([r for rs in rows.values() for r in rs]),
        wireless_bounded=wireless_results(bounded),
        wireless_by_method={m:wireless_results([r for r in wire if r["method"]==m]) for m in sorted({r["method"] for r in wire})},
        naive_by_loss={str(d):wireless_results([r for r in wire if r["method"]=="naive_unbounded" and r["drop"]==d]) for d in (0.,.05,.15,.25)},
        mega1000={},zone_coverage={},live=dict(episodes=len(live),distinct_pid_pairs=sum(r["coordinator_pid"]!=r["executor_pid"] for r in live),
               coordinator_pids=sorted({r["coordinator_pid"] for r in live}),events_replayed=sumcol(live,"replay_pass"),
               poses_replayed=sumcol(live,"pose_replay_pass"),pose_samples=sumcol(live,"pose_samples"),obstacle_collisions=sumcol(live,"obstacle_collisions"),
               certified_bursts=sumcol(live,"certified_bursts"),attempts=sumcol(live,"attempted_bursts"),certified_races=sumcol(live,"certified_races"),
               uncertified_races=sum(len(b["races"]) for r in live for b in r["bursts"] if not b["certified"]),
               timing={k:distribution(v for r in live for v in r[k]) for k in ("decision_ms","obs_to_install_ms","ipc_overhead_ms","executor_lag_ms")}),
        coupled={},multiseed={})
    for m in sorted({r["method"] for r in mega}):
        rs=[r for r in mega if r["method"]==m]
        v=dict(episodes=len(rs),completed_tasks=sumcol(rs,"completed"),safety=safety(rs),budget_timeouts=sumcol(rs,"budget_timeouts"))
        if "zone" in m:
            v.update({k:sumcol(rs,k) for k in ("pending","included","urgent","urgent_included")})
        result["mega1000"][m]=v
    for size in ("xxl","mega250","mega500","mega1000"):
        for m in ("coguard2_zone_g","coguard2_zone_s"):
            zr=[d for r in rows["exp5_mega_scaling"] if r["method"]==m and r["size"]==size for d in r["zone_decisions"]]
            result["zone_coverage"][size+"/"+m]=dict(decisions=len(zr),
                incomplete_decisions=sum(d["included"]!=d["pending"] or d["urgent_included"]!=d["urgent"] for d in zr),
                **{k:sum(d[k] for d in zr) for k in ("pending","included","urgent","urgent_included","cross_zone_proposed_rows")})
    for m in AMR:
        rs=[r for r in coupled if r["method"]==m]
        result["coupled"][m]=dict(episodes=len(rs),protocol_deadlocks=sumcol(rs,"deadlock"),hangs=sumcol(rs,"hang"),
            protocol_invariant_audits=sumcol(rs,"audit_pass"),protocol_safety=safety(rs),
            lease_bound_audit={k:sum(r["bound_audit"].get(k,0) for r in rs) for k in
                ("start_checks","lower_violations","covered_start_violations")},
            **{k:sumcol(rs,k) for k in ("robot_steps","grid_vertex_samples","fixed_obstacle","vertex","edge_swap","traffic_deadlocks",
                    "redirects","redirect_packets","redirect_drops","outage_start_checks","outage_lower_violations","outages_in_transit","certified_bursts")})
    panel=rows["exp3_multiseed"]
    fields=("WT","urgent_on_time_rate","commits","aborts","RT_total","completed")
    def deterministic(r):
        return tuple(r[k] for k in fields)
    main={(r["topology"],r["seed"],r["method"]):deterministic(r) for r in rows["exp1_main"]
          if r["size"]=="medium" and r["disturbance"]=="multi_wave"}
    strict=[r for r in rows["exp1b_strict"] if r["method"]!="coguard2_strict"]
    ablated={(r["size"],r["topology"],r["seed"],r["method"]):deterministic(r) for r in rows["exp3_ablation"]}
    aliases=[r for r in panel if r["method"].startswith("rl_seed102_")]
    result["deterministic_crosschecks"]=dict(outcomes=fields,
        strict_baseline_repetitions=len(strict),strict_baseline_mismatches=sum(
            deterministic(r)!=main[r["topology"],r["seed"],r["method"]] for r in strict),
        selected_checkpoint_repetitions=len(aliases),selected_checkpoint_mismatches=sum(
            deterministic(r)!=ablated[r["size"],r["topology"],r["seed"],"coguard2_"+r["method"][-1]] for r in aliases))
    for mode in ("g","s"):
        for size,topo in [("all","all"),*product(("medium","large"),("balanced","hub"))]:
            group=[r for r in panel if size=="all" or (r["size"],r["topology"])==(size,topo)]
            scores={str(s):np.mean([r["WT"] for r in group if r["method"]==f"rl_seed{s}_{mode}"]) for s in (42,102,202)}
            result["multiseed"]["/".join((mode,size,topo))]=dict(training_seed_mean_WT=scores,mean=float(np.mean(list(scores.values()))),
                                                             sample_SD=float(np.std(list(scores.values()),ddof=1)))
    return result

def select_fig(rows):
    folder=OUT/"fig8_case_study"
    folder.mkdir(exist_ok=True)
    d={tuple((r["topology"],r["seed"],r["method"])):r for r in rows if r["size"]=="medium"}
    selection={}
    case_map={(c.topology,c.seed,c.method):c for c in design() if c.exp=="exp7_coupled_narrow_aisle" and c.size=="medium"}
    for topo,b in (("hub","atc_rec_lease"),("balanced","coguard2_no_redirect")):
        diffs={s:d[topo,s,b]["WT"]-d[topo,s,"coguard2_full"]["WT"] for s in range(36000,36020)
               if topo=="hub" or d[topo,s,"coguard2_full"]["redirects"]>=1}
        if not diffs:
            selection[topo]=dict(eligible=0,selected=None,reason="no seed executed a redirection")
            continue
        exact={s:Fraction(v) for s,v in diffs.items()}
        median=statistics.median(exact.values())
        seed=min(exact,key=lambda s:(abs(exact[s]-median),s))
        selection[topo]=dict(eligible=len(diffs),cohort_differences=diffs,median=float(median),selected=seed,
                             selected_gain=diffs[seed],difference=f"WT({b}) - WT(coguard2_full)")
        for m in AMR[1:]:
            case=case_map[topo,seed,m]
            file=folder/f"medium_{topo}_{seed}_{m}.json"
            traced=wireless(case,trace=file)
            original=d[topo,seed,m]
            for key in ("WT","WT_censored_lower","deadlock","redirects","completed","robot_steps","RT_censored"):
                assert traced[key]==original[key], (topo,seed,m,key)
    dump(folder/"selection.json",selection)
    return selection

def profile_files():
    raw=[json.loads(s) for s in (OUT/"runtime_observations.jsonl").read_text().splitlines()]
    expected={(size,s,m,d,i) for size in SCALES for s in range(34300,34300+(6 if size=="mega1000" else 10))
              for m,d in methods(size) for i in range(3)}
    observed={(r["size"],r["seed"],r["method"],r["device"],r["rep"]) for r in raw}
    assert expected==observed and len(expected)==len(raw)
    export_csv(OUT/"exp5_runtime_episodes.csv",raw)
    per=defaultdict(list)
    for r in raw:
        per[r["size"],r["topology"],r["seed"],r["method"],r["device"]].append(r)
    seeds=[]
    for (size,topo,seed,m,dev),rs in per.items():
        row=dict(size=size,topology=topo,seed=seed,method=m+"@"+dev)
        for k in METRICS["exp5_runtime"]:
            v=[r[k] for r in rs if r["status"]=="ok" and r.get(k) is not None]
            row[k]=float(np.mean(v)) if len(v)==3 else None
        seeds.append(row)
    per_profile=defaultdict(list)
    for r in raw:
        per_profile[r["size"],r["method"],r["device"]].append(r)
    summed=[dict(size=s,method=m,device=d,repetitions=len(rs),status=Counter(r["status"] for r in rs),
                 **{k:distribution(r[k] for r in rs if r.get(k) is not None) for k in (*METRICS["exp5_runtime"],"encode_ms")})
            for (s,m,d),rs in per_profile.items()]
    dump(OUT/"exp5_runtime_summary.json",dict(raw_repetitions=len(raw),statuses=Counter(r["status"] for r in raw),
         clock="perf_counter_ns; synchronous CUDA 0; one warm-up per method/device/snapshot, 3 measured calls",
         snapshots="First disturbance; 34300..34309 or 34300..34305; alternating balanced/hub",
         total_ms="one policy decision plus one global suffix validation at the same public snapshot",cells=summed))
    return seeds,raw

def analyze():
    import torch
    from .publication_core import checkpoint_dir
    histories=json.loads((checkpoint_dir()/"history.json").read_text())["runs"]
    weights={}
    for f in sorted(checkpoint_dir().glob("coguard_v2_*.pt")):
        state=torch.load(f,map_location="cpu",weights_only=True)
        count=sum(v.numel() for v in state["model"].values())
        assert count==69833
        seed,epoch=state.get("seed"),state["epoch"]
        if seed is not None:
            assert epoch==min(histories[str(seed)],key=lambda r:r["selection"])["epoch"]
        weights[f.name]=dict(seed=seed,epoch=epoch,parameters=count,sha256=digest(f))
    dump(OUT/"checkpoint_validation.json",weights)
    with db_open() as db:
        records={i:json.loads(row) for i,row in db.execute("select id,row from episodes")}
    expected={json.dumps(c.key()) for c in design()}
    assert set(records)==expected, (len(records),len(expected))
    rows=defaultdict(list)
    for key,r in sorted(records.items()):
        assert 30000<=r["seed"]<=39999 and r["status"]=="ok", (key,r.get("error"))
        rows[r["exp"]].append(r)
    tests=[]
    for exp,rs in rows.items():
        export_csv(OUT/f"{exp}_episodes.csv",rs)
        dump(OUT/f"{exp}_summary.json",summary(exp,rs))
        if exp=="exp3_multiseed":
            by_instance=defaultdict(list)
            for row in rs:
                if row["method"].startswith("rl_seed"):
                    by_instance[(row["size"],row["topology"],row["seed"],row["method"][-1])].append(row)
            three=[]
            for (size,topo,seed,mode),replicates in by_instance.items():
                assert len(replicates)==3
                group={k:replicates[0][k] for k in (*AXES,"seed")}
                for k in METRICS["logical"]:
                    vals=[r[k] for r in replicates if r.get(k) is not None]
                    group[k]=float(np.mean(vals)) if len(vals)==3 else None
                three.append(dict(method=f"rl_mean3_{mode}",**group))
            tests.extend(tests_for(exp,[*rs,*three]))
        else:
            tests.extend(tests_for(exp,rs))
    rt,raw=profile_files()
    tests.extend(tests_for("exp5_runtime",rt))
    dump(OUT/"statistical_tests.json",dict(seed=20261201,resamples=10000,confidence=.95,
        estimand="lhs minus rhs; matched cells averaged within each held-out seed; unweighted mean across seeds",
        wilcoxon="two-sided exact signed-rank random-sign null with Pratt zeros and midrank ties; all-zero p=1",
        bootstrap="paired resampling with replacement of ordered seed blocks; percentile intervals",
        cliffs_delta="all lhs vs rhs seed-block means, probability of greater minus probability of less",
        multiplicity="Holm within each experiment and endpoint across all pooled and cell method pairs with estimable tests",
        time_endpoints="live median within each episode; *_p95 endpoints use within-episode P95. Runtime pairs use mean of three reps",
        finite="WT and RT_total comparisons use only jointly finite pairs; unconditional censor-bound and hang comparisons provided",
        favorable_larger=["urgent_on_time_rate","commit_rate","wave_commit_fraction","recovery_fraction","pending_fraction","urgent_fraction","certified_bursts","redirects"],
        comparisons=tests))
    checks=verify(rows)
    selection=select_fig(rows["exp7_coupled_narrow_aisle"])
    dump(OUT/"verification_summary.json",checks)
    from .publication_report import report
    report(rows,raw,checks,selection,tests)
