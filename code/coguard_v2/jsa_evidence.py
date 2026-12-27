"""Complete-grid evidence assembly, cross-checks and archival integrity."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from .jsa_design import DENSITIES, extension_cases, live_cases
from .jsa_profile import jobs, STAGES
from .jsa_statistics import by, DEADLINES, PHASES, distribution, phase_stats, profile_summary, tests
from .jsa_suite import core_cases, environment, heldout, key, checkpoint_dir, HERE
from .publication_analysis import export_csv, summary, verify, select_fig, wireless_results
from .publication_suite import OUT, db_open, dump


def read_episodes():
    cases = [*core_cases(),*extension_cases(),*live_cases()]
    expected = {key(c) for c in cases}
    assert len(expected) == len(cases)
    rows = defaultdict(list)
    with db_open() as db:
        for identity,exp,raw in db.execute("SELECT id,exp,row FROM episodes ORDER BY exp,id"):
            r = json.loads(raw)
            expected.remove(identity)
            assert all(r[k] == v for k,v in json.loads(identity).items())
            heldout(r["seed"])
            assert r["status"]=="ok" and r["audit_pass"]
            rows[exp].append(r)
        assert not expected
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return rows


def read_profile():
    raw = [json.loads(line) for line in (OUT/"profile_observations.jsonl").open()]
    wanted = {(s,m,d,z,seed,topo,i) for s,m,d,z,seeds in jobs() for seed,topo in seeds for i in range(5)}
    for r in raw:
        heldout(r["seed"])
        wanted.remove(tuple(r[k] for k in ("size","method","device","zones","seed","topology","rep")))
        assert all(r[s]>=0 for s in STAGES) and abs(r["total_ms"]-sum(r[k] for k in STAGES[:-1]))<1e-5
        assert r["peak_rss_mb"]>0
        assert (r["peak_gpu_allocated_mb"]>0) == (r["device"]=="cuda:0")
    assert not wanted
    return raw


def audit_zones(rows, profiles):
    performance = {(r["zones"],r["topology"],r["seed"],r["device"]):r for r in profiles if r["zones"]}
    controlled = [r for r in rows if r["arm"]=="density"]
    ratio_rows, trends = [], []
    for (topo,seed), block in by(controlled,("topology","seed")).items():
        assert len(block)==12 and len({r["workload_sha256"] for r in block}) == 1
        assert len({r["edges"] for r in block}) == 1
        for (rho,),rs in by(block,("target_rho",)).items():
            assert len(rs)==3 and len({r["dag_sha256"] for r in rs})==1
            assert all(r["cross_edges"] == round(rho*r["edges"]) for r in rs)
            wt = {r["method"]:r["WT"] for r in rs}
            ratio = wt["coguard2_zone_g"]/wt["atc_resident_rec"]
            ratio_rows.append(dict(topology=topo,seed=seed,target_rho=rho,zone_atc_wt_ratio=ratio))
            for r in rs:
                r["zone_atc_wt_ratio"] = ratio
    for topo in ("balanced","hub"):
        means = [distribution(r["zone_atc_wt_ratio"] for r in ratio_rows
                              if r["topology"] == topo and r["target_rho"] == rho)["mean"] for rho in DENSITIES]
        trends.append(dict(topology=topo,target_rho=DENSITIES,mean_paired_wt_ratio=means,
                           nondecreasing=all(b>=a for a,b in zip(means,means[1:])),
                           nonincreasing=all(b<=a for a,b in zip(means,means[1:]))))
    for r in rows:
        if r["arm"]=="granularity":
            for dev,prefix in (("cpu","cpu"),("cuda:0","gpu0")):
                item = performance[r["zones"],r["topology"],r["seed"],dev]
                for k in ("total_ms_p50","total_ms_p95","reconcile_ms_p50","reconcile_ms_p95",
                          "peak_rss_mb_max","peak_gpu_allocated_mb_max"):
                    r[prefix+"_"+k] = item[k]
            r["urgent_on_time_pct"] = 100*r["urgent_on_time_rate"] if r["urgent_on_time_rate"] is not None else None
    return ratio_rows,trends


def audit_live(rows):
    pairs = {(r["coordinator_pid"],r["executor_pid"]) for r in rows}
    assert len({r["coordinator_pid"] for r in rows}) <= 2
    per_clock = []
    for (clock,), cohort in sorted(by(rows,("clock",)).items()):
        for r in cohort:
            for b in r["bursts"]:
                assert b["certified"] == (b["slack_ms"] > 0)
                assert abs(b["tau_safe_ms"]-b["burst_ms"]-b["slack_ms"]) < 1e-8
        per_clock.append(dict(clock=clock,episodes=len(cohort),transactions=sum(len(r["transactions"]) for r in cohort),
                 poses=sum(r["pose_samples"] for r in cohort),certified_bursts=sum(r["certified_bursts"] for r in cohort),
                 certified_races=sum(r["certified_races"] for r in cohort),
                 **{k:distribution(v for r in cohort for v in r[k]) for k in (*PHASES,"slack_ms")}))
    return dict(distinct_pairs=len(pairs),within_episode_distinct_pids=sum(r["coordinator_pid"]!=r["executor_pid"] for r in rows),
                coordinator_count=len({r["coordinator_pid"] for r in rows}),clock_summary=per_clock)


def curves():
    path = OUT/"exp2_rl_curves.json"
    bundle = json.loads(path.read_text())
    h = bundle["history"]
    cleaned=[]
    for seed,rs in h["runs"].items():
        for r in rs:
            panel = r.get("panel",h["warm_panel"])
            cleaned.append(dict(seed=int(seed),epoch=r["epoch"],selection=r["selection"],
                 by_regime={g:float(np.mean([x["normalized"] for x in panel if x["panel"]==g]))
                           for g in sorted({x["panel"] for x in panel})},
                 sample_WT=r.get("sample_wt"),reward=r.get("reward"),entropy=r.get("entropy")))
    assert len(cleaned)==69
    dump(path,dict(bundle,rows=cleaned))
    checkpoints = {}
    for f in sorted(checkpoint_dir().glob("*.pt")):
        ck = torch.load(f,map_location="cpu",weights_only=True)
        seed,epoch = ck.get("seed"),ck["epoch"]
        if seed is not None:
            assert epoch == min(h["runs"][str(seed)],key=lambda r:r["selection"])["epoch"]
        checkpoints[f.name] = dict(seed=seed,epoch=epoch,sha256=file_hash(f),parameters=sum(t.numel() for t in ck["model"].values()))
    dump(OUT/"checkpoint_validation.json",checkpoints)


def file_hash(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def seal():
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.sha256")
    assert not any(p.name.endswith(("-wal","-shm",".tmp")) for p in files)
    (OUT/"manifest.sha256").write_text("".join(f"{file_hash(p)}  {p.relative_to(OUT)}\n" for p in files))


def run():
    environment()
    rows = read_episodes()
    raw = read_profile()
    hardware = [r for r in raw if not r["zones"]]
    profile,per_seed = profile_summary(raw)
    # Publish topology-stratified and combined tails at every hardware scale.
    all_topo, _ = profile_summary([dict(r,topology="all") for r in raw])
    profile += all_topo
    export_csv(OUT/"exp5d_hw_profile_episodes.csv",hardware)
    export_csv(OUT/"exp5e_zone_profile_repetitions.csv",[r for r in raw if r["zones"]])
    dump(OUT/"exp5d_hw_profile_summary.json",dict(warm_repetitions=5,raw_rows=len(hardware),
        cells=[r for r in profile if not r["zones"]],deadline_periods_ms=DEADLINES))
    dse = rows["exp5e_zone_dse"]
    ratios,trends = audit_zones(dse,per_seed)
    live = rows["exp6_live_clock_jsa"]
    for r in live:
        phase_stats(r)
    live_check = audit_live(live)
    # Reuse independent reconstruction, safety counts and cross-table checks
    # from the frozen suite; the timing cohort now covers all four clocks.
    core = {e:rs for e,rs in rows.items() if e not in ("exp5e_zone_dse","exp4b_burst_skew","exp6_live_clock_jsa")}
    checks = verify(dict(core,exp6_live_clock=live))
    for exp,rs in rows.items():
        export_csv(OUT/f"{exp}_episodes.csv",rs)
        if exp in core:
            dump(OUT/f"{exp}_summary.json",summary(exp,rs))
    wire = rows["exp4b_burst_skew"]
    bounded = [r for r in wire if r["method"]!="naive_unbounded"]
    checks["burst_skew"] = dict(episodes=len(wire),bounded=len(bounded),hold_checks=sum(r["lease_hold_checks"] for r in bounded),
        lease_bound_violations=sum(r["lease_bound_violations"] for r in bounded),bounded_deadlocks=sum(r["deadlock"] for r in bounded),
        bounded_hangs=sum(r["hang"] for r in bounded),max_excess_m=max(r["max_observed_hold_over_lease"] for r in bounded
        if r["max_observed_hold_over_lease"] is not None),
        max_skew_overshoot_m=max(r["max_abs_clock_offset_m"]-r["skew"] for r in wire),
        lower_violations=sum(r["bound_audit"].get("lower_violations",0) for r in bounded),
        covered_start_violations=sum(r["bound_audit"].get("covered_start_violations",0) for r in bounded))
    wire_cells=[]
    axes=("arm","topology","method","drop","burst_length","skew")
    for ids,rs in by(wire,axes).items():
        wire_cells.append(dict(zip(axes,ids)) | wireless_results(rs) | dict(lease_bound_violations=sum(r["lease_bound_violations"] for r in rs),
                         max_hold_over_lease_m=distribution(r["max_observed_hold_over_lease"] for r in rs),
                         packet_loss=sum(r["dropped"] for r in rs)/sum(r["packets"] for r in rs) if sum(r["packets"] for r in rs) else None))
    dump(OUT/"exp4b_burst_skew_summary.json",dict(cells=wire_cells,**checks["burst_skew"]))
    axes=("arm","topology","method","target_rho","zones")
    celle = []
    for ids,rs in by(dse,axes).items():
        celle.append(dict(zip(axes,ids)) | {k:distribution(r.get(k) for r in rs) for k in
                      ("WT","urgent_on_time_rate","actual_rho","zone_atc_wt_ratio","cpu_total_ms_p50","gpu0_total_ms_p50")})
    dump(OUT/"exp5e_zone_dse_summary.json",dict(cells=celle,isolated_profile=[r for r in profile if r["zones"]],density_trends=trends))
    live_cells=[]
    for ids,rs in by(live,("method","clock","topology")).items():
        live_cells.append(dict(zip(("method","clock","topology"),ids)) | {k:distribution(v for r in rs for v in r[k])
                          for k in (*PHASES,"slack_ms")} | {k:distribution(r[k] for r in rs) for k in ("WT","urgent_on_time_rate","RT_total")})
    dump(OUT/"exp6_live_clock_jsa_summary.json",dict(cells=live_cells,**live_check))
    checks["live_jsa"] = live_check
    checks["design_counts"] = {e:len(rs) for e,rs in rows.items()}
    checks["profile"] = dict(architecture_rows=len(hardware),zoning_rows=len(raw)-len(hardware),
         validator_equivalence_checks=sum(r["method"]=="validator_cpp17" for r in raw))
    checks["zone_dse"] = dict(matched_density_blocks=30,ratios=len(ratios),trends=trends,
                             incomplete_decisions=sum(r.get("incomplete_decisions",0) for r in dse))
    extra = [r for e in ("exp4b_burst_skew","exp5e_zone_dse") for r in rows[e]]
    checks["extension_safety"] = {k:sum(r[k] for r in extra) for k in checks["logical_safety"]}
    criteria = dict(
        held_out_grid=True,hardware_grid=True,frozen_checkpoints=True,
        core_safety=not any(checks["logical_safety"].values()),extension_safety=not any(checks["extension_safety"].values()),
        wireless_bounded=checks["wireless_bounded"]["deadlocks"]==checks["wireless_bounded"]["hangs"]==0
            and all(checks["wireless_bounded"]["lease_bound_audit"][k]==0 for k in ("lower_violations","covered_start_violations")),
        burst_lease=all(checks["burst_skew"][k]==0 for k in ("lease_bound_violations","bounded_deadlocks","bounded_hangs",
             "lower_violations","covered_start_violations")) and checks["burst_skew"]["hold_checks"]>0
             and checks["burst_skew"]["max_skew_overshoot_m"]<=1e-8,
        coverage=all(v["incomplete_decisions"]==0 for v in checks["zone_coverage"].values()) and checks["zone_dse"]["incomplete_decisions"]==0,
        traffic=all(all(c[k]==0 for k in ("traffic_deadlocks","vertex","edge_swap","fixed_obstacle","outage_lower_violations"))
                    for c in checks["coupled"].values()),
        coguard_protocol=checks["coupled"]["coguard2_full"]["protocol_deadlocks"]==0,
        live=checks["live"]["events_replayed"]==checks["live"]["poses_replayed"]==live_check["within_episode_distinct_pids"]==live_check["distinct_pairs"]==2400
             and checks["live"]["obstacle_collisions"]==checks["live"]["certified_races"]==0,
        deterministic=all(not n for k,n in checks["deterministic_crosschecks"].items() if k.endswith("mismatches")))
    checks["acceptance"] = criteria
    checks["all_invariants_pass"] = all(criteria.values())
    previous_check = OUT.parent.parent/"historical_core_crosscheck.json"
    if previous_check.is_file():
        historical = json.loads(previous_check.read_text())
        assert historical["episodes"] == sum(map(len,core.values()))
        shutil.copyfile(previous_check,OUT/previous_check.name)
        checks["historical_core_comparison"] = dict(episodes=historical["episodes"],
            differing_episodes=len(historical["discrepancies"]),details=previous_check.name)
    dump(OUT/"verification_summary.json",checks)
    selection = select_fig(rows["exp7_coupled_narrow_aisle"])
    curves()
    inference = tests(rows,per_seed,ratios)
    dump(OUT/"statistical_tests.json",inference)
    from .jsa_report import write_report
    write_report(rows,checks,profile,selection,inference)
    root = OUT.parent.parent
    for name in ("regression_v1","regression_v2","jsa_tests"):
        log = root/f"{name}.log"
        assert log.exists() and "\nOK" in log.read_text()
        shutil.copyfile(log,OUT/log.name)
    for name in ("core","extension","profile","live"):
        shutil.copyfile(root/f"{name}.log",OUT/f"{name}.log")
    src = HERE.parent
    sources = sorted(f for pkg in ("coguard","coguard_v2") for f in (src/pkg).rglob("*")
                     if f.suffix in (".py",".sh",".cpp",".so") and f.is_file())
    for f in sources:
        copy = OUT/"runner"/f.relative_to(src)
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(f,copy)
    dump(OUT/"source_hashes.json",{str(f.relative_to(src)):file_hash(f) for f in sources})
    provenance = json.loads((OUT/"run_provenance.json").read_text())
    original = root/"core_source_versions"
    if original.is_dir():
        snapshot = OUT/"core_source_versions"
        snapshot.mkdir(exist_ok=True)
        for name in ("zone_graph.py","zone_policy.py"):
            shutil.copyfile(original/name,snapshot/name)
        provenance["core_phase_source_overrides"] = {p.name:file_hash(p) for p in sorted(snapshot.glob("*.py"))}
    provenance.update(design_counts=checks["design_counts"],profile_counts=checks["profile"],
        worker_counts=dict(core=40,extension=40,profiling_active=1,live_coordinators=live_check["coordinator_count"]),
        python_executable=sys.executable,torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
        logical_cpus=os.cpu_count(),cpu_model=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                                  if line.startswith("model name")),
        build_command="sh coguard_v2/build.sh",native_sha256=file_hash(HERE/"lib_coguard_v2.so"),
        source_hash_index="source_hashes.json",held_out_instance_band=[30000,39999],
        generator="coguard_v2.instances_v2.generate_instance with held_out=True; live uses the paired kinematic generator",
        bootstrap_seed=20261210,bootstrap_draws=10000)
    dump(OUT/"run_provenance.json",provenance)
    seal()
