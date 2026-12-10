"""Human-readable publication evidence assembled only from the fresh archive."""
import numpy as np
from .jsa_statistics import distribution
from .publication_suite import OUT


def fmt(v):
    return "—" if v is None else f"{v:,.3f}"


def write_report(rows,checks,profile,selection,inference):
    total = sum(map(len,rows.values()))
    verified = checks["all_invariants_pass"]
    lines = ["# CoGuard 2.0 systems architecture benchmark", "",
        f"The held-out rerun comprises {total:,} episodes, {checks['profile']['architecture_rows']:,} architecture measurements "
        f"and {checks['profile']['zoning_rows']:,} isolated zone measurements. "
        f"The recorded acceptance checks {'passed' if verified else 'include failures'}.",
        "", "## Experimental design", "",
        "The selected V2 checkpoint is seed 102 at epoch 22. All five frozen checkpoint hashes were checked before evaluation. "
        "The training curves in exp2_rl_curves.json come from the verified training history and summary. "
        "The episode grid uses held-out instance seeds from 30000 through 36019. The Linux run used 40 single-threaded CPU workers "
        "for the logical, wireless, coupled-motion and zoning cohorts. Serial profiling and the two live OS pairs ran in successive phases.",
        "", "| Cohort | Episodes | Seeds |", "|---|---:|---|"]
    for name,rs in sorted(rows.items()):
        lines.append(f"| {name} | {len(rs):,} | {min(r['seed'] for r in rs)}–{max(r['seed'] for r in rs)} |")
    lines += ["", "## Scheduling outcomes", "",
        "The table gives the seed-block mean difference in weighted tardiness (WT), measured as the first method minus the second. "
        "Lower WT is preferable. Comparisons average matched regimes within each seed before inference.",
        "", "| Cohort | First method | Second method | ΔWT | 95% bootstrap CI | Holm p | Cliff δ | W/T/L |",
        "|---|---|---|---:|---|---:|---:|---|"]
    for exp,a,b in (
        ("exp1_main","coguard2_g","atc_resident_rec"),("exp1_main","coguard2_s","rollout_mpc"),
        ("exp1b_strict","coguard2_strict","old_edge"),("exp2_phase_map","coguard2_g","atc_resident_rec"),
        ("exp3_ablation","coguard2_g","no_reconcile"),("exp3_multiseed","rl_mean3_g","coguard_v2_warm"),
        ("exp5_mega_scaling","coguard2_zone_g","atc_resident_rec"),("exp5_unseen_topo","coguard2_g","atc_resident_rec"),
        ("exp5_lognormal","coguard2_g","atc_resident_rec"),("exp7_coupled_narrow_aisle","coguard2_full","atc_rec_lease")):
        t = next(v for v in inference["comparisons"] if v["experiment"]==exp and v["scope"]=="pooled" and v["metric"]=="WT"
                 and {v["lhs"],v["rhs"]}=={a,b})
        sign = 1 if t["lhs"]==a else -1
        lo,hi = sorted(sign*v for v in t["bootstrap95"])
        wtl = t["wins_ties_losses"][::sign]
        lines.append(f"| {exp} | {a} | {b} | {fmt(sign*t['paired_difference'])} | [{fmt(lo)}, {fmt(hi)}] | "
                     f"{t['holm_p']:.3g} | {fmt(sign*t['cliffs_delta'])} | {'/'.join(map(str,wtl))} |")
    wire = checks["wireless_bounded"]
    ext = checks["burst_skew"]
    mega_atc = [r for r in rows["exp5_mega_scaling"] if r["size"].startswith("mega") and r["method"]=="atc_resident_rec"]
    limits = [f"{s} ({sum(r['budget_timeouts'] for r in mega_atc if r['size']==s)} timeouts)"
              for s in ("mega250","mega500","mega1000")]
    lines += ["","The preregistered mega-scaling ATC baseline retains the incumbent when a decision exceeds ten seconds. "
               "The per-scale counts were "+", ".join(limits)+"."]
    if "historical_core_comparison" in checks:
        import json
        prior = json.loads((OUT/checks["historical_core_comparison"]["details"]).read_text())
        changed = prior["discrepancies"]
        lines += ["",f"A post-run comparison with the frozen December 1 archive matched {prior['episodes']-len(changed):,} "
                      f"of {prior['episodes']:,} episodes on the declared scheduling and safety metrics."]
        from collections import Counter
        outcomes = Counter((r["size"],r["topology"],r["method"],r["previous_budget_timeouts"],r["current_budget_timeouts"])
                           for r in changed)
        for (size,topo,method,old,new),n in outcomes.items():
            lines.append(f"On {size}/{topo}, {n} {method} episodes differed. Their recorded per-episode decision timeout "
                         f"counts were {old} in the previous run and {new} in the current run.")
    lines += ["","## Packet loss and clock skew","",
        f"The i.i.d. bounded-lease policies produced {wire['deadlocks']:,} deadlocks in {wire['episodes']:,} episodes. "
        f"The extension recorded {ext['bounded_deadlocks']} bounded-policy deadlocks across {ext['bounded']:,} episodes and "
        f"{ext['lease_bound_violations']:,} violations in {ext['hold_checks']:,} completed resource holds.",
        "", "The burst channel starts in its stationary distribution and advances once per transmitted packet. "
        "A good state delivers with certainty and a bad state drops with certainty. Burst runs span message kinds. "
        "The bounded-clock experiment uses constant per-resource clock offsets, locally started relative leases and a conservative commit guard. "
        "The audited excess is observed hold duration divided by median task duration minus the admitted lease in those units. "
        "The finite WT and RT columns retain missing values for unresolved runs. The lower-bound WT and censored resource time retain these episodes.",
        "", "| Fault arm | Loss | Burst length | Clock bound | Policy | Hangs / trials | Committed waves | Recovered failed waves |",
        "|---|---:|---:|---:|---|---:|---:|---:|"]
    from .jsa_statistics import by
    for vals,rs in sorted(by(rows["exp4b_burst_skew"],("arm","drop","burst_length","skew","method")).items()):
        if vals[-1] not in ("naive_unbounded","coguard2_lease_adapt","coguard2_lease_opt"):
            continue
        n = sum(r["failed_waves"] for r in rs)
        lines.append(f"| {vals[0]} | {vals[1]:.2f} | {vals[2] or '—'} | {vals[3]:.2f} | {vals[4]} | "
                     f"{sum(r['hang'] for r in rs)}/{len(rs)} | {sum(r['commit_waves'] for r in rs)}/{sum(r['waves'] for r in rs)} | "
                     f"{sum(r['recovered_waves'] for r in rs)}/{n} |")
    lines += ["","## Zoning and cross-zone precedence","",
        "The granularity cohort partitions the same mega250 workload into 1, 2, 4, 8, 12 or 16 zones. "
        "Each decision uses the frozen encoder and global native-backed reconciliation. A single zone includes all tasks and robots in one graph. "
        "The isolated latency columns use five warmed repetitions at the first disturbance on each of the 30 topology–seed instances.",
        "", "| Z | Mean episode WT | Urgent on time | Cross-zone arcs | CPU P50 / P95 ms | GPU 0 P50 / P95 ms |",
        "|---:|---:|---:|---:|---:|---:|"]
    for (z,),rs in sorted(by([r for r in rows["exp5e_zone_dse"] if r["arm"]=="granularity"],("zones",)).items()):
        times = {v["device"]:v["total_ms"] for v in profile if v["zones"]==z and v["topology"]=="all"}
        lines.append(f"| {z} | {fmt(np.mean([r['WT'] for r in rs]))} | "
                     f"{100*np.mean([r['urgent_on_time_rate'] for r in rs]):.2f}% | {np.mean([r['actual_rho'] for r in rs]):.3f} | "
                     f"{fmt(times['cpu']['p50'])} / {fmt(times['cpu']['p95'])} | "
                     f"{fmt(times['cuda:0']['p50'])} / {fmt(times['cuda:0']['p95'])} |")
    lines += ["", "The fixed-six-zone intervention preserves the workload, wave schedule, indegrees and total arc count across densities. "
        "Rounded target counts of arcs are rewired between eligible earlier tasks. The ratio below averages paired per-seed WT(Zone-G)/WT(ATC-Rec).",
        "", "| Topology | ρ = 0 | ρ = .15 | ρ = .35 | ρ = .55 | Observed trend |","|---|---:|---:|---:|---:|---|"]
    for t in checks["zone_dse"]["trends"]:
        trend = ("constant" if t["nondecreasing"] and t["nonincreasing"] else "nondecreasing" if t["nondecreasing"]
                 else "nonincreasing" if t["nonincreasing"] else "nonmonotonic")
        lines.append("| "+" | ".join([t["topology"],*(fmt(v) for v in t["mean_paired_wt_ratio"]),trend])+" |")
    lines += ["","## Hardware and software timing","",
        "Each sample spans an actual public decision and one immediate suffix validation. Heuristic decision time is assigned to decode. "
        "CUDA event brackets measure host-to-device tensor transfers on the model stream. The remaining synchronized forward duration "
        "includes HGAT computation and host packing. Decode includes output transfer and admission. Timings include instrumentation overhead. "
        "RSS is the Linux process high-water mark after resetting it for each repetition. GPU memory is the peak PyTorch allocation on GPU 0. "
        "The direct validator comparison uses identical changed proposals and checks the full result against the Python reference.",
        "", "| Scale | Method | Device | P50 ms | P95 ms | P99 ms | Max ms | RSS MiB | GPU MiB | Miss at 25 / 50 / 100 / 150 ms (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in profile:
        if r["zones"] or r["topology"]!="all":
            continue
        latency = r["total_ms"]
        lines.append("| "+" | ".join([r["size"],r["method"],r["device"],*(fmt(latency[s]) for s in ("p50","p95","p99","max")),
            fmt(r["peak_rss_mb"]["max"]),fmt(r["peak_gpu_allocated_mb"]["max"]),
            " / ".join(f"{r[f'miss_{d}ms_pct']:.1f}" for d in (25,50,100,150))])+" |")
    live = checks["live"]
    lines += ["","## Live timing and replay","",
        f"All {live['episodes']:,} episodes were evaluated with a coordinator and executor. Recorded arrivals reproduced "
        f"{live['events_replayed']:,} event histories and {live['poses_replayed']:,} pose histories. The trajectory audit reported "
        f"{live['obstacle_collisions']} obstacle collisions. The certified search windows contained "
        f"{live['certified_races']} relevant starts in {live['certified_bursts']:,} bursts.",
        "", "Install exposure sums decision, IPC and executor lag. Burst time is contained in decision time. "
        "Theorem 4 slack is the safe window remaining at burst entry minus measured burst duration. "
        "Only certified attempts contribute to the slack distribution below.",
        "", "| ms/unit | Transactions | Phase (ms) | P50 | P95 | P99 | Max |","|---:|---:|---|---:|---:|---:|---:|"]
    for group in checks["live_jsa"]["clock_summary"]:
        for phase in ("decision_ms","burst_ms","ipc_overhead_ms","executor_lag_ms","obs_to_install_ms","slack_ms"):
            vals = group[phase]
            lines.append("| "+" | ".join([str(group["clock"]),str(group["transactions"]),phase,*(fmt(vals[s]) for s in ("p50","p95","p99","max"))])+" |")
    full = checks["coupled"]["coguard2_full"]
    lines += ["","## Coupled motion and statistical evidence","",
        f"The full CoGuard policy had {full['protocol_deadlocks']} protocol deadlocks and {full['traffic_deadlocks']} traffic deadlocks. "
        f"The motion audit counted {full['fixed_obstacle']} fixed-obstacle, {full['vertex']} vertex and {full['edge_swap']} edge-swap collisions. "
        f"The observed outage-bound violations totaled {full['outage_lower_violations']}. "
        f"The deterministic Fig. 8 selection yielded hub seed {selection['hub']['selected']} and balanced seed {selection['balanced']['selected']}.",
        "",f"The archive contains {len(inference['comparisons']):,} contrast records. Seed-block percentile intervals use 10,000 paired draws with RNG seed "
        "20261210. Two-sided Pratt signed-rank tests retain zero differences in the ranks. Holm correction covers the full experiment–metric family. "
        "Cliff’s delta compares seed-block means. Each contrast records its matched and finite sample sizes and seed-level wins, ties and losses.",
        "", "Tail latencies and deadline misses describe this host and these sampled workloads. Maxima over five warm repetitions per snapshot "
        "are empirical observations. Per-scale load and GPU readings are available in exp5d_hardware_status.json.",
        "", "## Replay entry points", "",
        "From the synchronized source directory, build with `sh coguard_v2/build.sh`. Set COGUARD_TRAINING to the frozen V2 checkpoint "
        "directory and COGUARD_OUTPUT to a directory under a fresh run root at outputs/<run-name>. The V1 control resolves its verified checkpoint through the "
        "hgat_repair_v1 directory alongside the V2 checkpoint directory. Use PCI bus ordering, CUDA_VISIBLE_DEVICES=0 and one thread "
        "for OMP, MKL, OpenBLAS and NumExpr. The environment and source hashes are recorded in run_provenance.json and source_hashes.json.",
        "", "```sh", "set -eu", 'run_root=$(dirname "$(dirname "$COGUARD_OUTPUT")")', 'mkdir -p "$COGUARD_OUTPUT"',
        '"$COGUARD_PYTHON" -m unittest discover -s coguard/tests >"$run_root/regression_v1.log" 2>&1',
        '"$COGUARD_PYTHON" -m unittest discover -s coguard_v2/tests -p test_coguard_v2.py >"$run_root/regression_v2.log" 2>&1',
        '"$COGUARD_PYTHON" -m unittest discover -s coguard_v2/tests -p test_jsa.py -v >"$run_root/jsa_tests.log" 2>&1',
        "for stage in preflight core extension profile live report", "do",
        '  nice -n 5 "$COGUARD_PYTHON" -u -m coguard_v2.jsa_suite "$stage" --workers 40 >"$run_root/$stage.log" 2>&1', "done",
        'python3 coguard_v2/jsa_verify.py "$COGUARD_OUTPUT"', "```",
        ""]
    (OUT/"publication_report_jsa.md").write_text("\n".join(lines))
