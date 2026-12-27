"""Paired seed-block analyses for core and architectural endpoints."""
from collections import defaultdict
from contextlib import ExitStack
from itertools import combinations
from unittest.mock import patch

import numpy as np
from . import publication_statistics as ps
from .jsa_profile import STAGES

RESAMPLE_SEED = 20261210
PHASES = ("decision_ms","burst_ms","ipc_overhead_ms","executor_lag_ms","obs_to_install_ms")
DEADLINES = (25,50,100,150)


def distribution(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v):
        assert np.isfinite(v).all()
        p50,p95,p99 = map(float,np.percentile(v,(50,95,99)))
        return dict(n=len(v),mean=float(v.mean()),p50=p50,p95=p95,p99=p99,max=float(v.max()))
    return dict(n=0,mean=None,p50=None,p95=None,p99=None,max=None)


def by(rows, axes):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in axes)].append(r)
    return out


def profile_summary(raw):
    summary, seeds = [], []
    for axes, dst in ((("size","method","device","zones","topology"),summary),
                      (("size","method","device","zones","topology","seed"),seeds)):
        for ids, block in by(raw,axes).items():
            row = dict(zip(axes,ids))
            row["repetitions"] = len(block)
            for k in (*STAGES,"peak_rss_mb","peak_gpu_allocated_mb"):
                stats = distribution(r[k] for r in block)
                if dst is summary:
                    row[k] = stats
                else:
                    for stat in ("p50","p95","p99","max","mean"):
                        row[f"{k}_{stat}"] = stats[stat]
            row.update({f"miss_{d}ms_pct":100*sum(r["total_ms"]>d for r in block)/len(block) for d in DEADLINES})
            dst.append(row)
    return summary,seeds


def phase_stats(row):
    row["slack_ms"] = [b["slack_ms"] for b in row["bursts"] if b["certified"]]
    for k in (*PHASES,"slack_ms"):
        for stat,value in distribution(row[k]).items():
            if stat != "n":
                row[f"{k}_{stat}"] = value


def tests(rows, profile_seeds, dse_ratios):
    results = []
    original_extract = ps.extract
    def extract(row, metric):
        if metric in row and not isinstance(row[metric], (list, dict)):
            return float(row[metric]) if row[metric] is not None else None
        return original_extract(row, metric)
    def compare(exp, rs, axes, metrics, contrast):
        # Use the frozen exact two-sided conditional Pratt DP with zero ties
        # retained in the ranks. Every experimental family uses our new RNG.
        with patch.object(ps,"AXES",axes), patch.dict(ps.METRICS,{exp:tuple(metrics)}):
            for t in ps.tests_for(exp,rs):
                t["contrast"] = contrast
                results.append(t)

    with ExitStack() as settings:
        settings.enter_context(patch.object(ps,"DRAW_SEED",RESAMPLE_SEED))
        settings.enter_context(patch.object(ps,"extract",extract))
        settings.enter_context(patch.object(ps,"HIGH",ps.HIGH|{"slack_ms","slack_ms_p50","slack_ms_p95",
            "slack_ms_p99","slack_ms_max","tau_safe_ms","urgent_on_time_pct"}))
        ps.block_weights.cache_clear()
        for exp,rs in rows.items():
            if exp not in ("exp5e_zone_dse","exp4b_burst_skew","exp6_live_clock_jsa"):
                if exp == "exp3_multiseed":
                    pooled = []
                    trained = [r for r in rs if r["method"].startswith("rl_seed")]
                    for _, subset in by(trained,(*ps.AXES,"seed")).items():
                        for variant in ("g","s"):
                            panel = [r for r in subset if r["method"].endswith("_"+variant)]
                            assert len(panel)==3
                            values = {m:float(np.mean([r[m] for r in panel])) if all(r.get(m) is not None for r in panel)
                                      else None for m in ps.METRICS["logical"]}
                            pooled.append(dict(panel[0],method="rl_mean3_"+variant,**values))
                    rs = [*rs,*pooled]
                compare(exp,rs,ps.AXES,ps.METRICS.get(exp,ps.METRICS["logical"]),"methods")
        exp = "exp2_phase_map"
        for varied,fixed in (("c","w_wait"),("w_wait","c")):
            levels = [dict(r,policy=r["method"],method=f"{varied}={r[varied]}") for r in rows[exp]]
            compare(exp,levels,("topology","policy",fixed),ps.METRICS["logical"],"phase map "+varied)
        exp = "exp4_wireless_lease"
        levels = [dict(r,policy=r["method"],method=f"p={r['drop']}") for r in rows[exp]]
        compare(exp,levels,("topology","policy"),ps.METRICS[exp],"i.i.d. loss probabilities")
        exp = "exp4b_burst_skew"
        metrics = (*ps.METRICS["exp4_wireless_lease"],"max_observed_hold_over_lease","lease_bound_violations")
        compare(exp,rows[exp],("arm","topology","drop","burst_length","skew"),metrics,"methods")
        for arm in ("skew","burst"):
            adjusted = [dict(r,policy=r["method"],method=(f"epsilon={r['skew']}" if arm=="skew"
                        else f"p={r['drop']},L={r['burst_length']}")) for r in rows[exp] if r["arm"]==arm]
            compare(exp,adjusted,("policy","topology"),metrics,arm+" levels")
        exp = "exp5e_zone_dse"
        density = [r for r in rows[exp] if r["arm"]=="density"]
        compare(exp,density,("topology","target_rho"),("WT","urgent_on_time_rate","RT_total"),"methods at fixed density")
        adjusted = [dict(r,method=f"rho={r['target_rho']}") for r in dse_ratios]
        compare(exp,adjusted,("topology",),("zone_atc_wt_ratio",),"matched density levels")
        gran = [dict(r,method=f"Z={r['zones']}") for r in rows[exp] if r["arm"]=="granularity"]
        metrics = ("WT","urgent_on_time_rate","actual_rho",*(f"{d}_{k}" for d in ("cpu","gpu0") for k in
                   ("total_ms_p50","total_ms_p95","reconcile_ms_p50","peak_rss_mb_max","peak_gpu_allocated_mb_max")))
        compare(exp,gran,("topology",),metrics,"zone counts")
        exp = "exp5d_hw_profile"
        adjusted = [dict(r,method=r["method"]+"@"+r["device"]) for r in profile_seeds if not r["zones"]]
        metrics = (*(f"{s}_{stat}" for s in STAGES for stat in ("p50","p95","p99","max","mean")),
                   "peak_rss_mb_max","peak_gpu_allocated_mb_max",*(f"miss_{d}ms_pct" for d in DEADLINES))
        compare(exp,adjusted,("size","topology"),metrics,"algorithm and device")
        scales = [dict(r,system=r["method"],method=r["size"]) for r in adjusted]
        compare(exp,scales,("system","topology"),metrics,"scale at fixed algorithm and device")
        exp = "exp6_live_clock_jsa"
        metrics = ("WT","urgent_on_time_rate","RT_total","certified_bursts","certified_races",
                   *(f"{k}_{stat}" for k in (*PHASES,"slack_ms") for stat in ("p50","p95","p99","max")))
        compare(exp,rows[exp],("topology","clock"),metrics,"methods at fixed clock")
        adjusted = [dict(r,policy=r["method"],method=f"{r['clock']} ms/unit") for r in rows[exp]]
        compare(exp,adjusted,("topology","policy"),metrics,"clock periods")
        ps.block_weights.cache_clear()
    ps.holm(results)
    for contrast in results:
        if contrast["p_pratt"] is None:
            contrast.update(holm_p=None,holm_family_size=None)
        else:
            assert 0 <= contrast["p_pratt"] <= contrast["holm_p"] <= 1
            assert sum(contrast["wins_ties_losses"]) == contrast["seed_blocks"]
            assert -1 <= contrast["cliffs_delta"] <= 1
    return dict(resamples=10000,seed=RESAMPLE_SEED,confidence=.95,interval="paired seed-block percentile 95%",
                test="two-sided exact conditional Pratt signed-rank",effect="Cliff delta on paired-cohort seed means",
                family="experiment and metric, including pooled and cell contrasts",
                difference="lhs minus rhs; wins/ties/losses count seed-averaged outcomes",
                tail_endpoints="within-snapshot (hardware) or within-episode (live) quantiles before paired inference",
                paired_complete_cases=True,comparisons=results)
