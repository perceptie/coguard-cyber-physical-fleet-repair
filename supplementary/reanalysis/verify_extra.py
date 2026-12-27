"""Audit the reanalysis against an unpacked CoGuard 2.0 release. No neural runtime needed.
Run from its root: python -B /path/to/reanalysis/verify_extra.py [--rerank].
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import isclose, ceil
from statistics import fmean
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import os
import subprocess
import sys
import numpy as np

if not __debug__:
    sys.exit("Run with assertions enabled.")


def read(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def structured(path):
    return json.loads(path.read_text())


def same(a,b):
    assert isclose(a,b,abs_tol=1.e-11,rel_tol=2.e-14),(a,b)


def case(r):
    return (int(r["seed"]),r["size"],r["topology"])


def episode_key(r):
    return (r["exp"],r["size"],r["topology"],int(r["seed"]),r["method"],
            float(r["drop"]),r.get("arm"),float(r["skew"]) if "skew" in r else None)


def counts(evidence, release):
    values=Counter()
    ref={}
    methods={"exp4_wireless_lease":["coguard2_lease_adapt","coguard2_lease_opt"],
             "exp4b_burst_skew":["coguard2_lease_adapt","coguard2_lease_opt"],
             "exp7_coupled_narrow_aisle":["coguard2_full","coguard2_no_redirect"]}
    for exp,names in methods.items():
        for r in read(release/"data"/(exp+"_episodes.csv")):
            if r["method"] not in names:
                continue
            key=episode_key(r)
            values["replay:episodes"]+=1
            for i,a in enumerate(json.loads(r["admissions"])):
                assert (key,i) not in ref
                ref[key,i]=a
    with (evidence/"adaptive.jsonl").open() as f:
        for line in f:
            x=json.loads(line)
            k=tuple(x["key"])
            record=ref.pop((k,x["index"]))
            assert (record["at"],record["p"],record["lease"],record["k"]) == (
                x["at"],x["p_issue"],x["lease"],len(x["issued"]))
            assert float(np.float32(x["p_issue"]))==x["p_policy"]
            assert x["missing_policy"]==x["missing_issue"]
            assert x["issued"]==([] if k[4]=="coguard2_lease_opt" else x["request"])
            assert not x["action_changed"] and x["mode_after"]==x["mode"]
            assert x["request_after"]==x["request"] and x["mode"] in (0,1)
            assert len(x["issued"]) in (0,1)
            values["replay:cover_calls"]+=1
            values["replay:issued_k1"]+=len(x["issued"])
            assert len(x["request"])==int(x["mode"]==1)
            values["extra:network_single"]+=int(x["mode"]==1)
            values["extra:masked_single"]+=int(x["request"]!=x["issued"])
            values["extra:cover_mode"]+=int(x["mode"]==2)
            equal_cover=bool(x["issued"]) and not x["missing_issue"] and x["issued"]==x["guards"]
            if equal_cover:
                assert x["mode"]==1 and x["issued"]==x["completed"]
            values["extra:singleton_matches"]+=int(equal_cover)
            if x["missing_issue"]:
                assert not x["issued"] and x["mode"]==0
                assert set(x["guards"])<set(x["completed"])
                values["replay:incomplete"]+=1
                values["replay:missed_rows"]+=len(x["missing_issue"])
            else:
                assert set(x["guards"])==set(x["completed"])
    assert not ref
    starts=json.loads(next(line.split("Starts and costs ",1)[1] for line in
                           (evidence/"starts.log").read_text().splitlines() if line.startswith("Starts and costs ")))
    assert values["extra:network_single"]==values["extra:masked_single"]+values["replay:issued_k1"]
    refused=json.loads(next(line.split("Refusals ",1)[1] for line in
                            (evidence/"starts.log").read_text().splitlines() if line.startswith("Refusals ")))
    def attempt(r):
        return (r["method"],)+case(r)+(int(r["wave"]),int(r["retry"]))
    failures={attempt(r):r for r in refused}
    assert len(failures)==len(refused)
    prior=Counter()
    for r in read(release/"supplementary/start_audit.csv"):
        prior[r["method"]]+=int(r["outcome"]!="abort" and not int(r["team_changes"]))
        if r["outcome"]=="abort":
            item=failures.pop(attempt(r))
            assert item["cut"]=="prepare" and item["topology"]=="balanced" and item["wave"]==2
            assert item["remaining"]==int(r["edits"])-int(r["started_at_prepare"])>0
            assert item["reason"]=="cost" and item["revised_forecast"]-item["prior_forecast"]>1e-9
            values["extra:cost_veto"]+=1
            values["extra:cost_veto:"+r["method"]]+=1
    assert not failures
    assert set(prior)==set(starts)
    for method,rec in starts.items():
        assert prior[method]==rec["priority_only_commits"]==rec["commits"]-rec["commits_with_restored_membership_changes"]
        assert rec["same_members_restored"]==rec["order_only_commits"]==rec["retained_order_only"]==0
        assert rec["threshold_disagreements"]==0
        values["extra:prior:"+method]=prior[method]
        values["extra:validation_cuts"]+=rec["validation_cuts"]
        values["extra:rounding_disagreements"]+=rec["threshold_disagreements"]
        assert rec["validation_cuts"]==2*rec["commits"]+values["extra:cost_veto:"+method]
        assert rec["order_only_commits"]==rec["same_members_restored"]==rec["retained_order_only"]==0
    return dict(values)


def outcomes(evidence, release):
    values={}
    data=release/"data"
    arms=defaultdict(dict)
    for r in read(data/"exp3_ablation_episodes.csv"):
        if r["method"] not in ("always_guard","no_reconcile","coguard2_g"):
            continue
        arm=arms[r["method"]]
        assert case(r) not in arm and r["disturbance"]=="multi_wave" and float(r["drop"])==0
        arm[case(r)]=r
    cases=set(arms["coguard2_g"])
    assert len(cases)==200 and all(set(a)==cases for a in arms.values())
    strict,mandatory=arms["no_reconcile"],arms["always_guard"]
    values["extra:urgent_mismatch"]=sum(strict[k]["urgent_count"]!=mandatory[k]["urgent_count"] for k in cases)
    totals=structured(evidence/"controls.json")
    audit=totals["verification"]
    assert audit["matched_G_episodes"]==audit["matched_strict_episodes"]==len(cases)
    assert audit["matched_first_calls"]==2*len(cases) and audit["changed_with_cost_test"]==0
    commits=sum(int(row["commits"]) for row in strict.values())
    assert audit["positive_strict_cuts"]==2*commits
    assert audit["strict_cuts"]==sum(int(r["aborts"]) for r in strict.values())+2*commits
    values["extra:positive_strict_cuts"]=audit["positive_strict_cuts"]
    values["extra:strict_commits"]=commits
    values["extra:strict_attempts"]=audit["strict_cuts"]-commits
    profiles=defaultdict(dict)
    fields=("WT","urgent_on_time_rate","RT_total","RT_selected","RT_participant","commit_rate","attempts")
    for r in read(evidence/"paired.csv"):
        p=profiles[r["branch"]]
        i=case(r)
        assert i in cases and i not in p
        assert 0<int(r["attempts"])==int(r["commits"])+int(r["aborts"])
        assert 0<=int(r["on_time"])<=int(r["urgent_count"]) and int(r["urgent_count"])>0
        if r["branch"]=="G":
            for f in fields[:-1]+("commits","aborts","urgent_count"):
                assert float(r[f])==float(arms["coguard2_g"][i][f])
        else:
            assert float(r["RT_selected"])==0.
            assert float(r["RT_total"])==float(r["RT_participant"])
            if r["branch"]=="immediate":
                assert float(r["RT_total"])==0.
        p[i]={v:float(r[v]) for v in fields}
        for rate,num,den in (("urgent_on_time_rate","on_time","urgent_count"),("commit_rate","commits","attempts")):
            q=Fraction(int(r[num]),int(r[den]))
            assert float(q)==p[i][rate]
            p[i][rate]=q
    assert set(profiles)=={"G","staged","immediate"} and all(set(a)==cases for a in profiles.values())
    seeds=sorted({k[0] for k in cases})
    assert len(seeds)==50
    bootstrap=np.random.default_rng(20261210).integers(0,len(seeds),size=(10000,len(seeds)))
    for name in ("staged","immediate"):
        values["extra:urgent_diff:"+name]=sum(int(r["urgent_count"])!=int(arms["coguard2_g"][case(r)]["urgent_count"])
             for r in read(evidence/"paired.csv") if r["branch"]==name)
        for field in fields:
            s=totals["paired"][name][field]
            blocks=defaultdict(list)
            cells=defaultdict(list)
            for k in sorted(cases):
                change=profiles["G"][k][field]-profiles[name][k][field]
                blocks[k[0]].append(change)
                cells["_".join(k[1:])].append(change)
            assert all(len(b)==4 for b in blocks.values()) and set(cells)==set(s["by_layout_and_size"])
            delta=np.asarray([float(sum(blocks[i])/4) for i in seeds])
            avg=float(delta.mean())
            lo,hi=map(float,np.percentile(delta[bootstrap].mean(axis=1),[2.5,97.5]))
            mean=fmean(float(v[field]) for v in profiles[name].values())
            for key,x in (("G_minus_control",avg),("control",mean),("G",avg+mean)):
                same(s[key],x)
            same(s["pointwise95"][0],lo)
            same(s["pointwise95"][1],hi)
            for cell,raw in cells.items():
                same(s["by_layout_and_size"][cell],float(sum(raw)/len(raw)))
                if name == "immediate" and field == "WT":
                    assert len(raw) == len(seeds)
                    # One difference per seed in this cell. Reuse the seed resamples.
                    cell_changes = np.asarray(raw, dtype=float)
                    low, high = np.percentile(cell_changes[bootstrap].mean(axis=1), [2.5, 97.5])
                    prefix = "extra:cell_immediate:" + cell + ":"
                    values.update({prefix+"diff": float(cell_changes.mean()),
                                   prefix+"lo": float(low), prefix+"hi": float(high),
                                   prefix+"wins": int(sum(cell_changes > 0))})
            assert s["negative_equal_positive"]==[int(sum(op)) for op in (delta<0,delta==0,delta>0)]
            measures={"diff":avg,"lo":lo,"hi":hi,"control":mean,"G":avg+mean}
            if field=="urgent_on_time_rate": measures.update(pp=100*avg,lo_pp=100*lo,hi_pp=100*hi)
            values.update({f"extra:{name}:{field}:{k}":v for k,v in measures.items()})
    by_layout=defaultdict(dict)
    for r in read(data/"exp1_main_episodes.csv"):
        if r["method"] not in ("coguard2_g","direct_atomic"):continue
        key=case(r)+(r["disturbance"],)
        assert r["method"] not in by_layout[key]
        by_layout[key][r["method"]]=float(r["WT"])
    for name in ("hub","balanced"):
        d=[x["coguard2_g"]-x["direct_atomic"] for k,x in by_layout.items() if k[2]==name]
        assert len(d)==300
        values[f"extra:layout:{name}"]=fmean(d)
    for exp in ("exp4_wireless_lease","exp4b_burst_skew"):
        for r in read(data/(exp+"_episodes.csv")):
            if r["method"]!="naive_unbounded":continue
            arm=r.get("arm") or "independent"
            resid=int(r["waves"])-int(r["commit_waves"])-int(r["failed_waves"])+int(r["recovered_waves"])
            assert 0<=resid<=int(r["waves"]) and (resid==0 or r["deadlock"]=="True")
            name="extra:neither:"+arm
            values[name]=values.get(name,0)+resid
    zone=Counter()
    for r in read(data/"exp5_mega_scaling_episodes.csv"):
        if r["method"]!="coguard2_zone_g" or r["size"]!="mega1000":continue
        for event in json.loads(r["zone_decisions"]):
            zone["extra:z1000"]+=1
            zone["extra:z1000:"+r["topology"]]+=1
            zone["extra:z1000:with:"+r["topology"]]+=int(event["guards"]>0)
            zone["extra:z1000:incomplete"]+=int(event["uncovered_old_race_rows"]>0)
            zone["extra:z1000:max"]=max(zone["extra:z1000:max"],event["guards"])
    values.update(zone)
    live=Counter()
    live_wt=defaultdict(dict)
    search_seeds=set()
    for r in read(data/"exp6_live_clock_jsa_episodes.csv"):
        rate=float(r["clock"])
        assert rate in {2,4,8,12}
        if r["method"] in ("coguard2_g","direct_atomic"):
            cell=live_wt[r["topology"],r["method"]]
            assert (r["seed"],rate) not in cell
            cell[r["seed"],rate]=float(r["WT"])
        installed={}
        for message in json.loads(r["transactions"]):
            if message["kind"]!="INSTALL":
                assert message["obs_to_install_ms"] is None
                continue
            key=message["wave"],message["retry"]
            assert key not in installed and message["obs_to_install_ms"] is not None
            installed[key]=(message["executor_receive_ns"]-int(r["origin_ns"]))/1e6
            live["extra:install:"+str(int(rate))]+=1
        if r["method"]!="coguard2_anytime":continue
        assert r["size"]=="medium" and r["disturbance"]=="multi_wave"
        live["extra:live_install"]+=sum(t["kind"]=="INSTALL" for t in json.loads(r["transactions"]))
        live["extra:live_"+r["topology"]]+=len(json.loads(r["bursts"]))
        for event in json.loads(r["bursts"]):
            margin=event["deadline"]*rate-installed[event["wave"],event["retry"]]
            assert margin>0 and not event["races"] and event["certified"]
            live["extra:live_small_margin"]+=int(margin<=2)
            live["extra:live_slow_clock"]+=int(rate in (8,12))
            search_seeds.add(r["seed"])
    for (layout,method),cell in sorted(live_wt.items()):
        assert len(cell)==120 and set(cell)==set(live_wt[layout,"coguard2_g"])
        values["extra:live:"+layout+":"+method]=fmean(cell.values())
    values["extra:live_seeds"]=len(search_seeds)
    values.update(live)
    return values


def system_checks(evidence, release):
    ans = {}
    records = structured(evidence/"clocks.json")
    archived = {}
    n = count = 0
    for r in read(release/"data/exp6_live_clock_jsa_episodes.csv"):
        if r["method"] != "coguard2_anytime":
            continue
        n += 1
        count += sum(t["kind"]=="INSTALL" for t in json.loads(r["transactions"]))
        for b in json.loads(r["bursts"]):
            tag = int(r["seed"]), r["topology"], float(r["clock"]), b["wave"], b["retry"]
            assert tag not in archived
            archived[tag] = set(b["scope"])
    assert (n,count) == (records["episodes"],records["installs"])
    for row in records["searches"]:
        key = row["seed"],row["topology"],row["clock"],row["wave"],row["retry"]
        union = archived.pop(key)
        assert set(row["teams"]) <= set(row["changed"]) <= union
        assert row["position"] >= 0 and 0 <= row["started_by_prepare"] <= len(union)
        assert row["position"] or not row["changed"]
    assert not archived
    for field in ("changed","teams","started_by_prepare"):
        ans["extra:search:"+field] = sum(bool(r[field]) for r in records["searches"])
    cache = records["cache"]
    assert [c["seed"] for c in cache] == list(range(34300,34306))
    assert all(c["topology"] == ("balanced","hub")[c["seed"]%2] and
               len(c["packed_on_entry"]) == 5 for c in cache)
    ans["extra:cache_hits"] = sum(sum(c["packed_on_entry"]) for c in cache)
    arms = defaultdict(dict)
    for r in read(release/"data/exp4b_burst_skew_episodes.csv"):
        if r["arm"] != "burst" or r["method"] not in ("coguard2_lease_adapt","coguard2_lease_opt","fixed_lease_1.5m"):
            continue
        idx = case(r) + (r["drop"],)
        a = arms[r["method"]]
        assert int(r["completed"]) == 60 and r["deadlock"] == r["hang"] == "False" and idx not in a
        a[idx] = float(r["RT_total"])
    assert len(arms)==3 and all(len(x)==180 and x.keys()==arms["coguard2_lease_opt"].keys() for x in arms.values())
    for name, arm in arms.items():
        ans["extra:burst:"+name] = fmean(arm.values())
    ans["extra:burst:rise"] = 100*(ans["extra:burst:coguard2_lease_opt"]/ans["extra:burst:coguard2_lease_adapt"]-1)
    groups = defaultdict(dict)
    for r in read(release/"data/exp5_mega_scaling_episodes.csv"):
        if r["size"] != "mega1000" or r["method"] not in ("atc_resident_rec", "coguard2_zone_g"):
            continue
        arm = groups[r["method"],r["topology"]]
        cnt = int(r["urgent_count"])
        rate = float(r["urgent_on_time_rate"])
        on_time = round(rate*cnt)
        assert cnt>0 and on_time/cnt==rate and int(r["commits"])==3 and r["seed"] not in arm
        arm[r["seed"]] = (cnt, on_time)
    assert len(groups) == 4
    for (method,layout), cells in groups.items():
        assert len(cells)==10 and cells.keys()==groups["atc_resident_rec",layout].keys()
        key = "extra:mega:"+method+":"+layout+":"
        ans[key+"count"] = fmean(x for x,y in cells.values())
        ans[key+"rate"] = 100*fmean(float(Fraction(y,x)) for x,y in cells.values())
        ans[key+"total"] = sum(x for x,y in cells.values())
        ans[key+"on_time"] = sum(y for x,y in cells.values())
    return ans


def rates(evidence):
    valid=changed=0
    summary=structured(evidence/"rates.json")
    p={}
    families=set()
    rows=list(read(evidence/"rates.csv"))
    assert len(rows)==len({r["index"] for r in rows})==summary["comparisons"]
    for r in rows:
        if not r["exact_p"]:
            assert not r["p_pratt"] and not r["holm_p"] and not r["exact_holm"]
            continue
        families.add((r["experiment"],r["metric"]))
        valid+=1
        if int(r["crosses_0.05"]):
            changed+=1
            assert r["metric"]=="urgent_on_time_rate" and isinstance(json.loads(r["scope"]),dict)
        if json.loads(r["scope"])=="pooled":
            k=r["experiment"],r["metric"],r["lhs"],r["rhs"]
            assert k not in p
            p[k]=float(r["exact_holm"])
    assert len(families)==summary["families"] and valid==summary["total"]["valid"]
    assert changed==summary["total"]["crossed"]==len(summary["crossings"])
    return {"ot1:holm_p":p["exp1_main","urgent_on_time_rate","coguard2_g","direct_atomic"],
            "extra:ot6:holm_p":p["exp6_live_clock_jsa","urgent_on_time_rate","coguard2_anytime","direct_atomic"],
            "metric:commit_rate:always_guard:no_reconcile:holm_p":p["exp3_ablation","commit_rate","always_guard","no_reconcile"],
            "extra:rate_valid":valid,"extra:crossings":changed}


def interventions(evidence, release):
    """Match simulator forks to each attempt and the published end-of-episode WT."""
    evidence_totals = structured(evidence/"effects.json")
    assert {x["length"] for x in evidence_totals["witnesses"]} == {10, 1000}
    for x in evidence_totals["witnesses"]:
        length = x["length"]
        assert x["keep_WT"] == 1 and x["publish_WT"] == length
        assert x["checks"] == [[t, [1, 5], length+1, length] for t in (2, 3)]
        assert x["starts_keep"][1] == 5 and x["starts_publish"][1] == length+5
        assert x["starts_keep"][6] == 6 and x["starts_publish"][6] == 5

    def run_key(r):
        return (r["method"],) + case(r)

    def cut(r):
        return run_key(r) + (int(r["wave"]), int(r["retry"]))

    methods = {"always_guard", "coguard2_g"}
    base = {run_key(r): r for r in read(release/"data/exp3_ablation_episodes.csv") if r["method"] in methods}
    ledger = {cut(r): r for r in read(release/"supplementary/start_audit.csv")}
    assert (len(base), len(ledger)) == (400, 1216)
    groups = defaultdict(list)
    for r in read(evidence/"branches.csv"):
        attempt = ledger.pop(cut(r))
        for k, v in (("edits","edits"), ("stale","started_at_prepare"), ("stale_team","team_changes")):
            assert r[k] == attempt[v]
        for field in ("edits","stale","stale_team","saved","saved_team","lost","lost_team","masked_prepare",
                      "prepare","committed","unchanged","k"):
            r[field] = int(r[field])
        assert r["committed"] == r["prepare"] == int(attempt["outcome"] != "abort")
        assert 0 <= r["saved_team"] <= r["saved"] <= r["edits"] - r["stale"]
        assert 0 <= r["lost_team"] <= r["lost"] <= r["stale"]
        assert {r["prepare"], r["masked_prepare"], r["unchanged"]} <= {0, 1}
        if not r["k"]:
            assert r["unchanged"]
        if r["unchanged"]:
            assert r["prepare"] == r["masked_prepare"] and not (r["saved"] or r["lost"])
        if r["committed"]:
            assert 0 <= int(r["outside"]) <= int(r["untouched"])
        else:
            assert not (r["outside"] or r["untouched"])
        k = run_key(r)
        assert k in base
        if r["wave"] == "2" and r["committed"]:
            assert float(r["publish"]) == float(base[k]["WT"])
            assert float(r["new_forecast"])-float(r["old_forecast"]) <= 1e-9
        else:
            assert not any(r[q] for q in ("publish","clear","keep","at_commit","new_forecast","old_forecast"))
        groups[k].append(r)
    assert not ledger and set(groups) == set(base)
    for k, rs in groups.items():
        assert len(rs) == int(base[k]["aborts"])+int(base[k]["commits"])
        assert sum(x["committed"] for x in rs) == int(base[k]["commits"])
        assert sum(bool(x["publish"]) for x in rs) <= 1
    ans = {}
    for method in sorted(methods):
        prefix = "extra:branch:"+method+":"
        rows = [r for k, g in groups.items() if k[0] == method for r in g]
        commits = [r for r in rows if r["committed"]]
        last = [r for r in commits if r["wave"] == "2"]
        report = evidence_totals["paths"][method]
        totals = dict(attempts=len(rows), guarded=sum(bool(r["k"]) for r in rows),
                      max_k=max(r["k"] for r in rows),
                      same_snapshot=sum(r["unchanged"] for r in rows if r["k"]),
                      commits=len(commits), unedited_reserved=sum(int(r["untouched"])>0 for r in commits),
                      unedited_outside=sum(int(r["outside"])>0 for r in commits),
                      prepare_helped=sum((r["prepare"],r["masked_prepare"])==(1,0) for r in rows),
                      prepare_hurt=sum((r["prepare"],r["masked_prepare"])==(0,1) for r in rows))
        for field in ("saved","lost"):
            totals[field+"_attempts"] = sum(bool(r[field]) for r in rows)
            totals[field+"_rows"] = sum(r[field] for r in rows)
            totals[field+"_teams"] = sum(r[field+"_team"] for r in rows)
        for k,v in totals.items():
            assert report[k] == v
            ans[prefix+k] = v
        for label,a,b in (("publish_keep","publish","keep"),("partial_keep","publish","keep"),
                          ("clear_keep","clear","keep"),("publish_clear","publish","clear")):
            d = [float(r[a])-float(r[b]) for r in last if label!="partial_keep" or r["stale"]]
            low, high = sum(v < -1e-8 for v in d), sum(v > 1e-8 for v in d)
            stats = dict(lower=low,higher=high,ties=len(d)-low-high,n=len(d),mean_difference=fmean(d))
            for field,num in stats.items():
                same(num, report[label][field])
                ans[prefix+label+":"+field] = num
            ans[prefix+label+":different"] = low+high
        partial=[r for r in last if r["stale"]]
        changed_team = [r for r in partial if r["stale_team"]]
        ans[prefix+"team_reset:count"] = len(changed_team)
        ans[prefix+"team_reset:better_both"] = sum(
            float(r["publish"])+1e-8 < min(float(r["keep"]),float(r["clear"])) for r in changed_team)
        delta=[float(r["publish"])-float(r["clear"]) for r in partial]
        assert len(partial)==report["partial_keep"]["n"]
        for label,val in dict(lower=sum(x < -1e-8 for x in delta),higher=sum(x > 1e-8 for x in delta),
                              ties=sum(abs(x)<=1e-8 for x in delta),mean_difference=fmean(delta)).items():
            ans[prefix+"partial_clear:"+label]=val
        assert report["lost_rows"] == 0
    return ans


def calendar_control(evidence,release):
    """Check the new event-run ledger against both frozen policies, at every reported scale."""
    from hashlib import sha256
    rows=list(read(evidence/"calendar.csv"))
    book=structured(evidence/"calendar.json")
    assert len(rows)==800 and book["reference"]=="dynamic_rec"
    assert (book["seed"],book["draws"])==(20261210,10000)
    assert book["training_choices"]==structured(release/"data/exp2_rl_curves.json")["history"]["teacher_winners"]
    out={"extra:teacher:"+key:int(n) for key,n in book["training_choices"].items()}
    targets=("WT","urgent_on_time_rate","RT_total","commit_rate")
    def key(r):
        return (*case(r),r["disturbance"])
    for exp,code,width in (("exp1_main","1a",12),("exp3_ablation","3a",4)):
        prefix="extra:calendar:"+code+":"
        section=book[exp]
        cal={key(r):r for r in rows if r["exp"]==exp}
        assert len(cal)==width*50 and section["atc_check"]==(12 if code=="1a" else 0)
        for r in cal.values():
            n=int(r["commits"])+int(r["aborts"])
            assert n==int(r["one_station"])+int(r["no_guard"])
            u=int(r["urgent_count"])
            assert u>0 and u<=int(r["completed"])
            rate=float(r["urgent_on_time_rate"])
            assert round(rate*u)/u==rate and int(r["commits"])/n==float(r["commit_rate"])
        fields=("WT","urgent_count","urgent_on_time_rate","RT_total","commits","aborts")
        def typed(s):
            try:
                return int(s)
            except ValueError:
                return float(s)
        data=[[*k,*(typed(cal[k][x]) for x in fields)] for k in sorted(cal)]
        assert sha256(json.dumps(data,separators=(",",":")).encode()).hexdigest()==section["audit_sha256"]
        scopes=defaultdict(list)
        for k in sorted(cal):
            for label in ("pooled",k[3],".".join(k[1:])):
                scopes[label].append(k)
        assert set(scopes)==set(section["groups"])|{"pooled"}
        boot=np.random.default_rng(book["seed"]).integers(0,50,size=(book["draws"],50))
        for policy,tag in [("coguard2_g","G"),("coguard2_s","S")]:
            paired={key(r):r for r in read(release/"data"/(exp+"_episodes.csv")) if r["method"]==policy}
            assert paired.keys()==cal.keys()
            for k,r in paired.items():
                assert r["audit_pass"]=="True" and all(cal[k][x]==r[x] for x in ("c","w_wait"))
            for name,subset in scopes.items():
                v=section["pooled"] if name=="pooled" else section["groups"][name]
                z=v[policy]
                assert len(subset)==v["pairs"]
                assert z["different_urgent_counts"]==sum(cal[k]["urgent_count"]!=paired[k]["urgent_count"] for k in subset)
                if name=="pooled":
                    out[prefix+"pairs"]=len(subset)
                for metric in targets:
                    grouped=defaultdict(list)
                    for k in subset:
                        grouped[k[0]].append(float(paired[k][metric])-float(cal[k][metric]))
                    assert len(grouped)==50 and len({len(a) for a in grouped.values()})==1
                    blocks=np.array([fmean(grouped[i]) for i in sorted(grouped)])
                    lo,hi=np.percentile(np.mean(blocks[boot],axis=1),[2.5,97.5])
                    obs=dict(mean=fmean(float(paired[k][metric]) for k in subset),
                             diff=fmean(blocks),lo=float(lo),hi=float(hi),
                             blocks_lower=int((blocks<0).sum()),blocks_tied=int((blocks==0).sum()),
                             pairs_lower=sum(x<0 for a in grouped.values() for x in a),
                             pairs_tied=sum(x==0 for a in grouped.values() for x in a))
                    same(v["calendar"][metric],fmean(float(cal[k][metric]) for k in subset))
                    for field,num in obs.items():
                        same(num,z[metric][field])
                        if name=="pooled" or name.endswith("hub.multi_wave"):
                            p=prefix+("" if name=="pooled" else name+":")+tag+":"+metric+":"
                            out[p+field]=num
    return out


def veto_diagnostic(evidence, release):
    """Every first rejection, counted once per policy/input, with its own control."""
    record=structured(evidence/"rejected.json")
    ledger=list(read(release/"supplementary/start_audit.csv"))
    checks=list(read(evidence/"branches.csv"))
    def key(row):
        return (row["method"],*case(row))
    def cut(row):
        return (*key(row),int(row["wave"]),int(row["retry"]))
    aborted={cut(r):r for r in ledger if r["outcome"]=="abort"}
    rejected={cut(r):r for r in checks if int(r["prepare"])==0}
    assert len(ledger)==len(checks)==record["original_attempts"]==1216
    assert set(aborted)==set(rejected) and len(aborted)==record["original_rejections"]==17
    assert all(t[-2]==2 for t in aborted)
    counts=Counter(t[:-2] for t in aborted)
    first={t[:-2]:r for t,r in rejected.items() if not t[-1]}
    frozen={key(r):r for r in read(release/"data/exp3_ablation_episodes.csv") if key(r) in counts}
    rows=record["branches"]
    assert set(map(key,rows))==set(counts)==set(first)==set(frozen)
    assert len(counts)==len(rows)==8 and set(counts)==set(first)
    assert all(row["topology"]=="balanced" for row in rows)
    inputs={case(r) for r in rows}
    assert len(inputs)==len({i[0] for i in inputs})==record["seed_count"]==5
    values=[]
    for row in rows:
        k=key(row)
        start=first[k]
        assert row["common_events"]>0 and row["cut"]<row["at_commit"]
        assert row["retained"]==int(start["edits"])-int(start["stale"])>0
        assert row["rejections"]==counts[k]==int(frozen[k]["aborts"])
        assert row["original_commits"]==int(frozen[k]["commits"])
        assert row["predicted_increase"]>1.e-9 and row["filter_WT"]>=0
        original=float(frozen[k]["WT"])
        same(row["original_WT"],original)
        delta=row["filter_WT"]-original
        same(delta,row["filter_minus_original"])
        values.append(delta)
    paired = record["from_start"]
    complete = {key(r):r for r in read(release/"data/exp3_ablation_episodes.csv")
                if r["method"] in ("coguard2_g","always_guard")}
    assert len(paired)==len(complete)==400
    assert set(map(key,paired))==set(complete)==set(map(key,ledger))
    changed={key(r):r for r in rows}
    panel=defaultdict(lambda:defaultdict(list))
    for t in paired:
        k = key(t)
        same(t["original_WT"],float(complete[k]["WT"]))
        assert int(complete[k]["aborts"]) == t["rejections"] == counts[k]
        assert t["common_events"] > 0
        if k in changed:
            assert all(changed[k][field]==val for field,val in t.items())
        else:
            assert t["original_WT"]==t["filter_WT"] and not t["rejections"]
        panel[t["method"]][t["seed"]].append(t["filter_WT"]-t["original_WT"])
    effects={}
    for method,seeds in panel.items():
        assert len(seeds)==50 and all(len(rows)==4 for rows in seeds.values())
        seq=np.array([fmean(seeds[i]) for i in sorted(seeds)])
        boot=np.random.default_rng(20261210).integers(len(seq),size=(10000,len(seq)))
        lo,hi=np.percentile(np.mean(seq[boot],axis=1),[2.5,97.5])
        tag="extra:veto:"+method+":"
        effects.update({tag+"diff":fmean(seq),tag+"lo":float(lo),tag+"hi":float(hi),
                        tag+"pairs":sum(map(len,seeds.values()))})
    return {**effects,"extra:veto:episodes":len(rows),"extra:veto:workloads":len(inputs),
            "extra:veto:rejections":len(aborted),"extra:veto:lower":sum(x<0 for x in values),
            "extra:veto:higher":sum(x>0 for x in values),
            "extra:veto:equal":sum(x==0 for x in values)}


def verify_hit_counts(attempt, prior):
    """Check the three minima from edge masks, without policy or solver imports."""
    c = attempt["cover"]
    nr, ns = attempt["robots"], attempt["station_count"]
    all_res = (1 << (nr+ns))-1
    def mask(resources):
        assert len(set(resources))==len(resources)
        assert all(0 <= r < nr+ns for r in resources)
        return sum(1 << r for r in resources)
    x = c["both"]
    a = x + c["edits_only"]
    b = x + c["early_only"]
    assert len(a)==attempt["edits"] and len(a)+len(c["early_only"])<=attempt["pending"]
    assert all(0<m<=all_res and m.bit_count() in (3,4) and (m>>nr).bit_count()==1
               for m in a + b)
    issued = mask(c["issued"])
    assert issued.bit_count()==int(prior["k"]) and all(m & issued for m in x)

    @lru_cache(None)
    def possible(family, budget):
        # Any successful choice must hit a particular uncovered edge.
        if not family:
            return budget>=0
        if budget<=0:
            return False
        packed, union = 0, 0
        for edge in family:
            if not (edge & union):
                packed += 1
                union |= edge
        if packed>budget:
            return False
        options = family[0]
        while options:
            bit = options & -options
            options ^= bit
            if possible(tuple(m for m in family if not (m & bit)),budget-1):
                return True
        return False

    minima = {}
    for key,edges in (("frontier",x),("all_edits",a),("all_early",b)):
        witness = mask(c["covers"][key])
        assert all(m & witness for m in edges)
        minima[key] = witness.bit_count()
        assert not possible(tuple(sorted(set(edges))),minima[key]-1)
    possible.cache_clear()
    low = minima["frontier"]
    assert low <= min(issued.bit_count(),minima["all_edits"],minima["all_early"])
    return dict(reduces_edits=int(low<minima["all_edits"]), reduces_early=int(low<minima["all_early"]),
                fewer_edits=int(len(x)<len(a)), fewer_early=int(len(x)<len(b)),
                excess=int(issued.bit_count()>low), issued=issued.bit_count(), **minima)


def scope_audit(evidence, release):
    """Join the extra diagnostics to individual entries, prior to any pooling."""
    x = structured(evidence/"scope.json")
    def idx(r):
        return (r["method"],)+case(r)
    def attempt(r):
        return idx(r)+(int(r["wave"]),int(r["retry"]))
    base = {idx(r):r for r in read(release/"data/exp3_ablation_episodes.csv")
            if r["method"] in {"always_guard","coguard2_g"}}
    by_cut = {attempt(r):r for r in read(evidence/"branches.csv")}
    assert len(x["attempts"]) == len(by_cut)
    cover_totals,holds = Counter(),Counter()
    counts = defaultdict(list)
    groups = defaultdict(list)
    ans = {}
    for r in x["attempts"]:
        prev = by_cut.pop(attempt(r))
        assert 0 <= r["team_edits"] <= r["edits"] <= r["pending"]
        assert r["edits"]==int(prev["edits"])
        assert r["positive"] == (prev["prepare"]=="1") == (r["participants"]>0)
        assert 0 <= r["stations"] <= r["participants"] and r["modeled_hold"]==r["participants"]
        nr,ns = (r["robots"],r["station_count"])
        assert (nr,ns)=={"medium":(16,4),"large":(32,8)}[r["size"]]
        assert r["stations"]<=ns and r["participants"]-r["stations"]<=nr
        if r["method"]=="always_guard":
            minimum=verify_hit_counts(r,prev)
            cover_totals.update(minimum)
            prefix="wave"+str(r["wave"])+":"
            cover_totals[prefix+"attempts"]+=1
            cover_totals[prefix+"reduces_early"]+=minimum["reduces_early"]
            cover_totals["attempts"]+=1
        else:
            assert r["method"]=="coguard2_g" and "cover" not in r
            gate=r["gate"]
            pool=set(gate["pool"])
            extra=set(gate["extra"])
            assert not pool&extra and pool|extra <= set(range(nr+ns))
            assert gate["mode"]==len(gate["selected"])==int(prev["k"])
            assert set(gate["selected"])<=pool and gate["mode"] in (0,1)
            assert gate["wide_mode"] in (0,1)
            holds["gates"]+=1
            holds["wider_pool"]+=int(bool(extra))
            if gate["mode"]!=gate["wide_mode"]:
                assert extra and not gate["mode"]
                holds["changed_mode"]+=1
            if r["positive"]:
                for tag in ("total",str(r["wave"])):
                    holds[tag+":positive"]+=1
                    holds[tag+":full_stations"]+=int(r["stations"]==ns)
                    holds[tag+":full_resources"]+=int(r["participants"]==ns+nr)
        counts[idx(r)].append(r)
        if r["retry"]==0:
            groups[r["method"], r["wave"]].append(r)
    assert not by_cut and set(counts)==set(base)
    for k,rs in counts.items():
        assert [r["wave"] for r in rs if r["retry"]==0]==[0,1,2]
        assert sum(r["positive"] for r in rs) == int(base[k]["commits"])
        same(sum(r["modeled_hold"] for r in rs), float(base[k]["RT_participant"]))
    for (method,w),rs in groups.items():
        pref = f"extra:scope:{method}:{w}:"
        for k in ("edits","pending","team_edits"):
            ans[pref+k] = sum(i[k] for i in rs)
        ans[pref+"fraction"] = ans[pref+"edits"]/ans[pref+"pending"]
    for k in ("pending","edits","team_edits"):
        assert {case(i):i[k] for i in groups["coguard2_g",0]} == {case(i):i[k] for i in groups["always_guard",0]}
    for method in ("coguard2_g","always_guard"):
        for field in ("participants","stations"):
            ans["extra:scope:"+method+":"+field] = sum(i[field] for i in x["attempts"] if i["method"]==method)
    ans.update({"extra:cover_compare:"+k:v for k,v in cover_totals.items()})
    ans.update({"extra:holds:"+k:v for k,v in holds.items()})
    ar = x["rollout"]
    assert ar["episodes"]==sum(r["method"]=="rollout_mpc" for r in read(release/"data/exp1_main_episodes.csv"))
    assert all(0<r["plans"]<=r["actions"]<=5 and r["draws"]==8 for r in ar["scores"])
    ans["extra:rollout:scored"] = sum(r["count"] for r in ar["scores"])
    ans["extra:rollout:plans"] = max(r["plans"] for r in ar["scores"])
    triggers, installs, cuts = {}, {}, {}
    for r in read(release/"data/exp6_live_clock_jsa_episodes.csv"):
        if r["method"]!="coguard2_anytime":
            continue
        k=int(r["seed"]),r["topology"],float(r["clock"])
        for item in json.loads(r["transactions"]):
            if item["kind"]=="INSTALL":
                idx=k+(int(item["wave"]), int(item["retry"]))
                assert idx not in installs
                origin=int(r["origin_ns"])
                rx=(item["executor_receive_ns"]-origin)/1e6
                obs=rx-item["obs_to_install_ms"]
                begin=(item["decision_start_ns"]-origin)/1e6
                end=(item["decision_end_ns"]-origin)/1e6
                assert obs <= begin <= end <= rx
                cuts[idx]=(obs,begin,end)
                installs[idx]=rx/k[2]
        for b in json.loads(r["bursts"]):
            triggers[k+(b["wave"],b["retry"])]=b
    equal = allowed = entered = 0
    at_observation = at_decision_start = 0
    for z in x["clocks"]:
        idx=(z["seed"],z["topology"],z["clock"],z["wave"],z["retry"])
        receipt = installs.pop(idx)
        obs,begin,end=cuts.pop(idx)
        limit=z["edited_bound"]*z["clock"]
        at_observation += int(limit-obs>5.5)
        at_decision_start += int(limit-begin>5.5)
        assert 0<z["edited"]<=z["pending"] and z["all_bound"]<=z["edited_bound"]
        equal += int(z["all_bound"]==z["edited_bound"])
        if idx in triggers:
            b=triggers.pop(idx)
            same(z["receipt"],receipt)
            assert begin<=b["start"]*z["clock"]<=end and limit-begin>5.5
            assert z["start"]==b["start"] and z["union_bound"]==b["deadline"]
            assert z["all_bound"]<=z["union_bound"]<=z["edited_bound"]
            assert (z["edited_bound"]-b["start"])*z["clock"]>5.5
            ok=(z["all_bound"]-b["start"])*z["clock"]>5.5
            assert ok==z["admits_all_pending"]
            entered += 1
            allowed += int(ok)
        else:
            assert not ({"start","admits_all_pending"} & set(z))
            # The exact read on skipped proposals is unavailable.
            assert limit-end<=5.5
    assert not installs and not triggers and not cuts
    assert entered<=at_decision_start<=at_observation<=len(x["clocks"])
    ans["extra:scope:at_observation"]=at_observation
    ans["extra:scope:at_decision_start"]=at_decision_start
    ans["extra:scope:crossed_during_decision"]=at_decision_start-entered
    full = {case(r):r for r in read(release/"data/exp7_coupled_narrow_aisle_episodes.csv")
            if r["method"]=="coguard2_full"}
    paths = []
    for run in x["paths"]:
        raw = full.pop(case(run))
        assert run["packets"]==int(raw["redirect_packets"]) and run["dropped"]==int(raw["redirect_drops"])
        accepted = run["accepted"]
        records = json.loads(raw["redirect_receipts"])
        assert len(accepted)==len(records)==int(raw["redirects"])
        for a,b in zip(accepted,records):
            assert a["tick"]==ceil(a["received"]/a["dt"])
            assert [a["robot"],a["task"],a["cell"],a["tick"]]==b[:1]+b[2:]
            paths.append(a)
    assert not full
    ans["extra:paths:exact"]=len(paths)
    ans["extra:paths:min_after_tick"]=min(a["received"]-(a["tick"]-1)*a["dt"] for a in paths)
    synthetic = structured(evidence/"numerical.json")
    frozen,strict = [synthetic["redirect"][mode] for mode in ("frozen_rule","exact_cut")]
    assert frozen["receipt"]==strict["receipt"] and frozen["boundary"]+1==strict["boundary"]
    assert frozen["next_cell"]!=strict["retained"]==frozen["authorized"]
    assert synthetic["calendar"]["new"]>synthetic["calendar"]["old"]
    ans.update({"extra:scope:equal":equal,"extra:scope:conservative":allowed,
                "extra:scope:triggered":entered,"extra:scope:clocks":len(x["clocks"])})
    return ans


def zone_inputs(release):
    """Match full logical runs to their first-wave inputs under both devices."""
    from statistics import median
    data=release/"data"
    layouts=("balanced","hub")
    devices={"cpu":"cpu","cuda:0":"gpu0"}
    keys={(seed,t) for t in layouts for seed in range(34300,34315)}
    def observation(r):
        return int(r["seed"]),r["topology"]
    quality=defaultdict(dict)
    for r in read(data/"exp5e_zone_dse_episodes.csv"):
        if r["arm"]!="granularity":
            continue
        assert r["size"]=="mega250" and r["method"]=="coguard2_zone_g"
        z=int(r["zones"])
        obs=observation(r)
        assert obs not in quality[z]
        quality[z][obs]=r
    assert len(quality)==6 and all(set(rs)==keys for rs in quality.values())
    times=defaultdict(dict)
    for r in read(data/"exp5e_zone_profile_repetitions.csv"):
        z=int(r["zones"])
        obs=observation(r)
        assert r["size"]=="mega250" and r["method"]=="coguard2_zone_g"
        assert z in quality and obs in keys and r["device"] in devices
        ids=(z,obs,r["device"])
        i=int(r["rep"])
        assert i not in times[ids]
        times[ids][i]=float(r["total_ms"])
    ans={}
    for z,rs in quality.items():
        pref=f"extra:zone_inputs:{z}:"
        ans[pref+"quality"]=len(rs)
        ans[pref+"wt"]=fmean(float(x["WT"]) for x in rs.values())
        for name,suffix in devices.items():
            calls=[]
            for obs,r in rs.items():
                repetitions=times.pop((z,obs,name))
                assert set(repetitions)==set(range(5))
                same(median(repetitions.values()),float(r[suffix+"_total_ms_p50"]))
                calls.extend(repetitions.values())
            ans[pref+suffix+"_calls"]=len(calls)
            ans[pref+suffix+"_p50"]=median(calls)
    assert not times
    default=Counter((r["device"],observation(r),int(r["rep"])) for r in
                    read(data/"exp5d_hw_profile_episodes.csv")
                    if r["method"]=="coguard2_zone_g" and r["size"]=="mega250")
    expected={(d,(s,layouts[s%2]),j) for d in devices for s in range(34300,34310) for j in range(5)}
    assert default==Counter(expected)
    ans["extra:zone_inputs:default_calls"]=len(default)//len(devices)
    return ans

def order_pairs(evidence,release):
    """Validate the matched inputs and follow both first and final urgent sets."""
    data=structured(evidence/"scope.json")["orders"]
    by_rule=defaultdict(dict)
    for row in data:
        identifier=row["planner"],row["rule"]
        k=case(row)
        target=by_rule[identifier]
        assert k not in target
        target[k]=row
        assert all(t==sorted(set(t)) for t in
                   (row["first"],row["urgent"],row["on_time"],row["first_on_time"]))
        assert row["first"] and set(row["first"])<=set(row["urgent"])
        assert set(row["on_time"])<=set(row["urgent"])
        assert row["revised_due"]==row["first_due"]
        triples=zip(row["first"],row["first_finish"],row["first_due"],strict=True)
        assert [i for i,f,b in triples if f<=b+1e-9]==row["first_on_time"]
        assert set(row["first"])&set(row["on_time"])==set(row["first_on_time"])
        row["initial"]=Fraction(len(row["first_on_time"]),len(row["first"]))
        row["overall"]=Fraction(len(row["on_time"]),len(row["urgent"]))
        if row["rule"]=="immediate":
            assert row["RT_total"]==0
    inputs={(s,z,l) for s in range(32000,32050) for z in ("medium","large")
            for l in ("balanced","hub")}
    assert set(by_rule)=={(p,b) for p in ("calendar","G") for b in ("default","staged","immediate")}
    assert all(set(rows)==inputs for rows in by_rule.values())
    for k in inputs:
        assert len({(tuple(j[k]["first"]),tuple(j[k]["first_due"])) for j in by_rule.values()})==1
    def verify(row,r):
        for key in ("WT","RT_total","commit_rate"):
            same(r[key],float(row[key]))
        assert len(r["urgent"])==int(row["urgent_count"])
        same(float(r["overall"]),float(row["urgent_on_time_rate"]))
    linked=set()
    for row in read(evidence/"paired.csv"):
        arm="default" if row["branch"]=="G" else row["branch"]
        verify(row,by_rule["G",arm][case(row)])
        linked.add((arm,case(row)))
    assert len(linked)==600
    calendar=[row for row in read(evidence/"calendar.csv") if row["exp"]=="exp3_ablation"]
    assert len(calendar)==200 and set(map(case,calendar))==inputs
    for row in calendar:
        verify(row,by_rule["calendar","default"][case(row)])
    ans={}
    ids=sorted(inputs)
    draws=np.random.default_rng(20261210).integers(50,size=(10000,50))
    contrasts=[("staged",("G","default"),("G","staged")),
               ("immediate",("G","default"),("G","immediate")),
               ("staged_planner",("G","staged"),("calendar","staged")),
               ("immediate_planner",("G","immediate"),("calendar","immediate")),
               ("calendar_wait",("calendar","default"),("calendar","immediate"))]
    for label,left,right in contrasts:
        a,b=by_rule[left],by_rule[right]
        tag="extra:order:"+label+":"
        ans[tag+"count_diff"]=sum(len(a[i]["urgent"])!=len(b[i]["urgent"]) for i in ids)
        ans[tag+"id_diff"]=sum(a[i]["urgent"]!=b[i]["urgent"] for i in ids)
        for field in ("initial","overall","WT","RT_total"):
            mult=100 if field in ("initial","overall") else 1
            seq=np.array([float(a[i][field]-b[i][field])*mult for i in ids])
            blocks=seq.reshape(50,4).mean(axis=1)
            lo,hi=np.percentile(blocks[draws].mean(axis=1),[2.5,97.5])
            ans.update({tag+field+":diff":fmean(blocks),
                        tag+field+":lo":float(lo),tag+field+":hi":float(hi)})
    partial=[r for r in read(evidence/"branches.csv") if r["method"]=="coguard2_g"
             and r["wave"]=="2" and r["publish"] and int(r["stale"])>0]
    assert all(r["k"] in ("0","1") for r in partial)
    for k in (0,1):
        selected=[r for r in partial if int(r["k"])==k]
        ans[f"extra:order:partial:{k}"]=len(selected)
        ans[f"extra:order:better:{k}"]=sum(float(x["publish"])<float(x["keep"])-1.e-8
                                           for x in selected)
    arms=defaultdict(list)
    for exp in ("exp4_wireless_lease","exp4b_burst_skew"):
        for r in read(release/"data"/(exp+"_episodes.csv")):
            if r["method"]=="naive_unbounded":
                continue
            assert r["method"] in {"coguard2_lease_adapt","coguard2_lease_opt",
                                    "fixed_lease_1.5m","fixed_lease_2.5m","fixed_lease_4.0m"}
            assert 0 <= int(r["dropped"]) <= int(r["packets"])
            assert float(r["drop"])>0 or int(r["dropped"])==0
            arms[r.get("arm","independent")].append(r)
    assert set(arms)=={"independent","burst","skew"}
    for arm,rows in arms.items():
        ans["extra:wireless:"+arm]=sum(int(x["dropped"])>0 for x in rows)
    all_runs=[x for rows in arms.values() for x in rows]
    assert len(all_runs)==2700 and sum(float(x["drop"])>0 for x in all_runs)==2400
    ans["extra:wireless:affected"]=sum(int(x["dropped"])>0 for x in all_runs)
    return ans


def families(release):
    """Rebuild the WT and cross-zone ratio families, including unreported comparisons."""
    import gzip, runpy, io
    from contextlib import redirect_stdout
    cc=runpy.run_path(str(release/"supplementary"/"check_contrasts.py"))
    with gzip.open(release/"data"/"statistical_tests.json.gz") as stream:
        report=json.load(stream)
    assert report['resamples']==10000 and report['seed']==20261210
    ans, pending={},defaultdict(list)
    for exp in ("exp7_coupled_narrow_aisle","exp5_mega_scaling","exp5e_zone_dse"):
        metric,contrast=(("zone_atc_wt_ratio","matched density levels")
                         if exp=="exp5e_zone_dse" else ("WT","methods"))
        group=[t for t in report["comparisons"] if t["metric"]==metric and t["experiment"]==exp]
        assert all(t["contrast"]==contrast for t in group)
        with redirect_stdout(io.StringIO()):
            cc["check_group"](exp,contrast,group,pending)
        tests=sorted((c for c in group if c["p_pratt"] is not None),key=lambda t:t["p_pratt"])
        cap=0.0
        for i,c in enumerate(tests):
            cap=max(cap,min(1.0,(len(tests)-i)*c["p_pratt"]))
            assert c["holm_family_size"]==len(tests) and c["holm_p"]==cap
        if exp=="exp5e_zone_dse":
            endpoints={t["scope"]["topology"]:t for t in tests if isinstance(t["scope"],dict)
                       and (t["lhs"],t["rhs"])==("rho=0.0","rho=0.55")}
            assert set(endpoints)=={"balanced","hub"}
            assert endpoints["hub"]["holm_p"]<0.05<=endpoints["balanced"]["holm_p"]
            ans["extra:density:tests"]=len(tests)
        elif exp=="exp7_coupled_narrow_aisle":
            sub=[t for t in tests if (t["lhs"],t["rhs"])==("coguard2_full","coguard2_no_redirect")]
            assert {t["scope"]=="pooled" for t in sub}=={True,False}
            assert [t["scope"] for t in sub if t["holm_p"]<0.05]==["pooled"]
            ans["extra:aisle:tests"]=len(tests)
            ans["extra:aisle:reported"]=len(sub)
        else:
            ans["extra:mega:tests"]=len(tests)
            methods=("coguard2_g","coguard2_zone_g")
            unmatched=0
            for layout in ("balanced","hub"):
                obs={name:{} for name in methods}
                for row in read(release/"data"/(exp+"_episodes.csv")):
                    if (row["method"] in obs and row["size"]=="mega250"
                            and row["topology"]==layout):
                        dest=obs[row["method"]]
                        assert int(row["seed"]) not in dest
                        dest[int(row["seed"])]=int(row["urgent_count"])
                assert set(obs[methods[0]])==set(obs[methods[1]])==set(range(34000,34015))
                unmatched+=sum(obs[methods[0]][k]!=obs[methods[1]][k] for k in obs[methods[0]])
                t,=[c for c in tests if isinstance(c["scope"],dict)
                    and (c["scope"]["size"],c["scope"]["topology"])==("mega250",layout)
                    and (c["lhs"],c["rhs"])==methods]
                assert t["matched_instances"]==t["finite_instances"]==t["seed_blocks"]==len(obs[methods[0]])
                # Express the contrast in the direction of a switch to Zone-G.
                lo,hi=t["bootstrap95"]
                tag="extra:mega:"+layout+":"
                ans.update({tag+"diff":-t["paired_difference"],tag+"lo":-hi,tag+"hi":-lo,
                            tag+"p":t["holm_p"],tag+"pairs":t["seed_blocks"],
                            tag+"higher":t["wins_ties_losses"][0],tag+"lower":t["wins_ties_losses"][2]})
            ans["extra:mega:orders"]=unmatched
    cc["check_intervals"](pending)
    return ans


@lru_cache(None)
def claims(evidence, release):
    return {**families(release),**outcomes(evidence, release),**counts(evidence, release),**rates(evidence),
            **interventions(evidence, release),**system_checks(evidence, release),
            **calendar_control(evidence,release), **veto_diagnostic(evidence,release),
            **scope_audit(evidence,release), **order_pairs(evidence,release), **zone_inputs(release)}


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    evidence=here if (here/"paired.csv").exists() else here.parent/"proof"
    if sys.argv[1:]:
        assert sys.argv[1:]==["--rerank"]
        with TemporaryDirectory() as tmp:
            csv_path=Path(tmp)/"rates.csv"
            result=subprocess.check_output([sys.executable,"-B",str(here/"exact_rates.py"),str(csv_path)])
            assert csv_path.read_bytes()==(evidence/"rates.csv").read_bytes()
            assert json.loads(result)==structured(evidence/"rates.json")
    print(json.dumps(claims(evidence,Path.cwd()),sort_keys=True,indent=2,allow_nan=False))
