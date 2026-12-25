"""Analysis of the complete, paired publication design. No model or simulation is called here."""
import csv
import gzip
import importlib.util
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import fields
from functools import lru_cache
from pathlib import Path

import numpy as np

from .run_publication_experiments import (
    ABLATIONS, BANDS, CKPTS, FILES, MULTISEED, NINE, ZERO,
    PRESETS, audit, db_open, design, digest, save, times,
)

CELL = ("size","topology","disturbance","c","w_wait","tail","clock")
REFS = ("atc_resident_rec","lns_rec","greedy_rec","occ_retry","old_edge","static_d","direct_atomic")
CLOCKS = ("executor_lag_ms","ipc_overhead_ms","decision_ms","obs_to_install_ms","exposure_ms")
STAT_SEED = 20261201


def organize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def summary(rows):
    n = len(rows)
    scalar = ("WT","makespan","RT_selected","RT_participant","RT_total","collateral_delay_A_plus",
              "retries","commits","aborts")
    means = {k: float(np.mean([r[k] for r in rows])) for k in scalar}
    urgent = sum(r["urgent_count"] for r in rows)
    attempted = sum(r["commits"]+r["aborts"] for r in rows)
    return dict(n=n, audit_pass=sum(r["audit_pass"] for r in rows), mean=means,
                median_WT=float(np.median([r["WT"] for r in rows])),
                urgent_on_time_rate=(sum((r["urgent_on_time_rate"] or 0)*r["urgent_count"] for r in rows)/urgent
                                     if urgent else None),
                commit_rate=sum(r["commits"] for r in rows)/attempted if attempted else None,
                violations={k:sum(r[k] for r in rows) for k in ZERO},
                decision_ms=times([x for r in rows for x in r["decision_ms"]]))


def live_verification(rows):
    pids = {r[k] for r in rows for k in ("coordinator_pid","executor_pid")}
    return dict(episodes=len(rows), distinct_pids=len(pids),
                coordinator_pids=sorted({r["coordinator_pid"] for r in rows}),
                distinct_executor_pids=len({r["executor_pid"] for r in rows}),
                separated=sum(r["coordinator_pid"] != r["executor_pid"] for r in rows),
                exact_event_replays=sum(r["replay_pass"] for r in rows),
                exact_pose_replays=sum(r["pose_replay_pass"] for r in rows),
                obstacle_collisions=sum(r["obstacle_collisions"] for r in rows),
                pose_samples=sum(r["pose_samples"] for r in rows),
                timings_ms={k:times([v for r in rows for v in r[k]]) for k in CLOCKS})


def dump_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,separators=(",",":")) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})


def wilcoxon_pratt(diff):
    # Exact random-sign null conditional on all observed magnitudes. Doubled average ranks are integers.
    ranks2 = np.empty(len(diff),int)
    values, inverse, counts = np.unique(np.abs(diff), return_inverse=True, return_counts=True)
    end = counts.cumsum()
    ranks2[:] = (2*end-counts+1)[inverse]
    usable = ranks2[diff != 0]
    weights = np.zeros(int(usable.sum())+1, dtype=np.int64)
    weights[0] = 1
    # Each panel has <=50 independent seed blocks, so counts and sums fit in int64.
    assert len(diff) <= 50
    for r in usable:
        weights[r:] += weights[:-r].copy()
    pos = int(ranks2[diff > 0].sum())
    neg = int(usable.sum())-pos
    lower = int(weights[:min(pos,neg)+1].sum())/2**len(usable)
    return dict(W_plus=pos/2, W_minus=neg/2, nonzero=len(usable), p=min(1.,2*lower))


@lru_cache(None)
def bootstrap_indices(n):
    return np.random.default_rng(STAT_SEED).integers(n, size=(10000,n), dtype=np.int32)


def paired_stats(a,b):
    # Rows are independent seeds; columns are matched experimental conditions for a repeated seed.
    a,b = np.asarray(a),np.asarray(b)
    delta = a-b
    n = len(delta)
    index = bootstrap_indices(n)
    bootmean = delta.mean(1)[index].mean(1)
    bootmed = np.concatenate([np.median(delta[ind],axis=(1,2)) for ind in np.array_split(index,40)])
    ci = lambda x: np.percentile(x,[2.5,97.5]).tolist()
    ranked = np.round(delta.mean(1),9)
    practical = np.round(delta,9)
    flat_a, flat_b = np.round(a.ravel(),9), np.sort(np.round(b.ravel(),9))
    wins = np.searchsorted(flat_b,flat_a,"left").sum()
    losses = len(flat_a)*len(flat_b)-np.searchsorted(flat_b,flat_a,"right").sum()
    return dict(seeds=n, pairs=int(delta.size), conditions_per_seed=delta.shape[1],
                paired_mean_difference=float(delta.mean()), paired_median_difference=float(np.median(delta)),
                mean_difference_ci95=ci(bootmean), median_difference_ci95=ci(bootmed),
                **wilcoxon_pratt(ranked), cliffs_delta=float((wins-losses)/(len(flat_a)*len(flat_b))),
                win=int((practical<0).sum()), tie=int((practical==0).sum()), loss=int((practical>0).sum()))


def holm(rows):
    ranked = sorted(rows,key=lambda r:r["p"])
    prev = 0.
    for i,r in enumerate(ranked):
        prev = max(prev,min(1.,(len(ranked)-i)*r["p"]))
        r["p_holm"] = prev
        r["family_size"] = len(rows)


def comparisons(exp, methods):
    ordered = []
    for target in ("coguard_g","coguard_s","coguard_strict"):
        for ref in (*REFS,"rollout_mpc","rescue_pause","unit_min"):
            if target in methods and ref in methods:
                ordered.append((target,ref))
    if {"coguard_g","coguard_s"} <= methods:
        ordered.append(("coguard_s","coguard_g"))
    for ab in ABLATIONS:
        for target in ("coguard_g","coguard_s"):
            if ab in methods and target in methods:
                ordered.append((ab,target))
    if exp=="exp3_multiseed":
        ordered.extend((m,"warm_start") for m in MULTISEED if m!="warm_start")
    return ordered


def tests_for(exp, rows):
    cells = organize(rows,CELL)
    pairs = defaultdict(list)
    results = []
    for cell,data in sorted(cells.items()):
        methods = {r["method"] for r in data}
        by = {(r["method"],r["seed"]):r["WT"] for r in data}
        seeds = sorted({r["seed"] for r in data})
        for a,b in comparisons(exp, methods):
            x,y = [[by[m,s] for s in seeds] for m in (a,b)]
            pairs[a,b].append((cell,seeds,x,y))
            results.append(dict(exp=exp,scope="cell",cell=dict(zip(CELL,cell)),method=a,reference=b,
                                **paired_stats(np.array(x)[:,None],np.array(y)[:,None])))
    for (a,b), group in pairs.items():
        assert all(g[1]==group[0][1] for g in group)
        x,y = (np.array([g[i] for g in group]).T for i in (2,3))
        results.append(dict(exp=exp,scope="panel",method=a,reference=b,
                            matched_cells=[dict(zip(CELL,g[0])) for g in group],**paired_stats(x,y)))
    for scope in ("cell","panel"):
        subset=[r for r in results if r["scope"]==scope]
        holm(subset)
    return results


def select_case(out, dest, rows):
    subset = [r for r in rows if r["topology"]=="hub" and r["clock"]==4.]
    by = {(r["seed"],r["method"]):r for r in subset}
    seeds=range(34000,34030)
    gain = {s:by[s,"atc_resident_rec"]["WT"]-by[s,"coguard_s"]["WT"] for s in seeds}
    median = float(np.median(list(gain.values())))
    seed = min(seeds,key=lambda s:(abs(gain[s]-median),s))
    # Decimal input WT is stored at binary64 precision. Specify the distance/tie rule exactly.
    case_dir = dest/"fig7_case_study"
    case_dir.mkdir(exist_ok=True)
    files={}
    for method in ("old_edge","occ_retry","atc_resident_rec","lns_rec","coguard_g","coguard_s"):
        r=by[seed,method]
        source=out/r["trace_path"]
        assert digest(source)==r["trace_sha256"]
        path=case_dir/f"{method}.json"
        with gzip.open(source,"rb") as first,path.open("wb") as second:
            shutil.copyfileobj(first,second)
        trace=json.loads(path.read_text())
        assert trace["metrics"]["WT"]==r["WT"] and trace["seed"]==seed and trace["method"]==method
        files[method]=dict(file=path.name,sha256=digest(path),source_sha256=digest(source),WT=r["WT"])
    info=dict(topology="hub",ms_per_unit=4.,seed=seed,median_gain=median,selected_gain=gain[seed],
              rule="min((abs((WT_ATC - WT_S) - median_gain), seed)) over all 30 original runs using binary64",
              cohort=[dict(seed=s,gain=gain[s],distance=abs(gain[s]-median)) for s in seeds], files=files)
    save(case_dir/"case_study_selection.json",info)
    return info


def multiseed(rows):
    result=[]
    for key, group in [*(organize(rows,("size","topology")).items()), (("all","all"),rows)]:
        for variant in ("g","s"):
            per_seed={str(s):float(np.mean([r["WT"] for r in group if r["method"]==f"rl_seed{s}_{variant}"]))
                      for s in (42,102,202)}
            v=list(per_seed.values())
            result.append(dict(size=key[0],topology=key[1],variant=variant,per_training_seed_mean_WT=per_seed,
                          mean_WT=float(np.mean(v)),sample_std_WT=float(np.std(v,ddof=1))))
    return result


def verify_split(rows):
    path=CKPTS/"w7_summary.json"
    expected=json.loads((CKPTS/"final_sha256.json").read_text())["source_and_report_hashes"]
    assert digest(path)==expected["w7_summary.json"]["remote"]
    w7=json.loads(path.read_text())
    conf=w7["configuration"]
    assert conf["heldout_used"] is False
    cases=[s for run in w7["training"]["runs"].values() for epoch in run for s in epoch.get("case_ids",[])]
    assert len(cases)==3*20*40 and 10600<=min(cases)<=max(cases)<11880
    old={"teacher":set(range(conf["teacher_range"][0],conf["teacher_range"][1]+1)),
         "rl_training":set(cases), "checkpoint_selection":{e[0] for e in w7["selection_panel"]},
         "validation":{r["seed"] for key in ("validation_episodes","diagnostic_episodes")
                       for r in w7[key]}}
    assert old["checkpoint_selection"]==set(conf["selections"])
    assert old["validation"]==set(conf["validation"])
    used={r["seed"] for r in rows}
    assert old["teacher"]==set(range(10000,10600)) and all(30000<=s<=39999 for s in used)
    assert all(not used.intersection(prior) for prior in old.values())
    return dict(w7_source_sha256=digest(path),w7_reported_heldout_used=conf["heldout_used"],
                w7_training_case_draws=len(cases),w8_unique_instance_seeds=len(used),
                w8_min=min(used),w8_max=max(used),w7={k:dict(unique=len(v),first=min(v),last=max(v),
                overlap_with_w8=sorted(v & used)) for k,v in old.items()})


def matched_repeats(rows):
    index={(r["exp"],r["method"],r["seed"],*(r[k] for k in CELL)):r for r in rows}
    counts=Counter()
    for row in rows:
        if row["exp"]=="exp1b_strict" and row["method"]!="coguard_strict":
            other=("exp1_main",row["method"])
        elif row["exp"]=="exp3_multiseed" and row["method"] in ("rl_seed202_g","rl_seed202_s"):
            other=("exp3_ablation","coguard_"+row["method"][-1])
        else:
            continue
        ref=index[(*other,row["seed"],*(row[k] for k in CELL))]
        for k in ("WT","makespan","RT_total","collateral_delay_A_plus","urgent_on_time_rate",
                  "commits","aborts","retries","modes"):
            assert row[k]==ref[k], (row["exp"],row["method"],row["seed"],k)
        counts[row["exp"]]+=1
    assert counts=={"exp1b_strict":500,"exp3_multiseed":400}
    return dict(identical_repeated_episodes=dict(counts),
                definition="Strict-panel legacy repeats versus main and seed-202 checkpoints versus best.")


def verify_w7_paths(out, dest):
    from .hgat_repair import CoGuardRepairPolicy
    from .instances import generate_instance
    from .simulator import simulate
    reference=out/"w7_reference/hgat_repair_w7.py"
    if not reference.is_file():
        save(dest/"w7_policy_equivalence.json",dict(status="Archived W7 baseline source unavailable"))
        return
    archived=json.loads((CKPTS/"final_sha256.json").read_text())["source_and_report_hashes"]
    assert digest(reference)==archived["hgat_repair.py"]["remote"]
    spec=importlib.util.spec_from_file_location("coguard.hgat_repair_w7",reference)
    legacy=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=legacy
    spec.loader.exec_module(legacy)
    checkpoint=str(CKPTS/"hgat_repair_best.pt")
    checks=[]
    for seed in (20001,20002,20003):
        p,q=generate_instance(seed,"medium",("balanced","hub")[seed%2])
        for stochastic,record in ((False,False),(True,False),(True,True)):
            options=dict(stochastic=stochastic,record=record,seed=seed+4321)
            visits=[]
            policies=[model(checkpoint,**options) for model in (legacy.CoGuardRepairPolicy,CoGuardRepairPolicy)]
            for model in policies:
                trace=[]
                def hook(pub,snap,timing):
                    action=model(pub,snap,timing)
                    trace.append((snap,action))
                    return action
                episode=simulate(p,q,hook)
                audit(episode.metrics,len(p.tasks))
                visits.append((trace,episode.metrics["WT"]))
            assert visits[0]==visits[1]
            a,b=policies
            assert len(a.trajectory)==len(b.trajectory)
            for (_,d1,lp1),(_,d2,lp2) in zip(a.trajectory,b.trajectory):
                assert lp1==lp2
                for f in fields(d1):
                    np.testing.assert_array_equal(getattr(d1,f.name),getattr(d2,f.name))
            if stochastic:
                assert a.rng.bit_generator.state==b.rng.bit_generator.state
            checks.append(dict(validation_seed=seed,stochastic=stochastic,record=record,
                          identical_decisions=len(visits[0][0]),identical_training_records=len(a.trajectory)))
    (dest/"w7_reference").mkdir(exist_ok=True)
    shutil.copy2(reference,dest/"w7_reference"/reference.name)
    save(dest/"w7_policy_equivalence.json",dict(status="verified",w7_source_sha256=digest(reference),checks=checks))


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def markdown(out,dest,summaries,stats,case):
    report=["# CoGuard 冻结策略留出实验", ""]
    add=report.append
    n=sum(v["episodes"] for v in summaries.values())
    add(f"九个实验面板共 {n:,} 个策略回合，另有 50 个定时剖面取样回合。"
        "每回合完成全部任务，通过事件重放审计，四类不变量违例总数均为零。")
    regression=re.search(r"Ran (\d+) tests in ([.\d]+)s\s+OK\s*$",(dest/"tests.log").read_text())
    assert regression and int(regression[1])>=46
    add(f"服务器上四个测试文件的 {regression[1]} 项回归测试全部通过，用时 {regression[2]} 秒。"
        "两个面板间的 500 个严格基线重复回合和 400 个种子 202 权重重复回合在 WT、资源时间、提交和重试等指标上逐个一致。")
    add("权重取自 W7 的 202 号训练种子、第 12 轮。20 个偶数选择种子取自 11880–11918。"
        "测试阶段固定模型、采样尺度和全部种子。S 的第一个候选为 G，其他五个候选共享一次图编码，"
        "以公开名义 WT 取最小，平局先选 G，最后确定性准入。")
    equivalent=json.loads((dest/"w7_policy_equivalence.json").read_text())
    if equivalent["status"]=="verified":
        decisions=sum(r["identical_decisions"] for r in equivalent["checks"])
        records=sum(r["identical_training_records"] for r in equivalent["checks"])
        add(f"与 W7 源码字节核对后，在三个开发验证种子上对照贪心、随机和记录训练轨迹三条路径。"
            f"{decisions} 次决策的快照与动作、各回合 WT、随机数状态及 {records} 个训练记录的条件对数似然均相同。"
            "实测范围见 [w7_policy_equivalence.json](w7_policy_equivalence.json)。")
    if (dest/"first_attempt_audit.json").exists():
        prior=json.loads((dest/"first_attempt_audit.json").read_text())
        add("")
        add("第一次运行在 Exp 2 的零等待条件触发审计停止。静态基线在种子 31020 的最后一次 guard 获取与 "
            "PREPARE 理应同刻，两种浮点乘法顺序使获取时刻迟一 ULP。问题用独立开发种子 20001 复现。"
            "执行器改为在零等待时复用同一截止时刻，原审计断言保留。随后从空结果库重跑全部面板，"
            f'第一次运行的 {prior["excluded_committed_rows"]:,} 条已提交记录全部隔离。策略、权重、测试划分和统计规则均未因此调整。'
            "记录见 [first_attempt_audit.json](first_attempt_audit.json)。")
    add("")
    add("## 主要配对结果")
    add("")
    add("总加权拖期（WT）把每项任务超过截止时间的部分乘以任务权重后求和，数值越低越好。"
        "差值按左侧方法减右侧方法计算。区间为按测试种子整块重采样的双侧 95% 百分位区间。")
    for exp,label in (("exp1_main","逻辑主矩阵"),("exp5_live_2d","二维实时实验")):
        m={r["method"]:r["mean"]["WT"] for r in summaries[exp]["methods"]}
        compare=next(r for r in stats if r["exp"]==exp and r["scope"]=="panel"
                     and r["method"]=="coguard_s" and r["reference"]=="coguard_g")
        lo,hi=compare["mean_difference_ci95"]
        add(f'{label}中，G、S、ATC、LNS 在 {compare["pairs"]} 个共同回合上的平均 WT 依次为 '
            f'{m["coguard_g"]:.2f}、{m["coguard_s"]:.2f}、{m["atc_resident_rec"]:.2f}、{m["lns_rec"]:.2f}。'
            f'S 相对 G 的平均差为 {compare["paired_mean_difference"]:+.2f}，95% CI [{lo:.2f}, {hi:.2f}]，'
            f'Holm p = {compare["p_holm"]:.3g}，逐回合胜/平/负为 {compare["win"]}/{compare["tie"]}/{compare["loss"]}。')
    add("")
    add("| Exp 1A 跨设置 | 对照 | 配对回合 | 平均差 [95% CI] | 中位差 | Holm p | Cliff δ | 胜/平/负 |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in stats:
        if r["exp"]=="exp1_main" and r["scope"]=="panel":
            lo,hi=r["mean_difference_ci95"]
            add(f'| {r["method"]} | {r["reference"]} | {r["pairs"]} | {fmt(r["paired_mean_difference"])} '
                f'[{fmt(lo)}, {fmt(hi)}] | {fmt(r["paired_median_difference"])} | {r["p_holm"]:.3g} | '
                f'{fmt(r["cliffs_delta"])} | {r["win"]}/{r["tie"]}/{r["loss"]} |')
    add("")
    add("## 实验表与审计")
    add("")
    add("| 面板 | 策略回合 | 条件数 | 按条件与策略汇总的行数 | 通过审计 | 方法平均 WT 范围 |")
    add("|---|---:|---:|---:|---:|---:|")
    for name,s in summaries.items():
        v=[a["mean"]["WT"] for a in s["methods"]]
        add(f'| {name} | {s["episodes"]} | {s["conditions"]} | {len(s["cells"])} | '
            f'{sum(c["audit_pass"] for c in s["cells"])} | {min(v):.2f}–{max(v):.2f} |')
    add("")
    add("Exp 1A 的 Rollout-MPC 只覆盖中规模、多波次的两个拓扑，与它的比较使用这 100 个共同实例。"
        "Exp 1B 五个共享机制基线按同一种子与设置重新运行。Exp 2 使用 25 个延迟/等待组合，每个组合覆盖两个拓扑。"
        "Exp 3 组件消融共用最佳权重和贪心解码。Exp 4 的五规模曲线合并 Exp 1 多波次与 Exp 4A，训练最大规模为 16 台，"
        "分段曲线的测试种子不同。两个新拓扑与对数正态时长分别使用独立面板。"
        "HGAT 在对数正态面板把未知服务时长的确定性下界设为零。")
    add("")
    add("### 三个独立 RL 种子")
    add("")
    add("| 规模 | 拓扑 | 解码 | 种子 42 / 102 / 202 平均 WT | 跨训练种子均值 ± 样本标准差 |")
    add("|---|---|---|---|---:|")
    for r in summaries["exp3_multiseed"]["across_rl_seeds"]:
        means=" / ".join(fmt(v) for v in r["per_training_seed_mean_WT"].values())
        add(f'| {r["size"]} | {r["topology"]} | {r["variant"]} | {means} | '
            f'{fmt(r["mean_WT"])} ± {fmt(r["sample_std_WT"])} |')
    add("")
    add("训练曲线保留三条原始轨迹各 21 个轮次，第 0 轮仅测量冻结热启动的选择 WT、低延迟 WT 和高延迟 WT。"
        "该轮采样 WT、奖励和熵在源记录中缺测，JSON 以 null 表示。")
    runtime=json.loads((dest/"exp4_runtime_summary.json").read_text())
    add("")
    add("## 独立串行决策时延")
    add("")
    add(f'计时前后 uptime 为 `{runtime["before"]["uptime"]}` 和 `{runtime["after"]["uptime"]}`。'
        "每规模 10 个真实首次扰动快照，两拓扑各半，每项热身一次后计时三次。GPU 0 前后同步，图构建分别清空和复用拓扑缓存。")
    add("")
    add("| 规模 | 方法 | 设备 | N | 均值 / 中位 / P95（ms） |")
    add("|---|---|---|---:|---:|")
    for r in runtime["rows"]:
        add(f'| {r["size"]} | {r["method"]} | {r["device"]} | {r["n"]} | '
            f'{fmt(r["mean"])} / {fmt(r["median"])} / {fmt(r["p95"])} |')
    live=summaries["exp5_live_2d"]
    v=live["verification"]
    add("")
    add("## 现场时钟模拟与原始轨迹")
    add("")
    add(f'共 {v["episodes"]} 次实时工厂模拟，{v["separated"]} 次协调器与执行器 PID 不同，'
        f'共 {v["distinct_pids"]} 个不同 PID。{v["exact_event_replays"]} 次逐事件精确回放通过，'
        f'{v["exact_pose_replays"]} 次逐点位姿回放通过。{v["pose_samples"]:,} 个位姿样本固定障碍碰撞数为零。'
        'A* 路径检查覆盖栅格障碍和斜向切角。实验未建模机器人之间的体积避碰。')
    add(f'开测和结束时 uptime 为 `{live["before"]["uptime"]}` 和 `{live["after"]["uptime"]}`。'
        '每组两个单线程 CPU 协调器，各自通过 OS Pipe 与独立执行器通信。')
    add("")
    add("| 回执时间 | 样本数 | 中位 ms | P95 ms |")
    add("|---|---:|---:|---:|")
    for k,r in v["timings_ms"].items():
        add(f'| {k} | {r["n"]} | {fmt(r["median"])} | {fmt(r["p95"])} |')
    add("")
    add(f'图 7 选定种子 {case["seed"]}。30 个 hub、4 ms/单位配对回合的 ATC 减 S 的 WT 改善中位数为 '
        f'{fmt(case["median_gain"])}，选定种子的改善为 {fmt(case["selected_gain"])}。六条轨迹直接解压自该次原始运行。')
    add("")
    add("逻辑时钟对方法计算时间采用预设延迟，实时模拟包含执行器滞后、IPC 与真实决策时间。"
        "W7 的 Direct-Atomic 在 INSTALL 当刻原子处理，安装至提交间隔为零。"
        "逻辑实验仍支付观测至安装的 c × 标称时长中位数，实时实验支付真实决策与 IPC 时间。"
        "共享主机负载与操作系统调度影响实时结果。记录的抵达序列可精确回放，重新运行的墙钟延迟可能变化。")
    add("")
    add("## 统计检验")
    add("")
    add("所有比较使用配对 WT。每个种子在同一面板的设置作为一个重采样块，固定随机种子 20261201 做 10,000 次抽样。"
        "均值和中位数都按配对差计算。跨设置检验使用每个种子的设置平均差，保留最多 50 个独立单位。"
        "双侧 Pratt 符号秩检验对含零差的绝对值排序，以并列平均秩计算非零差随机符号的精确分布。"
        "比较秩和胜平负时差值取 9 位小数，置信区间使用原精度。全零差取 p=1。"
        "Cliff δ 按两种方法的边际 WT 计算，正值表示左侧方法 WT 较大。")
    add("")
    add("| 面板 | 范围 | Holm 家族大小 | 校正 p < 0.05 |")
    add("|---|---|---:|---:|")
    for (exp,scope),rs in organize(stats,("exp","scope")).items():
        add(f'| {exp} | {scope} | {len(rs)} | {sum(r["p_holm"]<.05 for r in rs)} |')
    add("")
    add("每个实验的全部单条件比较组成一个 Holm 家族，跨条件比较另组成一个家族。"
        "逐项结果含原始 p、校正 p、两类统计量的区间、效应量与胜平负，见 [statistical_tests.json](statistical_tests.json)。")
    add("")
    add("## 各面板的配对结果")
    add("")
    add("| 面板 | 方法 | 对照 | 单条件平均 WT 更低的组数 | 配对平均差 [95% CI] | Holm p |")
    add("|---|---|---|---:|---:|---:|")
    for r in stats:
        if r["scope"]!="panel":
            continue
        relevant=[a for a in stats if a["scope"]=="cell" and
                  all(a[k]==r[k] for k in ("exp","method","reference"))]
        lo,hi=r["mean_difference_ci95"]
        add(f'| {r["exp"]} | {r["method"]} | {r["reference"]} | '
            f'{sum(a["paired_mean_difference"]<0 for a in relevant)}/{len(relevant)} | '
            f'{fmt(r["paired_mean_difference"])} [{fmt(lo)}, {fmt(hi)}] | {r["p_holm"]:.3g} |')
    add("")
    add("公开预测可保证 S 在同一快照的候选预测值不高于 G，实际闭环 WT 由之后的执行决定。"
        "提交率按真实事务聚合，无事务时留空。紧急按时率按紧急任务数加权。"
        "相同训练热启动和三个独立 RL 随机种子的结果分别保留。")
    for name,s in summaries.items():
        add("")
        add(f"<details><summary>{name} 全部条件和策略</summary>")
        add("")
        add("| 规模 / 拓扑 / 波次 / c / 等待 / 尾部 / 时钟 | 策略 | N | 平均 WT | 紧急按时率 | 完工时间 | RT | A+ | 提交率 |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in s["cells"]:
            namecell=" / ".join(str(r[k]) for k in CELL)
            m=r["mean"]
            add(f'| {namecell} | {r["method"]} | {r["n"]} | {fmt(m["WT"])} | {fmt(r["urgent_on_time_rate"])} '
                f'| {fmt(m["makespan"])} | {fmt(m["RT_total"])} | {fmt(m["collateral_delay_A_plus"])} '
                f'| {fmt(r["commit_rate"])} |')
        add("")
        add("</details>")
        add("")
        add(f"<details><summary>{name} 逐条件配对检验</summary>")
        add("")
        add("| 条件 | 方法 / 对照 | 均值差 [95% CI] | 中位差 [95% CI] | 原始 p / Holm p | Cliff δ | 胜/平/负 |")
        add("|---|---|---:|---:|---:|---:|---:|")
        for r in stats:
            if r["exp"]!=name or r["scope"]!="cell":
                continue
            namecell=" / ".join(str(r["cell"][k]) for k in CELL)
            lo,hi=r["mean_difference_ci95"]
            ml,mh=r["median_difference_ci95"]
            add(f'| {namecell} | {r["method"]} / {r["reference"]} | {fmt(r["paired_mean_difference"])} '
                f'[{fmt(lo)}, {fmt(hi)}] | {fmt(r["paired_median_difference"])} [{fmt(ml)}, {fmt(mh)}] | '
                f'{r["p"]:.3g} / {r["p_holm"]:.3g} | {fmt(r["cliffs_delta"])} | '
                f'{r["win"]}/{r["tie"]}/{r["loss"]} |')
        add("")
        add("</details>")
    add("")
    add("## 复现")
    add("")
    add("Run the following commands from the code/ directory with single-threaded CPU/BLAS settings:"
        "nice 为 10，GPU 可见集为 PCI 顺序的 0，只使用 RTX 2080 Ti，分配器上限为该卡的 20%。"
        "两个实时协调器各自在单线程 CPU 上 fork 执行器。每次实际回合均检查进程身份并精确重放。")
    add("")
    add("```sh")
    add("export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0")
    add("export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1")
    add("export W7_CHECKPOINT=../outputs/hgat_repair_v1/hgat_repair_best.pt")
    add("mkdir -p ../outputs/pub_exp_20261201")
    add("nice -n 10 python -c 'import torch, unittest; torch.set_num_threads(1); torch.set_num_interop_threads(1); "
        "torch.cuda.set_per_process_memory_fraction(.2, 0); unittest.main(module=None, "
        'argv=["unittest","discover","-s","coguard/tests","-v"])\' > ../outputs/pub_exp_20261201/tests.log 2>&1')
    add("for stage in runtime logical live analysis; do")
    add('  nice -n 10 python -m coguard.run_publication_experiments "$stage" --workers 4 --max-live-concurrent 2 || break')
    add("done")
    add("```")
    add("")
    add("每个面板的 CSV 保留逐回合指标和审计计数，JSON 保留按条件及方法的汇总。"
        "运行环境、权重 SHA-256 和输入源码指纹见 [run_provenance.json](run_provenance.json)，"
        "源文件与证据包可由 [manifest.sha256](manifest.sha256) 逐项核验。")
    (dest/"publication_report.md").write_text("\n".join(report)+"\n")


def summarize(out):
    dest=out/"publication"
    dest.mkdir(exist_ok=True)
    expected={c.key() for c in design()}
    with db_open(out) as db:
        raw=dict(db.execute("SELECT id,row FROM episodes"))
    if raw.keys()!=expected:
        raise ValueError(f"Design mismatch: {len(expected-raw.keys())} missing, {len(raw.keys()-expected)} extra")
    rows=[json.loads(raw[k]) for k in sorted(raw)]
    for r in rows:
        audit(r, PRESETS[r["size"]][2])
    save(dest/"seed_split_verification.json",verify_split(rows))
    save(dest/"matched_repeat_verification.json",matched_repeats(rows))
    verify_w7_paths(out,dest)
    original=out/"attempt1_before_clock_fix"
    if original.exists():
        import sqlite3
        with sqlite3.connect(f"file:{original}/episodes.sqlite3?mode=ro",uri=True) as old:
            count=old.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        save(dest/"first_attempt_audit.json",dict(excluded_committed_rows=count,
             failure=(original/"failing_case.log").read_text().strip(),
             original_simulator_sha256=digest(original/"simulator.py"),
             corrected_simulator_sha256=digest(Path(__file__).with_name("simulator.py")),
             audit_sha256=digest(Path(__file__).with_name("audit.py")),
             protocol="All final episodes rerun in a new database after zero-wait clock correction."))
    summaries, tests = {}, []
    for exp in BANDS:
        part=[r for r in rows if r["exp"]==exp]
        cells=organize(part,(*CELL,"method"))
        methods=organize(part,("method",))
        s=dict(episodes=len(part),conditions=len(organize(part,CELL)),seed_range=[BANDS[exp][0],sum(BANDS[exp])-1],
               cells=[dict(zip((*CELL,"method"),k),**summary(g)) for k,g in sorted(cells.items())],
               methods=[dict(method=k[0],**summary(g)) for k,g in sorted(methods.items())])
        if exp=="exp3_multiseed":
            s["across_rl_seeds"]=multiseed(part)
        if exp=="exp5_live_2d":
            for group in s["cells"]:
                group["verification"]=live_verification(cells[tuple(group[k] for k in (*CELL,"method"))])
            for r in part:
                assert digest(out/r["trace_path"])==r["trace_sha256"]
            s.update(verification=live_verification(part),before=json.loads((out/"live_before.json").read_text()),
                     after=json.loads((out/"live_after.json").read_text()))
            case=select_case(out,dest,part)
        if exp=="exp4_scalability":
            combined=[r for r in rows if r["method"] in NINE and r["disturbance"]=="multi_wave"
                      and r["exp"] in ("exp1_main","exp4_scalability")]
            s["five_scale_curve"]=[dict(size=k[0],robots=PRESETS[k[0]][0],topology=k[1],method=k[2],**summary(g))
                                  for k,g in organize(combined,("size","topology","method")).items()]
            assert len(s["five_scale_curve"])==90
        summaries[exp]=s
        save(dest/f"{exp}_summary.json",s)
        dump_csv(dest/f"{exp}_episodes.csv",part)
        tests.extend(tests_for(exp,part))
    save(dest/"exp4_unseen_summary.json",{k:summaries[k] for k in ("exp4_unseen_topo","exp4_lognormal")})
    save(dest/"statistical_tests.json",dict(outcome="WT. Negative mean/median difference or delta favors left method.",
         bootstrap=dict(resamples=10000,seed=STAT_SEED,unit="test seed with all its matched conditions",ci="percentile"),
         wilcoxon="Two-sided exact conditional random signs with Pratt zero ranks, midranks for ties, "
                  "differences rounded to 9 decimals. Pooled test uses one mean difference per seed.",
         holm="Each (experiment, scope) is one family",cliffs_delta="P(left>right)-P(left<right), marginal WT",
         comparisons=tests))
    for name in ("run_provenance.json","exp2_rl_curves.json","exp4_runtime_summary.json","runtime_rows.json",
                 "tests.log","logical_before.json","logical_after.json","runtime_before.json","runtime_after.json",
                 "live_before.json","live_after.json"):
        shutil.copy2(out/name,dest/name)
    markdown(out,dest,summaries,tests,case)
    pkg=Path(__file__).parent
    sources=dest/"source/coguard"
    (sources/"tests").mkdir(parents=True,exist_ok=True)
    for p in [*sorted(pkg.glob("*.py")),*sorted((pkg/"tests").glob("test_*.py"))]:
        shutil.copy2(p,sources/p.relative_to(pkg))
    current=json.loads((dest/"run_provenance.json").read_text())["weights_and_curve"]
    assert all(digest(CKPTS/k)==v for k,v in current.items())
    save(dest/"frozen_weight_verification.json",{f:current[f] for f in FILES})
    paths=sorted(p for p in dest.rglob("*") if p.is_file() and p.name!="manifest.sha256")
    (dest/"manifest.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(dest)}\n" for p in paths))

