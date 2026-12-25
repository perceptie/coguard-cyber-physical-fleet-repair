"""Produce a report from exact matched rows and measured audit counts."""
from collections import Counter, defaultdict
from statistics import median
import json
import numpy as np
from .publication_suite import OUT, dump

def mean(rs,k):
    v=[r[k] for r in rs if r.get(k) is not None]
    return float(np.mean(v)) if v else None

def fmt(v):
    return "—" if v is None else f"{v:,.3f}"

def report(rows,raw,checks,selection,tests):
    lines=["# CoGuard 2.0 留出集评测","",
           f"Executed on the benchmark host: {sum(map(len,rows.values())):,} 个方法–实例回合和 {len(raw):,} 个计时重复。"
           "主权重为训练种子 102、第 22 轮，含 69,833 个参数。各对照沿用同一组实例，完整分工况数据见各实验 CSV。","",
           "`coguard_v2_best.pt` 的 SHA-256 为 `d9060a7de24ddeee1307ed15fbad540434bd84261215dbc5d38f1634a3c39b37`。"
           "V2 的训练、选模、开发和探针分区与本轮实例种子互斥。指定编号与既有 V1 评测套件的部分工况重合，因此跨版本比较共享部分实例。","",
           "标准实例的机器人速度取自 [24, 34]。默认协议参数为 c = 0.55、g = 0.075、w_wait = 0.85。相图改变 c 与 w_wait，实时实验使用 4 或 12 ms/单位的执行器时钟，窄巷道实验固定速度为 10。","",
           "| 实验 | 回合 | 不同实例种子 |","|---|---:|---:|"]
    for name,rs in rows.items():
        lines.append(f"| {name} | {len(rs):,} | {len({r['seed'] for r in rs})} |")
    def heading(title):
        lines.extend(["","## "+title,""])
    def table(cols, entries):
        lines.append("| "+" | ".join(cols)+" |")
        lines.append("|"+"|".join(["---"]*len(cols))+"|")
        for entry in entries:
            lines.append("| "+" | ".join(map(str,entry))+" |")
    def match(exp,a,b):
        item=next(x for x in tests if x["experiment"]==exp and x["scope"]=="pooled" and x["metric"]=="WT" and {x["lhs"],x["rhs"]}=={a,b})
        sign=1 if item["lhs"]==a else -1
        ci=sorted(sign*x for x in item["bootstrap95"])
        return [exp,a,b,item["finite_instances"],fmt(sign*item["paired_difference"]),f"[{fmt(ci[0])}, {fmt(ci[1])}]",f"{item['holm_p']:.4g}"]
    heading("主基准、严格校验与消融")
    lines.extend(["差值为左侧方法减去右侧方法的加权拖期（WT）。负值表示左侧方法的拖期较少。每个种子先在共同工况内取均值，再计算跨种子的配对差与区间。",""])
    pairs=[("exp1_main","coguard2_s","atc_resident_rec"),("exp1_main","coguard2_s","lns_rec"),
           ("exp1_main","coguard2_g","coguard2_s"),("exp1_main","coguard2_s","rollout_mpc"),
           ("exp1b_strict","coguard2_strict","occ_retry"),("exp1b_strict","coguard2_strict","static_d")]
    pairs += [("exp3_ablation","coguard2_g",m) for m in ("always_guard","no_learned_prio","no_learned_team","no_reconcile","no_imminence")]
    table(["实验","左侧方法","右侧方法","有效配对实例","平均 WT 差","95% CI","Holm p"],[match(*x) for x in pairs])
    main=rows["exp1_main"]
    lines.extend(["","多波扰动的平均 WT 如下。每个工况、每种方法均包含 50 个种子。"
                  "训练课程的最大规模为 24 机器人、5 站点、120 任务。32 机器人、8 站点的 large 规模在开发阶段已用另一组种子评估。",""])
    table(["规模","拓扑","ATC-Rec","LNS-Rec","CoGuard-2-G","CoGuard-2-S"],
          [[s,t,*[fmt(mean([r for r in main if (r["size"],r["topology"],r["disturbance"],r["method"])==(s,t,"multi_wave",m)],"WT"))
                    for m in ("atc_resident_rec","lns_rec","coguard2_g","coguard2_s")]]
           for s in ("small","medium","large") for t in ("balanced","hub")])
    heading("延迟与等待时间相图、训练重现性")
    rs=rows["exp2_phase_map"]
    lines.extend(["下表每格给出两种拓扑及 30 个种子的平均 WT 差（CoGuard-2-S 减 ATC-Rec）。五行对应控制延迟，五列对应提交等待时间。",""])
    waiting=(0.,.3,.6,.95,1.3)
    table(["c / w_wait",*map(str,waiting)],[[str(c),*[fmt(mean([r for r in rs if r["c"]==c and r["w_wait"]==w and r["method"]=="coguard2_s"],"WT")-
                          mean([r for r in rs if r["c"]==c and r["w_wait"]==w and r["method"]=="atc_resident_rec"],"WT")) for w in waiting]]
                          for c in (0.,.2,.4,.65,.9)])
    lines.extend(["","同一组 200 个评测实例用于比较三个独立 RL 训练种子。warm 对照使用贪心解码。下表按训练种子的平均 WT 计算样本标准差。",""])
    table(["策略","seed 42","seed 102","seed 202","平均值","样本 SD"],[[mode,*[fmt(checks["multiseed"][f"{mode}/all/all"]["training_seed_mean_WT"][str(s)]) for s in (42,102,202)],
            fmt(checks["multiseed"][f"{mode}/all/all"]["mean"]),fmt(checks["multiseed"][f"{mode}/all/all"]["sample_SD"])] for mode in ("g","s")])
    heading("无线丢包与有界租约")
    lines.extend(["每种方法运行 240 回合。四类报文独立丢失，送达延迟均匀分布于 0.02m 至 0.45m，时钟偏差上界为 0.04m，其中 m 为实例的任务工时中位数。"
                  "波提交率按已提交波数除以总波数，恢复率按重试成功的波数除以至少一次失败的波数。存在未释放锁的回合按预设观察截止时刻计算 WT 下界与占用时间。",""])
    table(["方法","挂起","协议死锁","波提交率 %","失败后恢复率 %","平均有限 WT","挂起 WT 下界均值","有限 RT 均值"],
          [[m,v["hangs"],v["deadlocks"],fmt(v["commit_pct"]),fmt(v["recovery_pct"]),fmt(v["finite_WT"]["mean"]),
            fmt(v["censored_WT_lower"]["mean"]),fmt(v["RT_total"]["mean"])] for m,v in checks["wireless_by_method"].items()])
    b=checks["wireless_bounded"]
    lines.extend(["",f"在 {b['episodes']:,} 个有界租约回合中，挂起 {b['hangs']} 次，协议死锁 {b['deadlocks']} 次，"
                  f"全局事件回放记录的安全违规合计 {sum(b['safety'].values())} 次。"
                  f"租约范围内执行了 {b['lease_bound_audit']['start_checks']:,} 次启动下界检查，记录 {b['lease_bound_audit']['lower_violations']} 次下界违规，"
                  f"已覆盖区间内的启动违规为 {b['lease_bound_audit']['covered_start_violations']} 次。固定租约与自适应租约均使用冻结 V2 权重。"])
    lines.append("")
    table(["无期限对照丢包率","回合","协议死锁","有限 WT 样本","挂起 WT 下界均值"],
          [[p,v["episodes"],v["deadlocks"],v["finite_WT"]["n"],fmt(v["censored_WT_lower"]["mean"])]
           for p,v in checks["naive_by_loss"].items()])
    heading("规模、未见拓扑与长尾迁移")
    mega=[r for r in rows["exp5_mega_scaling"] if r["size"]=="mega1000"]
    table(["1,000 机器人方法","回合","完成任务","平均 WT","紧急覆盖","待处理覆盖","ATC 预算耗尽","安全违规"],
        [[m,v["episodes"],v["completed_tasks"],fmt(mean([r for r in mega if r["method"]==m],"WT")),f"{v['urgent_included']}/{v['urgent']}" if "urgent" in v else "—",
          f"{v['included']}/{v['pending']}" if "pending" in v else "—",v["budget_timeouts"],sum(v["safety"].values())]
         for m,v in checks["mega1000"].items()])
    lines.append("")
    table(["实验","左侧方法","右侧方法","有效配对实例","平均 WT 差","95% CI","Holm p"],
          [match(exp,"coguard2_s","atc_resident_rec") for exp in ("exp5_unseen_topo","exp5_lognormal")])
    lines.extend(["","Exp 5D 在逻辑池与实时对结束后，按规模顺序使用单线程 CPU 和同步 GPU 0 计时。每个方法、设备和快照先预热，再测三次。"
                  "总时长含一次决策和同一快照上的一次全局后缀校验。分项毫秒值见 `exp5_runtime_episodes.csv`，负载记录见 `exp5_runtime_uptime.json`。","",
                  f"计时重复的状态分布为 {dict(Counter(r['status'] for r in raw))}。共享主机的后台负载见各规模采样记录。"])
    def rt_med(s,m,d):
        vs=[r["total_ms"] for r in raw if (r["size"],r["method"],r["device"],r["status"])==(s,m,d,"ok")]
        return fmt(median(vs)) if vs else "—"
    lines.append("")
    timed=(("coguard2_g","cpu"),("coguard2_g","cuda:0"),("coguard2_zone_g","cpu"),("coguard2_zone_g","cuda:0"),("coguard2_zone_s","cuda:0"))
    table(["规模","G CPU","G GPU 0","Zone-G CPU","Zone-G GPU 0","Zone-S GPU 0"],
          [[s,*[rt_med(s,m,d) for m,d in timed]] for s in ("small","medium","large","xl","xxl","mega250","mega500","mega1000")])
    heading("实时双进程")
    lv=checks["live"]
    lines.extend([f"{lv['distinct_pid_pairs']}/{lv['episodes']} 个回合的协调器和执行器 PID 不同，"
                  f"{lv['events_replayed']} 个通过事件逐项回放，{lv['poses_replayed']} 个通过二维位姿回放，共核验 {lv['pose_samples']:,} 个位姿，障碍碰撞 {lv['obstacle_collisions']} 次。"
                  f"Anytime 发起 {lv['attempts']} 次搜索，实测结束时刻落在认证窗口内的有 {lv['certified_bursts']} 次，其作用范围内发生 {lv['certified_races']} 次在搜索中启动任务的竞态。"
                  f"超出认证窗口的搜索观察到 {lv['uncertified_races']} 次在搜索中启动任务。",""])
    table(["所有实时回执（ms）","样本数","中位数","P95"],[[k,v["n"],fmt(v["median"]),fmt(v["p95"])] for k,v in lv["timing"].items()])
    fused=[x for r in rows["exp6_live_clock"] for x in r.get("full_search_burst_ms",[])]
    if fused:
        lines.extend(["",f"CoGuard-2-S 的 {len(fused):,} 次融合搜索实测中位数为 {np.median(fused):.3f} ms，P95 为 {np.percentile(fused,95):.3f} ms。"])
    heading("窄巷道与重载 AMR")
    lines.extend(["40 × 40 栅格含单格和双格门洞，单格长 2.5 m，所有机器人速度均为 10 m/仿真时间单位。"
                  "控制报文及重定向订单均以 10% 概率丢失，泊位按站点和机器人分别建模。",""])
    table(["方法","机器人步数","固定/顶点/换边碰撞","交通死锁","协议死锁","下界违规/检查","执行重定向"],
          [[m,f"{v['robot_steps']:,}",f"{v['fixed_obstacle']}/{v['vertex']}/{v['edge_swap']}",v["traffic_deadlocks"],
            v["protocol_deadlocks"],f"{v['outage_lower_violations']}/{v['outage_start_checks']}",v["redirects"]]
           for m,v in checks["coupled"].items()])
    rs=rows["exp7_coupled_narrow_aisle"]
    lines.extend(["",f"六种方法累计 {sum(r['robot_steps'] for r in rs):,} 个机器人–仿真步，含停驻和工作站内时段。逐轨迹回放覆盖 {sum(r['grid_vertex_samples'] for r in rs):,} 个通行栅格的时空顶点。",""])
    table(["规模","拓扑","ATC 固定租约 WT","LNS 固定租约 WT","关闭重定向 WT","完整方法 WT"],
          [[s,t,*[fmt(mean([r for r in rs if (r["size"],r["topology"],r["method"])==(s,t,m)],"WT"))
                    for m in ("atc_rec_lease","lns_rec_lease","coguard2_no_redirect","coguard2_full")]]
           for s in ("medium","large") for t in ("balanced","hub")])
    lines.append("")
    for topo,v in selection.items():
        if v["selected"] is None:
            lines.append(f"- medium/{topo} 没有执行过重定向的合格种子。")
        else:
            lines.append(f"- medium/{topo} 的 {v['eligible']} 个合格种子中，中位收益为 {fmt(v['median'])}，选中 {v['selected']}，其收益为 {fmt(v['selected_gain'])}。")
    heading("方法与证据边界")
    lines.extend(["- 源码和环境散列、冻结权重标识、完整方法网格与主机负载均随包归档。逻辑质量评估使用 CPU，GPU 0 参与独立计时。"
                  "逻辑大规模 ATC-Rec 每次决策限时 10 秒，超时保留原计划，逐回合记录次数。",
                  "- 实时窗口使用执行器共享的单调时钟，核对搜索实际起止时刻、受影响任务和开始事件。未认证的搜索同样记录。"
                  "窄巷道采用耦合的离散时间空间预留与模拟丢包、重定向回执。图 8 文件记录实际仿真轨迹和可替换的剩余路径。",
                  "- 全部配对检验使用固定种子 20261201、10,000 次种子块重抽样，报告百分位区间、双侧 Pratt–Wilcoxon 检验、Cliff’s δ 及胜平负。"
                  "每一实验与指标组合内，全部工况和汇总对比共同构成 Holm 校正族。缺失最终 WT 的回合另列删失下界与死锁指标。",
                  "- 原始模拟结果、置信区间和安全计数描述这次合成仿真测试。真实无线链路、实际车体和现场部署需要单独验证。"])
    heading("复现入口")
    lines.extend(["远端项目根目录下，冻结 V2 权重位于 `outputs/coguard_v2_train/`，V1 对照权重位于 `outputs/hgat_repair_v1/`。"
                  "按归档的源文件散列核对依赖后使用同一解释器。复算时将 COGUARD_OUTPUT 指向独立输出目录。","",
                  "```sh","export PYTHONPATH=$PWD/outputs/pub_v2_20261201/runner:$PWD/src",
                  "export COGUARD_TRAINING=$PWD/outputs/coguard_v2_train",
                  "export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0",
                  "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1",
                  "export PYTHONDONTWRITEBYTECODE=1","mkdir -p \"$COGUARD_OUTPUT\"",
                  "for stage in preflight logical wireless live runtime analysis","do",
                  '  nice -n 5 "$COGUARD_PYTHON" -B -um coguard_v2.publication_suite "$stage" --workers 8 || break',
                  "done","```"])
    (OUT/"publication_report_v2.md").write_text("\n".join(lines)+"\n")
    curve=OUT/"exp2_rl_curves.json"
    data=json.loads(curve.read_text())
    h=data["history"]
    cleaned=[]
    for seed,rs in h["runs"].items():
        for r in rs:
            panel=r.get("panel",h["warm_panel"])
            cleaned.append(dict(seed=int(seed),epoch=r["epoch"],selection=r["selection"],
                by_regime={g:float(np.mean([x["normalized"] for x in panel if x["panel"]==g])) for g in sorted({x["panel"] for x in panel})},
                sample_WT=r.get("sample_wt"),reward=r.get("reward"),entropy=r.get("entropy")))
    assert len(cleaned)==69
    data["rows"]=cleaned
    dump(curve,data)
