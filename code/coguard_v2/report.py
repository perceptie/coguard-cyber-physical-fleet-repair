"""Paired development summaries derived from atomic per-episode records."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from .evaluate_v2 import panel
from .instances_v2 import SPLITS
from .curriculum import curriculum
from .train_coguard_v2 import atomic_json

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stats(vals):
    x=np.asarray(vals,float)
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(x.max()))

def compare(rows,method,baseline):
    def group(m):
        return {(r["seed"],r["drop"]):r for r in rows if r["method"]==m}
    a,b=group(method),group(baseline)
    if not a or a.keys()!=b.keys():
        raise ValueError(f"incomplete pairing {method}/{baseline}")
    x,y=np.asarray([a[k]["WT"] for k in a]),np.asarray([b[k]["WT"] for k in a])
    u=np.mean([a[k]["urgent_on_time_rate"]-b[k]["urgent_on_time_rate"] for k in a])
    return dict(method=method,baseline=baseline,pairs=len(x),mean_wt=float(x.mean()),baseline_wt=float(y.mean()),
                change_pct=float(100*(x.mean()/y.mean()-1)),urgent_change_pp=float(100*u),
                wins=int(sum(x<y)),ties=int(sum(x==y)),losses=int(sum(x>y)))

def summarize(out):
    hist=json.loads((out/"history.json").read_text())
    assert all(len(hist["runs"][str(s)])==23 for s in (42,102,202))
    for seq in hist["runs"].values():
        for row in seq[1:]:
            assert len(row["cases"])==len(set(row["cases"]))==48 and set(row["cases"])<=set(SPLITS["rl"])
            assert {(x["case"],x["panel"]) for x in row["panel"]}=={
                (s,m) for s in SPLITS["select"] for m in ("balanced","hub","amr","wireless")}
    paths=sorted((out/"dev").glob("*.json"))
    raw=[json.loads(path.read_text()) for path in paths]
    keys=[tuple(r[k] for k in ("gate","size","topology","seed","method","drop")) for r in raw]
    assert len(keys)==len(set(keys)) and set(keys)==set(panel())
    for r in raw:
        if r["status"]!="ok":
            raise ValueError(r)
    groups=defaultdict(list)
    for r in raw:
        groups[r["gate"],r["size"],r["topology"]].append(r)
    comp={1:[],2:[],3:[],4:[]}
    for (g,size,topo),rows in sorted(groups.items()):
        methods={1:("coguard2_g","coguard2_s"),2:("coguard2_zone_g",),3:("coguard2_lease",),4:("coguard2_full",)}[g]
        for m in methods:
            bases={1:("atc_resident_rec","lns_rec","v1_"+m[-1]),2:("atc_resident_rec","greedy_rec"),
                   3:("fixed_1.5","fixed_2.5","fixed_4.0"),4:("atc_rec_lease","lns_rec_lease")}[g]
            for b in bases:
                comp[g].append(dict(size=size,topology=topo,**compare(rows,m,b)))
    wireless_by_loss=[]
    for topo in ("balanced","hub"):
        for loss in (0.,.05,.15,.25):
            rows=[r for r in raw if r["gate"]==3 and r["topology"]==topo and r["drop"]==loss]
            for base in ("fixed_1.5","fixed_2.5","fixed_4.0"):
                wireless_by_loss.append(dict(topology=topo,drop=loss,**compare(rows,"coguard2_lease",base)))
    audited=[r for r in raw if r["method"]!="naive_unbounded_archive"]
    faults={k:sum(r[k] for r in audited) for k in ("guard_bypasses","occupancy_overlaps","precedence_violations","invalid_commits")}
    zone=[r for r in raw if r["method"]=="coguard2_zone_g"]
    decisions=[d for r in zone for d in r["decisions"]]
    ztime={size:stats([d["total_ms"] for r in zone if r["size"]==size for d in r["decisions"]])
           for size in ("xxl","mega250","mega500","mega1000")}
    cov={k:sum(d[k] for d in decisions) for k in ("included","pending","urgent_included","urgent")}
    net={}
    for m in ("naive_unbounded_archive","fixed_1.5","fixed_2.5","fixed_4.0","coguard2_lease"):
        net[m]={}
        for loss in (0.,.05,.15,.25):
            rows=[r for r in raw if r["gate"]==3 and r["method"]==m and r["drop"]==loss]
            wt=[r["WT"] for r in rows if r["WT"] is not None]
            net[m][str(loss)]=dict(episodes=len(rows),hangs=sum(bool(r["hang"]) for r in rows),
                   deadlocks=sum(bool(r["deadlock"]) for r in rows),completed_costs=len(wt),
                   completed_mean_wt=float(np.mean(wt)) if wt else None)
    bounds=Counter()
    for r in audited:
        bounds.update(r.get("bound_audit",{}))
    bound_by_gate={}
    for gate in (3,4):
        for method in sorted({r["method"] for r in audited if r["gate"]==gate}):
            counts=Counter()
            for r in audited:
                if r["gate"]==gate and r["method"]==method:
                    counts.update(r.get("bound_audit",{}))
            bound_by_gate[f"{gate}/{method}"]=dict(counts)
    motion={k:sum(r[k] for r in raw if r["gate"]==4) for k in ("fixed_obstacle","vertex","edge_swap","deadlock","traffic_deadlocks","redirects")}
    prof=json.loads((out/"profile.json").read_text())
    lat={f"{a}/{b}/{c}":stats([r["ms"] for r in prof if (r["metric"],r["size"],r["device"])==(a,b,c)])
         for a,b,c in sorted({(r["metric"],r["size"],r["device"]) for r in prof})}
    passed=dict(standard=all(x["urgent_change_pp"]>0 if x["baseline"].startswith("v1_") else x["change_pct"]<0 for x in comp[1]),
        multizone=all(x["change_pct"]<0 for x in comp[2]) and cov["included"]==cov["pending"] and cov["urgent"]==cov["urgent_included"] and ztime["mega1000"]["p95"]<45 and not any(faults.values()),
        wireless=all(x["change_pct"]<0 for x in wireless_by_loss) and all(not r["deadlocks"] and not r["hangs"] for r in net["coguard2_lease"].values()) and bounds["covered_start_violations"]==0,
        combined=all(x["change_pct"]<0 for x in comp[4]) and not any(motion[k] for k in motion if k!="redirects") and bounds["lower_violations"]==0 and bounds["covered_start_violations"]==0)
    regimes={}
    for band in ("warm","rl"):
        entries=[curriculum(s,band) for s in SPLITS[band]]
        regimes[band]={k:dict(Counter(str(getattr(e,k)) for e in entries)) for k in ("size","topology","disturbance","speeds")}
        regimes[band]["wireless"]=sum(e.drop is not None for e in entries)
    checks={p.name:digest(p) for p in out.glob("coguard_v2_*.pt")}
    best=hist["best"]
    assert len(checks)==5 and checks["coguard_v2_best.pt"]==checks[f"coguard_v2_seed{best['seed']}.pt"]
    tests=(out/"unit_tests.log").read_text()
    assert "OK" in tests and "Ran " in tests
    package=Path(__file__).resolve().parent
    sources={str(p.relative_to(package)):digest(p) for p in package.rglob("*") if p.suffix in (".py",".cpp",".sh") or p.name=="AGENTS.md"}
    regression=None
    previous=out/"before_fusion"
    if previous.exists():
        fields=("WT","RT_total","urgent_on_time_rate","commits","completed")
        older=list((previous/"dev").glob("*.json"))
        disagreements=Counter()
        for path in older:
            before=json.loads(path.read_text())
            after=json.loads((out/"dev"/path.name).read_text())
            for k in fields:
                disagreements[k]+=before.get(k)!=after.get(k)
        baseline=json.loads((previous/"training_summary.json").read_text())
        regression=dict(episodes=len(older),disagreements=dict(disagreements),
                        original_burst_ms=baseline["profiles_ms"]["burst/medium/cpu"])
        if any(disagreements.values()):
            raise ValueError(f"performance refactor changed paired outcomes {dict(disagreements)}")
    return dict(regression=regression,training=dict(warm_epochs=8,warm_episodes=800,warm_loss=hist["warm_loss"],teacher_visits=hist["teacher_visits"],
                 teacher_winners=hist["teacher_winners"],rl_seeds=[42,102,202],epochs_per_seed=22,
                 episodes_per_epoch=48,samples=4,trajectories=12672,selected=best,regimes=regimes,selection_cases=20,
                 selection_rows=80,workers_used=sorted({r["workers"] for seq in hist["runs"].values() for r in seq[1:]})),
                episodes=len(raw),gate_rows=dict(Counter(r["gate"] for r in raw)),gates=passed,comparisons=comp,
                physical=motion,bound_audit=dict(bounds),bound_audit_by_gate=bound_by_gate,violations=faults,zone_latency_ms=ztime,coverage=cov,wireless=net,wireless_by_loss=wireless_by_loss,profiles_ms=lat,
                max_burst_abs_diff=max(r["max_diff"] for r in prof if r["metric"]=="burst"),unit_tests=tests.strip(),
                environment=json.loads((out/"environment.json").read_text()),checkpoints=checks,sources=sources,
                linux_kernel_sha256=digest(package/"lib_coguard_v2.so"),
                training_sources_archive_sha256=digest(out/"training_sources.tar.gz") if (out/"training_sources.tar.gz").exists() else None,
                artifacts={name:digest(out/name) for name in ("history.json","training_curve.csv","profile.json","training_source.sha256")},
                raw_rows_sha256={p.name:digest(p) for p in paths})

def markdown(s):
    t,g,c=s["training"],s["gates"],s["coverage"]
    best=t["selected"]
    lines=["# CoGuard 2.0 训练与开发集验收","",
           f"800 个训练实例完成 8 轮模仿学习，三个 RL 种子各完成 22 轮，共有 {t['trajectories']:,} 条闭环采样轨迹。20 个偶数选择种子覆盖 80 个配对工况。选中种子 {best['seed']} 第 {best['epoch']} 轮，平均归一化 WT 为 {best['selection']:.5f}。","",
           "四项门槛中，"+"，".join(k+(" 通过" if v else " 未达到全部目标") for k,v in g.items())+"。","",
           "## 架构与训练","",
           "HGAT 采用两层四头注意力、64 维隐状态。19 维任务特征使用局部最大站点待处理工时归一化松弛度，并加入站内有效截止期秩。9 维任务–机器人特征含绝对及相对行驶时间，13 维全局上下文含在线丢包率、交通膨胀与安全余量。空间分区数为 max(1, round(站数/5))。每区在同一次批量前向后选择提交方式，合并的后缀仍经全局校验。优先级先验按指定系数实现。例如紧急标记为 1、松弛度为 −1、秩为 0 且名义工时等于中位数时，先验为 2.18。其尺度与队列长度解耦，严格范围超过 ±2。","",
           "无线期限使用风险分位数与因果回执估计。二维行驶中的服务可用时刻取最早到达和停机结束两者的最大值。原生内核计算公共下界、站内秩、物理特征索引、角色掩码解码与多候选预测。","",
           f"教师取两种规则的较低 WT，共留下 {t['teacher_visits']} 个决策观测。训练目标给紧急准时率 0.28 的权重，四路回报使用留一均值优势。GPU 计算限制在 RTX 2080 Ti，单进程显存比例 0.30。训练使用速度与丢包课程，逻辑行驶模型的交通因子为 1，二维评测再按已完成路段更新交通 EMA。","",
           "## 开发集配对结果","",
           "WT 变化按同规模、同拓扑、同种子组均值计算。负值表示减少加权拖期。紧急任务准时率取配对实例的百分点差。","",
           "| 门槛 | 规模 | 拓扑 | 策略 | 基线 | 配对数 | WT 变化 | 准时率差 |","|---|---|---|---|---|---:|---:|---:|"]
    for gate,rows in s["comparisons"].items():
        for r in rows:
            lines.append(f"| {gate} | {r['size']} | {r['topology']} | {r['method']} | {r['baseline']} | {r['pairs']} | {r['change_pct']:+.2f}% | {r['urgent_change_pp']:+.2f} pp |")
    m,z=s["physical"],s["zone_latency_ms"]["mega1000"]
    lines+=["","## 物理执行、通信与时延","",
        f"分区决策覆盖 {c['included']}/{c['pending']} 个待调度行次，其中紧急任务 {c['urgent_included']}/{c['urgent']}。1,000 机器人端到端同步计算中位数 {z['p50']:.2f} ms，P95 为 {z['p95']:.2f} ms。统计包括生成动作、发布前检查和全部后缀校验。逻辑通信等待和静态拓扑建表另计。","",
        f"二维执行记录固定障碍碰撞 {m['fixed_obstacle']} 次、顶点碰撞 {m['vertex']} 次、对向边交换 {m['edge_swap']} 次、交通死锁 {m['traffic_deadlocks']} 次，接受途中改向 {m['redirects']} 次。该面板的 ATC 与 LNS 沿用固定租约及原路径，V2 使用自适应租约和途中改向，WT 差值反映整套策略。","",
        "无线面板的三种固定租约与自适应租约共用同一 V2 网络，固定期限分别为 1.5、2.5 和 4 倍中位服务时间。下表按每种丢包率的 20 个实例统计死锁。无界租约逐条重放 P3 相同种子、工况下的归档事件，重新计算 WT、资源持有和死锁。每行保存了原始轨迹 SHA-256。","",
        "| 方法 | 0% | 5% | 15% | 25% |","|---|---:|---:|---:|---:|"]
    for k,v in s["wireless"].items():
        lines.append("| "+k+" | "+" | ".join(str(x["deadlocks"]) for x in v.values())+" |")
    bound=s["bound_audit_by_gate"]["4/coguard2_full"]
    lines+=["",f"完整物理策略核对了 {bound.get('start_checks',0)} 个同一版本下的启动时刻，发现 {bound.get('lower_violations',0)} 次下界违反。实际触发非空风险集被选中守卫全部覆盖的区间有 {bound.get('covered_intervals',0)} 个。覆盖条件的经验支持限于实际触发的区间。"]
    lines+=["","## 同步微基准","",
            "| 运算 / 规模 / 设备 | 次数 | 中位数 ms | P95 ms |","|---|---:|---:|---:|"]
    for k,r in s["profiles_ms"].items():
        lines.append(f"| {k} | {r['n']} | {r['p50']:.3f} | {r['p95']:.3f} |")
    if s.get("regression"):
        regression=s["regression"]
        lines+=["",f"将五邻域解码与六候选评分连接为一次原生调用后，复跑 {regression['episodes']} 个实例，WT、总资源持有时间、紧急准时率、提交次数和完成数均逐例相同。首次共享主机测量的 burst 中位数为 {regression['original_burst_ms']['p50']:.2f} ms。"]
    lines+=["","## 复核范围","",
        f"原生五邻域角色序列与 Python 参考一致。六候选 WT 最大绝对差为 {s['max_burst_abs_diff']:.3g}。时间取自共享主机，结论限于这些生成实例及本次运行。","",
        "主开发集为 20000–20019。无线及物理面板使用 25000–25009，规模面板使用 25000–25004 和 25009。超出总授权种子范围的边界情形使用手工构造的条件检验。","",
        "窗口采用固定逻辑时钟 4 ms/单位及 2 ms 余量，实测时钟模式提交贪心解。二维模型使用固定车队速度与独立停泊位，仅在当前边的终点更新后续路径。VDA 5050 将已释放的 Base 终点定义为下一次路径更新的衔接点。本次核对覆盖该路径语义，完整消息互操作性仍待实车验证。[VDA 5050 规范](https://github.com/VDA5050/VDA5050/blob/main/VDA5050_EN.md#612-orders-and-order-update)","",
        "远端输出目录保存了逐实例原始结果、完整训练历史、独立种子权重、优化器恢复点、微基准、环境记录和文件摘要。单元测试及各组数值见 JSON。"]
    return "\n".join(lines)+"\n"

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    out=ap.parse_args().output.resolve()
    s=summarize(out)
    atomic_json(out/"training_summary.json",s)
    (out/"training_report.md").write_text(markdown(s))
