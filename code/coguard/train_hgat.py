"""Two-stage training and paired W1 evaluation. Run from the package parent with -m."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import platform
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import monotonic, perf_counter_ns

from .runtime_limits import configure_environment, torch_threads, worker_limits

if __name__ == "__main__":
    configure_environment()

import numpy as np
import torch

from .baselines import ca_heur, modern_action, LEGACY, MODERN
from .coguard_policy import CoGuardPolicy, neural_scores
from .actions import MODES, wire, action_portfolio
from .graph_features import build_graph, prepare
from .hgat_model import HGATGateNet, batch_graphs, export_inference, batch_advantages, TEMPERATURE
from .instances import PRESETS, Timing, generate_instance
from .simulator import simulate

BETA, LAMBDA = .08, .02
REGIMES = {"low":Timing(c=.05,w_wait=.1), "medium":Timing(), "high":Timing(c=.85,w_wait=1.3)}
CPU_POLICY = None
CPU_VERSION = None
PANEL_REFERENCE = {}


def training_case(seed, multi_wave=True):
    if not 10000 <= seed < 11880:
        raise ValueError("training seed out of partition")
    rng = random.Random(seed ^ 1275791)
    size = rng.choices(["small","intermediate","medium"],weights=[1,1,2])[0]
    topo = rng.choice(["balanced","hub"])
    timings = (*REGIMES.values(),Timing(c=rng.uniform(0,1), w_wait=rng.uniform(0,1.5),
                                        g=rng.uniform(.05,.12)))
    return (*generate_instance(seed,size,topo,"multi_wave"),timings[seed % 4])


def reward(actual, optimistic, resources):
    return ((optimistic["WT"] - actual["WT"]) / max(1., optimistic["WT"])
            + BETA * ((actual["urgent_on_time_rate"] or 0.) - (optimistic["urgent_on_time_rate"] or 0.))
            - LAMBDA * (actual["RT_total"]-optimistic["RT_total"])/max(1.,resources*optimistic["makespan"]))


def baseline_metrics(p,q,tm):
    return simulate(p,q,"ca_optimistic",tm,collect_pairs=False).metrics


def rollout_targets(public, snap, choices, rng):
    """Instrument the unmodified public MPC forks in a single-threaded CPU worker.

    The simulator's generator owns every public duration draw and common-random-
    number pairing. Observing the finished fork avoids running it twice.
    """
    from unittest.mock import patch
    from . import simulator
    urgent = [i for i,w in enumerate(snap.weights) if w >= 10]
    details = []
    class MeasuredFloor(simulator.Floor):
        def guard(self, resources, category):
            for r in resources:
                self.acquired.setdefault(r,self.now)
            super().guard(resources,category)

        def close(self, committed):
            self.rt += sum(self.now-start for start in self.acquired.values())
            self.acquired.clear()
            super().close(committed)

        def run(self):
            self.rt, self.acquired = 0., {}
            super().run()
            ontime = sum(self.finishes[i] <= snap.deadlines[i]+1e-9 for i in urgent)
            details.append((ontime/max(1,len(urgent)), self.rt,max(self.finishes)))

    with patch.object(simulator,"Floor",MeasuredFloor):
        wt = np.asarray(simulator.rollout_costs(public,snap,choices,rng,k=8))
    urgent_rate, rt, cmax = np.mean(np.asarray(details).reshape(8,len(choices),3),axis=0).T
    fleet = len(public.robots)+len(public.stations)
    adv = (wt[0]-wt)/max(1.,wt[0]) + BETA*(urgent_rate-urgent_rate[0])
    adv -= LAMBDA*(rt-rt[0])/max(1.,fleet*cmax[0])
    return adv.astype(np.float32), np.stack((wt,urgent_rate,rt,cmax),axis=1)


PROPOSAL = None


@torch.inference_mode()
def teacher_case(seed):
    global PROPOSAL
    if not 10000 <= seed <= 11199:
        raise ValueError("teacher seed out of partition")
    if PROPOSAL is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(677)
            PROPOSAL = HGATGateNet().eval()
    public, private, timing = training_case(seed)
    behavior = random.Random(seed ^ 54317)
    observations = []
    last, retry = None, 0
    def trace(pub,snap,tm):
        nonlocal last,retry
        identity = (snap.epoch,snap.deadlines,snap.weights)
        retry = min(retry+1,tm.max_retries) if last and identity==last[0] and snap.now>last[1] else 0
        last = (identity,snap.now)
        plan, frame = prepare(pub,snap,tm)
        if plan == snap.plan:
            return plan,"none",(),tm
        graph = build_graph(pub,snap,plan,tm,frame,retry)
        scores = neural_scores(PROPOSAL,graph,"cpu")
        portfolio = action_portfolio(graph,pub,snap,plan,tm,frame,scores)
        actions = [wire(snap,plan,tm,*x) for x in portfolio.choices]
        public_rng = random.Random(91373 + 65537*snap.epoch + int(snap.now*1000))
        target, metrics = rollout_targets(pub,snap,actions,public_rng)
        observations.append((seed,graph,portfolio,target,metrics))
        if behavior.random() < .4:
            return actions[int(target.argmax())]
        modes = sorted({x[0] for x in portfolio.choices})
        mode = behavior.choice(modes)
        return behavior.choice([a for a,x in zip(actions,portfolio.choices) if x[0]==mode])
    episode = simulate(public,private,trace,timing,collect_pairs=False)
    decisions = [(e["wave"],e["retry"]) for e in episode.events if e["event"]=="DECISION"]
    return observations,decisions


def worker_init():
    torch_threads()


def cpu_policy(checkpoint, token, seed=None):
    global CPU_POLICY, CPU_VERSION
    if CPU_VERSION != (str(checkpoint),token):
        CPU_POLICY = CoGuardPolicy(checkpoint,record=True)
        CPU_VERSION = (str(checkpoint),token)
    CPU_POLICY.reset()
    CPU_POLICY.rng = None if seed is None else np.random.default_rng(seed)
    return CPU_POLICY


def roll_case(args):
    seed, checkpoint, version, draw = args
    if not 11200 <= seed < 11880:
        raise ValueError("PPO seed out of partition")
    p,q,tm = training_case(seed, multi_wave=True)
    policy = cpu_policy(checkpoint,version,draw)
    policy.record = draw is not None
    result = simulate(p,q,policy,tm,collect_pairs=False).metrics
    ret = reward(result,baseline_metrics(p,q,tm),len(p.robots)+len(p.stations))
    return seed,ret,policy.trajectory


def selection_case(args):
    seed,topo,regime,method,checkpoint,version = args
    if not 11880 <= seed < 11920:
        raise ValueError("selection panel must remain in its training subsplit")
    p,q = generate_instance(seed,"medium",topo,"multi_wave")
    if method=="coguard":
        policy = cpu_policy(checkpoint,version)
        policy.ablation,policy.record = "full",False
    else:
        policy = method
    result = simulate(p,q,policy,REGIMES[regime],collect_pairs=False)
    counts = Counter(x["mode"] for x in policy.history) if method=="coguard" else {}
    return result.metrics["WT"],dict(counts)


PANEL = [(s,t,r) for s in range(11880,11920,2) for t in ("balanced","hub") for r in REGIMES]


def panel_result(pool,checkpoint,version,refs):
    rows = pool.map(selection_case,[(*p,"coguard",str(checkpoint),version) for p in PANEL],chunksize=1)
    settings = {}
    for regime in REGIMES:
        for topo in ("balanced","hub"):
            ids = [i for i,(_,t,r) in enumerate(PANEL) if (t,r)==(topo,regime)]
            counts = sum((Counter(rows[i][1]) for i in ids),Counter())
            settings[regime+"/"+topo] = dict(
                gain=float(np.mean([refs["ca_optimistic"][i]-rows[i][0] for i in ids])),
                mpc_gain=float(np.mean([refs["ca_optimistic"][i]-refs["ca_rollout_mpc"][i] for i in ids])),
                WT=float(np.mean([rows[i][0] for i in ids])),modes=dict(counts))
    gain = float(np.mean([s["gain"] for s in settings.values()]))
    mpc_gain = float(np.mean([s["mpc_gain"] for s in settings.values()]))
    modes = sum((Counter(s["modes"]) for s in settings.values()),Counter())
    return dict(selection_gain=gain,mpc_gain=mpc_gain,capture=gain/mpc_gain if mpc_gain>0 else None,
                selection_by_setting=settings,modes=dict(modes),selection_WT=[r[0] for r in rows])


def evaluate_case(args):
    seed, topo, regime, method, checkpoint, version, pairs = args
    if not 20000 <= seed <= 20019:
        raise ValueError("validation seed out of partition")
    p,q = generate_instance(seed,"medium",topo,"multi_wave")
    learned = method in ("coguard", "coguard_no_reconcile")
    if learned:
        ctrl = cpu_policy(checkpoint,version)
        ctrl.ablation = "no_reconcile" if method == "coguard_no_reconcile" else "full"
        ctrl.record = False
    elif method in MODERN:
        labels = []
        def ctrl(public, snap, timing):
            return modern_action(method, public, snap, timing, record=labels.append)
    else:
        ctrl = method
    episode = simulate(p,q,ctrl,REGIMES[regime],collect_pairs=pairs)
    history = ctrl.history if learned else []
    if learned:
        counts = Counter(x["mode"] for x in history)
    elif method in MODERN:
        counts = Counter(labels)
    else:
        counts = Counter(e["mode"] for e in episode.events if e["event"] == "DECISION")
    return dict(seed=seed,topology=topo,regime=regime,policy=method,**episode.metrics,
                structured_modes=dict(counts),
                scorer_ms=[x["scorer_ms"] for x in history if x["mode"]!="none" and "scorer_ms" in x],
                neural_ms=[x["neural_ms"] for x in history if x["mode"]!="none"],
                feature_ms=[x["feature_ms"] for x in history if x["mode"]!="none"])


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(model,path,**meta):
    target = path.with_suffix(".partial")
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save(dict(model=state,inference_kernel=export_inference(state),**meta),target)
    target.replace(path)


def json_save(path,obj):
    target = path.with_suffix(".partial")
    target.write_text(json.dumps(obj,allow_nan=False,indent=2)+"\n")
    target.replace(path)


def pad_vectors(values, padding=0.):
    return torch.nn.utils.rnn.pad_sequence(values,batch_first=True,padding_value=padding)


def logdist(vectors):
    logits = pad_vectors(vectors,-torch.inf)/TEMPERATURE
    valid = torch.isfinite(logits)
    logs = torch.log_softmax(logits,-1).masked_fill(~valid,0.)
    return logs, logs.exp()*valid, valid


def proposal_objective(model,out,rows,device):
    """Fit the proposal readouts within each feasible mode/budget from the same
    public advantages. Detached encoder states isolate this auxiliary optimizer
    signal from the specified advantage-distillation objective."""
    tasks,resources = out.tasks.detach(),out.resources.detach()
    trims = model.trim(tasks).flatten()
    guard = model.guard(resources).flatten()
    keys,queries = model.guard_key(resources),model.task_query(tasks)
    offset = out.batch.offsets
    owners, resource_ids, groups, trims_ids, trim_pos, cuts, labels = [], [], [], [], [], [], []
    lengths = []
    for b,(_,g,p,target,_) in enumerate(rows):
        nr = len(g.robot)
        categories = defaultdict(list)
        for j,(mode,ts,gs) in enumerate(p.choices):
            if ts or gs:
                categories[mode,len(gs)].append(j)
        for ids in categories.values():
            if len(ids)<2:
                continue
            lengths.append(len(ids))
            labels.extend(target[ids])
            for j in ids:
                _,ts,gs = p.choices[j]
                index = len(cuts)
                cuts.append(len(gs) or 1)
                if ts:
                    trim_pos.append(index)
                    trims_ids.append(offset[b,0]+ts[0])
                else:
                    for r in gs:
                        owners.append(b)
                        groups.append(index)
                        resource_ids.append(offset[b,1]+r if r<nr else offset[-1,1]+offset[b,2]+r-nr)
    # Each graph supplies at most one trim. Its labeled advantage directly
    # trains the saliency readout even without a second trim in the portfolio.
    trim_examples = [(offset[b,0]+ts[0],target[j]) for b,(_,_,p,target,_) in enumerate(rows)
                     for j,(_,ts,_) in enumerate(p.choices) if ts]
    trim_loss = trims.sum()*0
    if trim_examples:
        idx,truth = zip(*trim_examples)
        trim_loss = torch.nn.functional.smooth_l1_loss(
            trims[torch.tensor(idx,device=device)],torch.tensor(truth,device=device),beta=.03)
    if not cuts:
        return trim_loss
    def index(v):
        return torch.as_tensor(v,dtype=torch.long,device=device)
    qids = [np.flatnonzero(row[1].ancestors)+offset[b,0] for b,row in enumerate(rows)]
    qlen = np.array([len(v) for v in qids])
    av = queries.new_zeros((len(rows),queries.shape[1]))
    av.index_add_(0,index(np.repeat(np.arange(len(rows)),qlen)),queries[index(np.concatenate(qids))])
    av = av/index(qlen).clamp_min(1)[:,None]
    ri = index(resource_ids)
    logits = trims.new_zeros(len(cuts))
    logits.index_add_(0,index(groups),guard[ri]+(keys[ri]*av[index(owners)]).sum(1)*32**-.5)
    logits.index_add_(0,index(trim_pos),trims[index(trims_ids)])
    logits = logits/index(cuts)
    targets = torch.tensor(labels,device=device).split(lengths)
    tlog,tp,_ = logdist(targets)
    plog = torch.log_softmax(pad_vectors(logits.split(lengths),-torch.inf),-1)
    return trim_loss + (tp*(tlog-plog.masked_fill(tp==0,0.))).sum(-1).mean()


def warm_start(model,data,rng,epochs,device,seed,history,output):
    opt = torch.optim.AdamW(model.parameters(),lr=2.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-5)
    for epoch in range(1,epochs+1):
        order = rng.permutation(len(data))
        losses = []
        for k in range(0,len(order),24):
            rows = [data[j] for j in order[k:k+24]]
            out = model(batch_graphs([r[1] for r in rows],device))
            scores = batch_advantages(model,out,[r[2] for r in rows])
            targets = [torch.as_tensor(r[3],device=device) for r in rows]
            lp,_,valid = logdist(scores)
            tl,tp,_ = logdist(targets)
            kl = (tp*(tl-lp)).sum(-1).mean()
            err = torch.nn.functional.smooth_l1_loss(pad_vectors(scores),pad_vectors(targets),
                                                     reduction="none",beta=.03)
            huber = (err.sum(-1)/valid.sum(-1)).mean()
            loss = huber+.5*kl
            proposals = proposal_objective(model,out,rows,device)
            opt.zero_grad(set_to_none=True)
            (loss+proposals*.02).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append((loss.item(),kl.item(),huber.item(),proposals.item()))
        record = dict(seed=seed,stage="distill",epoch=epoch,lr=opt.param_groups[0]["lr"])
        record.update(zip(("loss","distill_kl","huber","proposal_kl"),np.mean(losses,axis=0).tolist()))
        history.append(record)
        write_history(output,history)
        print("distill",seed,epoch,round(record["loss"],5),flush=True)
        schedule.step()


@torch.inference_mode()
def calibrate_modes(model,rows,device):
    """Price three mode offsets on disjoint training episodes with observed
    eight-draw action outcomes. Minimize mean WT on the native selection scale.
    The zero offset wins objective ties and optimistic always has zero offset.
    """
    scores,modes,gains = [],[],[]
    for i in range(0,len(rows),24):
        chunk = rows[i:i+24]
        out = model(batch_graphs([r[1] for r in chunk],device))
        for r,q in zip(chunk,batch_advantages(model,out,[r[2] for r in chunk])):
            scores.append(q.cpu().numpy())
            modes.append([m for m,_,_ in r[2].choices])
            gains.append(r[4][0,0]-r[4][:,0])
    shape = (len(scores),max(map(len,scores)))
    raw = np.full(shape,-np.inf)
    mode = np.zeros(shape,dtype=int)
    gain = np.zeros(shape)
    for i,(q,m,w) in enumerate(zip(scores,modes,gains)):
        raw[i,:len(q)],mode[i,:len(q)],gain[i,:len(q)] = q,m,w
    ids = np.arange(len(scores))
    def value(offset):
        chosen = (raw+np.take(offset,mode)).argmax(axis=1)
        return float(gain[ids,chosen].mean())
    zero = (0.,)*4
    initial = best = value(zero)
    best_offset = zero
    # Predefined grid in units of teacher temperature. This is fit only on
    # labels from the withheld one-in-six teacher episodes, never the panel.
    from itertools import product
    grid = [v*TEMPERATURE for v in (0,-.5,.5,-1,1,-2,2,-4)]
    for bias in product(grid,repeat=3):
        offset = (0.,*bias)
        score = value(offset)
        if (score,-sum(v*v for v in offset))>(best,-sum(v*v for v in best_offset)):
            best,best_offset = score,offset
    model.mode_offset.copy_(torch.tensor(best_offset,device=device))
    return dict(rows=len(rows),offset=best_offset,unadjusted_WT_gain=initial,adjusted_WT_gain=best)


def update_ppo(model,reference,opt,episodes,rng,device):
    rows = [(g,p,j,lp,v,ret) for _,ret,traj in episodes for g,(p,j),lp,v in traj]
    adv = np.array([r[5]-r[4] for r in rows])
    adv = (adv-adv.mean())/(adv.std()+1e-6)
    stats = []
    for _ in range(3):
        order = rng.permutation(len(rows))
        for start in range(0,len(rows),24):
            ids = order[start:start+24]
            chunk = [rows[i] for i in ids]
            graphs = batch_graphs([r[0] for r in chunk],device)
            portfolios = [r[1] for r in chunk]
            out = model(graphs)
            logs,prob,_ = logdist(batch_advantages(model,out,portfolios))
            # Frozen encoder/proposal weights give the same action support for
            # behavior, target and reference, including after a PPO update.
            with torch.no_grad():
                ref,_,_ = logdist(batch_advantages(reference,out,portfolios))
            kl = (prob*(logs-ref)).sum(1).mean()
            j = torch.tensor([r[2] for r in chunk],device=device)
            ll = logs.gather(1,j[:,None]).squeeze(1)
            old, target = (torch.tensor([r[k] for r in chunk],device=device,dtype=torch.float32) for k in (3,5))
            advantage = torch.as_tensor(adv[ids],device=device,dtype=torch.float32)
            ratio = (ll-old).clamp(-15,15).exp()
            actor = -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            loss = actor + .4*(out.value-target).square().mean()+.08*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.6)
            opt.step()
            stats.append((loss.item(),((ratio-1).abs()>.2).float().mean().item(),kl.item()))
    return np.mean(stats,axis=0).tolist()


def write_history(output,history):
    json_save(output/"history.json",history)
    keys = ("seed","stage","epoch","lr","loss","distill_kl","huber","proposal_kl","reward",
            "clip_fraction","anchor_kl","selection_gain","mpc_gain","capture")
    target = output/"training_curve.partial"
    with target.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    target.replace(output/"training_curve.csv")


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["regime"],r["topology"],r["policy"]].append(r)
    summary = []
    for (regime,topo,name),group in sorted(groups.items()):
        row = dict(regime=regime,topology=topo,policy=name,episodes=len(group))
        for key in ("WT","urgent_on_time_rate","makespan","RT_total","collateral_delay_A_plus"):
            vals = [x[key] for x in group if x[key] is not None]
            row[key] = float(np.mean(vals)) if vals else None
        commits = sum(x["commits"] for x in group)
        attempts = commits+sum(x["aborts"] for x in group)
        row["commit_rate"] = commits/max(1,attempts)
        for key in ("decision_ms","neural_ms","feature_ms","scorer_ms"):
            vals = [v for x in group for v in x.get(key,())]
            row[key] = float(np.mean(vals)) if vals else None
            row[key+"_p95"] = float(np.percentile(vals,95)) if vals else None
        counts = sum((Counter(x.get("structured_modes",{})) for x in group),Counter())
        row["mode_counts"] = dict(counts)
        row["mode_fraction"] = {m:counts[m]/max(1,sum(counts.values())-counts["none"])
                                for m in dict.fromkeys((*MODES, *(k for k in counts if k != "none")))}
        row["audit_pass"] = all(x["audit_pass"] for x in group)
        summary.append(row)
    return summary


def evaluate(pool,checkpoint,version,regimes,methods=("coguard",),pairs=False):
    jobs = [(s,t,r,m,str(checkpoint),version,pairs) for s in range(20000,20020)
            for t in ("balanced","hub") for r in regimes for m in methods]
    return pool.map(evaluate_case,jobs,chunksize=1)


def run(args):
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("set CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0")
    if not (1 <= args.workers <= 4 and 1 <= args.teacher_cases <= 1200 and 1 <= args.ppo_cases <= 680):
        raise ValueError("invalid data or worker budget")
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    torch_threads()
    limits = worker_limits(args.workers)
    json_save(output/("limits_"+args.stage+".json"),limits)
    print("Resource envelope",limits,flush=True)
    if args.stage=="profile":
        profile_selection(output)
        return
    # Linux CPU workers fork before CUDA initialization, share imported code pages and never call CUDA.
    with mp.get_context("fork").Pool(limits["workers"],initializer=worker_init) as pool:
        data_path = output/"counterfactuals.pkl"
        data_meta = output/"counterfactuals.json"
        inputs = ("hgat_model","coguard_policy","actions", "audit", "baselines", "forecast", "formal", "graph_features", "instances",
                  "planner", "simulator")
        import inspect
        label_src = "".join(inspect.getsource(fn) for fn in (training_case, teacher_case, rollout_targets))
        recipe = dict(first_seed=10000, cases=args.teacher_cases,k=8,beta=BETA,lambda_rt=LAMBDA,
                      label_sha256=hashlib.sha256(label_src.encode()).hexdigest(),
                      inputs={name:hash_file(Path(__file__).with_name(name+".py")) for name in inputs})
        valid_cache = (data_path.is_file() and data_meta.is_file()
                       and json.loads(data_meta.read_text()).get("recipe") == recipe
                       and json.loads(data_meta.read_text()).get("sha256") == hash_file(data_path))
        if args.stage == "train" and not valid_cache:
            raise ValueError("run --stage data or all to generate matching counterfactuals")
        if args.stage in ("data","all") and not valid_cache:
            started = monotonic()
            data, wave_counts, episode_counts = [], Counter(), []
            for records, decisions in pool.imap(teacher_case,range(10000,10000+args.teacher_cases),chunksize=1):
                data.extend(records)
                wave_counts.update(w for w,_ in decisions)
                episode_counts.append(len(records))
                if len(episode_counts)%100==0:
                    print("teacher episodes",len(episode_counts),"states",len(data),flush=True)
            tmp = data_path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                pickle.dump(data,stream,protocol=5)
            tmp.replace(data_path)
            observed = {r[0] for r in data}
            json_save(data_meta, dict(recipe=recipe, states=len(data), actions=sum(len(v[3]) for v in data), wave_counts=dict(wave_counts),
                                      episode_state_counts=episode_counts, sha256=hash_file(data_path),
                                      missing_no_candidate=sorted(set(range(10000,10000+args.teacher_cases))-observed)))
            print("Counterfactual states",len(data),"actions",sum(len(v[3]) for v in data),
                  "seconds",round(monotonic()-started,2),flush=True)
        if args.stage == "data":
            return
        if torch.cuda.device_count() != 1 or "2080 Ti" not in torch.cuda.get_device_name(0):
            raise RuntimeError("unexpected GPU identity")
        torch.cuda.set_per_process_memory_fraction(.18,0)
        device = torch.device("cuda:0")
        if args.stage == "eval":
            final_evaluation(pool,args)
            return
        with data_path.open("rb") as stream:
            data = pickle.load(stream)
        if not data:
            raise ValueError("empty teacher dataset")
        from copy import deepcopy
        history, selected = [],[]
        refs = {}
        for name in ("ca_optimistic","ca_rollout_mpc"):
            refs[name] = [wt for wt,_ in pool.map(selection_case,
                          [(*p,name,None,0) for p in PANEL],chunksize=1)]
        json_save(output/"selection_reference.json",dict(panel=PANEL,WT=refs))
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = HGATGateNet().to(device)
            fit = [r for r in data if (r[0]-10000)%6 != 5]
            calibration = [r for r in data if (r[0]-10000)%6 == 5]
            warm_start(model,fit,rng,args.warm_epochs,device,seed,history,output)
            history[-1]["calibration"] = calibrate_modes(model,calibration,device)
            checkpoint = output/f"hgat_seed{seed}.pt"
            current = output/f"current_seed{seed}.pt"
            warm_file = output/f"stage1_seed{seed}.pt"
            save(model,warm_file,seed=seed,stage="distill",epoch=args.warm_epochs)
            panel = panel_result(pool,warm_file,(seed,"distill"),refs)
            history[-1].update(panel)
            write_history(output,history)
            best_key,best_epoch = panel["selection_gain"],0
            shutil.copyfile(warm_file,checkpoint)
            shutil.copyfile(warm_file,current)
            print("stage1 selection",seed,best_key,"MPC gain",panel["mpc_gain"],
                  "modes",panel["modes"],flush=True)
            reference = deepcopy(model).eval().requires_grad_(False)
            model.requires_grad_(False)
            model.advantage.requires_grad_(True)
            model.value.requires_grad_(True)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5)
            for epoch in range(1,args.epochs+1):
                jobs = [(int(s),str(current),(seed,epoch,"collect"),int(d)) for s,d in
                        zip(rng.choice(np.arange(11200,11880),args.ppo_cases,replace=False),
                            rng.integers(0,2**32,args.ppo_cases))]
                episodes = pool.map(roll_case,jobs,chunksize=1)
                loss,clip,kl = update_ppo(model,reference,opt,episodes,rng,device)
                save(model,current,seed=seed,stage="ppo",epoch=epoch)
                panel = panel_result(pool,current,(seed,epoch,"select"),refs)
                if panel["selection_gain"] > best_key:
                    best_key, best_epoch = panel["selection_gain"], epoch
                    shutil.copyfile(current,checkpoint)
                record = dict(seed=seed,stage="ppo",epoch=epoch,lr=opt.param_groups[0]["lr"],
                              reward=float(np.mean([e[1] for e in episodes])),
                              loss=loss,clip_fraction=clip,anchor_kl=kl,
                              rollout_seeds=[e[0] for e in episodes],**panel)
                history.append(record)
                print("PPO",seed,epoch,"train",round(record["reward"],5),"selection",round(panel["selection_gain"],3),flush=True)
                write_history(output,history)
            selected.append(dict(seed=seed,ppo_epoch=best_epoch,selection_gain=best_key,
                                 file=checkpoint.name,sha256=hash_file(checkpoint)))
        winner = max(selected,key=lambda x:x["selection_gain"])
        shutil.copyfile(output/winner["file"],output/"hgat_best.pt")
        json_save(output/"checkpoints.json",dict(checkpoints=selected,best=winner,params=sum(p.numel() for p in model.parameters()),
                  teacher_states=len(data),teacher_actions=sum(len(v[3]) for v in data),
                  config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  torch=str(torch.__version__),numpy=np.__version__,python=sys.version,platform=platform.platform(),
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),host=platform.node(),
                  reward=dict(beta=BETA,lambda_rt=LAMBDA),selection_seeds=[11880,11919],rl_training_seeds=[11200,11879]))
        if args.stage == "all":
            final_evaluation(pool,args)
    json_save(output/"limits_after.json",worker_limits(args.workers))


def final_evaluation(pool,args):
    output = args.output.resolve()
    checkpoint = output/"hgat_best.pt"
    regimes = tuple(REGIMES)
    rows = evaluate(pool, checkpoint, "final", regimes,
                    methods=(*MODERN, "coguard"), pairs=True)
    json_save(output/"validation_episodes.json",rows)
    comparisons = []
    rng = np.random.default_rng(20261130)
    for regime in regimes:
        for topo in ("balanced","hub"):
            group = [r for r in rows if r["topology"]==topo and r["regime"]==regime]
            ours = sorted((r for r in group if r["policy"]=="coguard"),key=lambda x:x["seed"])
            pairs = [(t,r) for t in (*MODERN,"coguard") for r in ("ca_optimistic","ca_heur")]
            pairs.extend(("coguard",r) for r in MODERN if ("coguard",r) not in pairs)
            for target,method in pairs:
                ours = sorted((r for r in group if r["policy"]==target),key=lambda x:x["seed"])
                ref = sorted((r for r in group if r["policy"]==method),key=lambda x:x["seed"])
                assert [r["seed"] for r in ours] == [r["seed"] for r in ref] == list(range(20000,20020))
                diff = np.array([b["WT"]-x["WT"] for x,b in zip(ours,ref)])
                ci = np.percentile(rng.choice(diff,(10000,20)).mean(1),[2.5,97.5])
                secondary = {}
                for key,sign in (("urgent_on_time_rate",1),("RT_total",-1),("collateral_delay_A_plus",-1)):
                    gain = np.array([sign*(x[key]-b[key]) for x,b in zip(ours,ref)])
                    interval = np.percentile(rng.choice(gain,(10000,20)).mean(1),[2.5,97.5])
                    secondary[key] = dict(gain=float(gain.mean()),ci95=interval.tolist())
                comparisons.append(dict(regime=regime,topology=topo,reference=method,target=target,
                                        ties=int((abs(diff)<=1e-8).sum()),losses=int((diff < -1e-8).sum()),
                                        wt_gain=float(diff.mean()),ci95=ci.tolist(),wins=int((diff>1e-8).sum()),
                                        secondary=secondary))
    summary = summarize(rows)
    json_save(output/"validation_summary.json",dict(rows=summary,paired_comparisons=comparisons))
    print("validation complete",len(rows),"episodes",flush=True)


def profile_selection(output):
    """Sequential warmed head-to-head CPU times, excluding offline pair/audit work."""
    from unittest.mock import patch
    from . import baselines
    ctrl = CoGuardPolicy(output/"hgat_best.pt")
    original = baselines.prepare
    collected,starts = [],os.getloadavg()
    for topo in ("balanced","hub"):
        for seed in range(20000,20020):
            p,q = generate_instance(seed,"medium",topo)
            order = ("coguard","ca_rollout_mpc") if seed%2 else ("ca_rollout_mpc","coguard")
            for method in order:
                if method=="coguard":
                    ctrl.reset()
                    episode = simulate(p,q,ctrl,collect_pairs=False)
                    for rec,elapsed in zip(ctrl.history,episode.metrics["decision_ms"]):
                        selected = rec["feature_ms"]+rec["neural_ms"]+rec["decode_ms"]
                        collected.append(dict(seed=seed,topology=topo,method=method,total=elapsed,
                                              selection=selected,neural=rec["neural_ms"],feature=rec["feature_ms"],
                                              active=rec["mode"]!="none"))
                else:
                    proposal = []
                    def timed(*args):
                        start = perf_counter_ns()
                        plan = original(*args)
                        proposal.append(((perf_counter_ns()-start)/1e6,plan[0]!=args[1].plan))
                        return plan
                    with patch.object(baselines,"prepare",timed):
                        episode = simulate(p,q,method,collect_pairs=False)
                    for (planner_ms,active),elapsed in zip(proposal,episode.metrics["decision_ms"]):
                        collected.append(dict(seed=seed,topology=topo,method=method,total=elapsed,
                                              selection=elapsed-planner_ms,neural=0.,feature=0.,active=active))
    summary = []
    for topo in ("balanced","hub"):
        for method in ("coguard","ca_rollout_mpc"):
            data = [r for r in collected if r["topology"]==topo and r["method"]==method]
            row = dict(topology=topo,method=method,decisions=len(data),active=sum(r["active"] for r in data))
            for k in ("total","selection","neural","feature"):
                values = [r[k] for r in data if r["active"] or k=="total"]
                row[k] = dict(mean=float(np.mean(values)),p95=float(np.percentile(values,95)))
            summary.append(row)
    json_save(output/"cpu_profile.json",dict(summary=summary,decisions=collected,
              loadavg_before=starts,loadavg_after=os.getloadavg(),torch_threads=torch.get_num_threads()))
    print("sequential matched timing",summary,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--stage",choices=("data","train","all","eval","profile"),default="all")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--teacher-cases",type=int,default=1200)
    parser.add_argument("--warm-epochs",type=int,default=16)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--ppo-cases",type=int,default=80)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,102,202])
    run(parser.parse_args())

