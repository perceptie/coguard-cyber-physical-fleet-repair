"""W7 paired-episode training, selection and evaluation on the W1 executor."""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import platform
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

from .runtime_limits import configure_environment, torch_threads, worker_limits

if __name__ == "__main__":
    configure_environment()

import numpy as np
import torch
from .instances import Timing, generate_instance
from .lns_baseline import atc_resident_rec, dynamic_rec, greedy_rec, lns_rec
from .simulator import simulate

REGIMES = {"low": Timing(c=.05, w_wait=.1), "medium": Timing(), "high": Timing(c=.85, w_wait=1.3)}
TOPO = ("balanced", "hub")
PANEL = [(s, t, r) for s in range(11880, 11920, 2) for t in TOPO for r in REGIMES]
METHODS = ("no_update", "rescue_pause", "old_edge", "static_d", "occ_retry", "greedy_rec",
           "atc_resident_rec", "lns_rec", "coguard_g", "coguard_s", "direct_atomic")
BASELINES = {"greedy_rec": greedy_rec, "atc_resident_rec": atc_resident_rec, "lns_rec": lns_rec}


def training_case(seed):
    if not 10000 <= seed < 11880:
        raise ValueError("outside training band")
    rng = random.Random(seed ^ 716931)
    size = rng.choice(("small", "intermediate", "medium"))
    topo = rng.choice(TOPO)
    disturbance = rng.choice(("single_wave", "multi_wave"))
    tm = (tuple(REGIMES.values()) + (Timing(c=rng.uniform(0, .9), g=rng.uniform(.05, .12),
                                             w_wait=rng.uniform(0, 1.4)),))[seed % 4]
    return (*generate_instance(seed, size, topo, disturbance), tm)


def teacher(seed):
    if not 10000 <= seed < 10600:
        raise ValueError("teacher seed")
    p, q, tm = training_case(seed)
    trials = []
    for ctrl in (atc_resident_rec, dynamic_rec):
        visits = []
        def trace(public, snap, timing):
            action = ctrl(public, snap, timing)
            visits.append((snap, action[:3]))
            return action
        metrics = simulate(p, q, trace, tm, collect_pairs=False).metrics
        trials.append((metrics["WT"], visits))
    winner = min(range(2), key=lambda j: trials[j][0])
    return seed, p, tm, trials[winner][1], winner, [trial[0] for trial in trials]


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def collect_teachers(output, pool):
    path = output / "teacher.pkl"
    if not path.exists():
        rows = pool.map(teacher, range(10000, 10600))
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fp:
            pickle.dump(rows, fp, protocol=5)
        tmp.replace(path)
    with path.open("rb") as fp:
        return pickle.load(fp)


def resource_envelope(workers):
    data = worker_limits(workers)
    data["workers"] = min(data["workers"], 4 if data["loadavg"][0] >= 20 else 6)
    data["user_threads"] = len(subprocess.check_output(["ps", "-L", "-u", str(os.getuid()), "-o", "tid="]).splitlines())
    return data


def eval_case(args):
    seed, size, topo, regime, method, checkpoint = args
    if not 20000 <= seed <= 20019:
        raise ValueError("validation seed")
    p, q = generate_instance(seed, size, topo, "multi_wave")
    ctrl = (learned(checkpoint, method, seed + 4321)
            if method.startswith("coguard_") else BASELINES.get(method, method))
    result = simulate(p, q, ctrl, REGIMES[regime], collect_pairs=True)
    return dict(seed=seed, size=size, topology=topo, latency=regime, policy=method, **result.metrics)


def evaluate(out, pool, baselines_only=False):
    checkpoint = str(out / "hgat_repair_best.pt")
    # Commit each completed episode independently; resuming a large exact-cover case is safe.
    raw = out / "validation_rows.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    keys = ("seed", "size", "topology", "latency", "policy")
    done = {tuple(row[k] for k in keys) for row in rows}
    jobs = [(seed, size, topo, latency, method, checkpoint)
            for size in ("small", "medium", "large") for topo in TOPO
            for latency in (REGIMES if size == "medium" else ("medium",))
            for method in METHODS if not (baselines_only and method.startswith("coguard_"))
            for seed in range(20000, 20020) if (seed, size, topo, latency, method) not in done]
    with raw.open("a", buffering=1) as fp:
        for n, row in enumerate(pool.imap_unordered(eval_case, jobs, chunksize=1), 1):
            fp.write(json.dumps(row, allow_nan=False)+"\n")
            if n % 100 == 0:
                print("validation", n, "/", len(jobs), flush=True)


MODEL_CACHE = {}


def learned(checkpoint, variant, seed, *, version=0, stochastic=False, record=False):
    from .hgat_repair import CoGuardRepairPolicy
    key = (checkpoint, version)
    if key not in MODEL_CACHE:
        MODEL_CACHE.clear()
        MODEL_CACHE[key] = CoGuardRepairPolicy(checkpoint).model
    return CoGuardRepairPolicy(model=MODEL_CACHE[key], variant=variant, seed=seed,
                               stochastic=stochastic, record=record)


def teacher_rows(teachers):
    from .hgat_repair import admit, build_repair_graph, decode_teams, make_trace
    result = []
    for seed, p, tm, visits, winner, realized in teachers:
        for snap, action in visits:
            g = build_repair_graph(p, snap, tm)
            if not len(g.pending):
                continue
            t, r, s = len(g.task), len(g.robot), len(g.station)
            dummy = (np.zeros(t), np.zeros((t, r)), np.zeros((3, 5)), np.zeros(r+s), np.ones(2))
            _, _, path = decode_teams(g, dummy, None, record=True, teacher=action[0])
            target = np.array([1.2 - 2.4 * action[0][i].priority/15 for i in g.pending])
            _, gate = admit(p, snap, tm, g, action[0], dummy, None, "full", teacher=action)
            result.append((g, make_trace(target, path, gate)))
    return result


def imitate(model, rows, rng, epochs=6):
    import torch.nn.functional as F
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    curve = []
    for epoch in range(epochs):
        order = rng.permutation(len(rows))
        losses = []
        for start in range(0, len(rows), 20):
            batch = [rows[i] for i in order[start:start+20]]
            outputs = model([g for g, _ in batch])
            batch_loss = []
            for (g, d), (mu, logits, mode, guard, scale) in zip(batch, outputs):
                def ten(x):
                    return torch.as_tensor(x, device=mu.device)
                prio = F.smooth_l1_loss(mu[ten(g.pending)], ten(d.priority))
                cond = logits[ten(d.slot_tasks)] - ten(d.calendar) @ scale
                team = F.cross_entropy(cond.masked_fill(~ten(d.legal), -1e9), ten(d.members))
                head = (mode @ ten(d.gate_features)).masked_fill(~ten(d.gates), -1e9)
                gate = -head.log_softmax(0)[d.gate]
                if d.guard >= 0:
                    gate = gate - guard.masked_fill(~ten(d.resources), -1e9).log_softmax(0)[d.guard]
                batch_loss.append(prio + team + .25*gate)
            loss = torch.stack(batch_loss).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            losses.append(loss.detach())
        curve.append(float(torch.stack(losses).mean()))
        print("imitation", epoch+1, curve[-1], flush=True)
    return curve


def save_checkpoint(model, path, **metadata):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), **metadata}, tmp)
    tmp.replace(path)


def sample_episode(args):
    case, checkpoint, version, draw_seed = args
    if not 10600 <= case <= 11879:
        raise ValueError("RL seed")
    p, q, tm = training_case(case)
    base = simulate(p, q, "no_update", tm, collect_pairs=False).metrics
    paired = []
    for child in np.random.SeedSequence(draw_seed).spawn(4):
        ctrl = learned(checkpoint, "coguard_g", child, version=version, stochastic=True, record=True)
        metrics = simulate(p, q, ctrl, tm, collect_pairs=False).metrics
        reward = (-metrics["WT"]/max(1., base["WT"]) + .15*(metrics["urgent_on_time_rate"] or 0.)
                  - .04*metrics["RT_total"]/max(1., (len(p.robots)+len(p.stations))*base["makespan"]))
        paired.append((reward, metrics["WT"], ctrl.trajectory))
    return case, paired


def select_case(args):
    case, topo, regime, checkpoint, version = args
    if not 11880 <= case < 11920:
        raise ValueError("selection seed")
    p, q = generate_instance(case, "medium", topo, "multi_wave")
    ctrl = learned(checkpoint, "coguard_g", 0, version=version)
    return simulate(p, q, ctrl, REGIMES[regime], collect_pairs=False).metrics["WT"]


def selection(pool, path, version):
    wt = pool.map(select_case, [(*entry, str(path), version) for entry in PANEL], chunksize=3)
    means = {r: float(np.mean([w for w, (_, _, regime) in zip(wt, PANEL) if regime == r])) for r in REGIMES}
    return means, wt


def update(model, opt, pairs, rng):
    from .hgat_repair import likelihood
    records = []
    for _, episodes in pairs:
        rewards = np.array([r for r, _, _ in episodes])
        # Eq. 7 includes its own return; beta/(beta-1) gives leave-one-out scale.
        advantages = (rewards-rewards.mean())*len(rewards)/(len(rewards)-1)
        for (_, _, visits), advantage in zip(episodes, advantages):
            records.extend((*visit, advantage) for visit in visits)
    diagnostics = []
    for _ in range(2):
        order = rng.permutation(len(records))
        for start in range(0, len(order), 16):
            batch = [records[j] for j in order[start:start+16]]
            outputs = model([g for g, *_ in batch])
            lp_ent = [likelihood(g, out, trace) for (g, trace, _, _), out in zip(batch, outputs)]
            lp = torch.stack([a for a, _ in lp_ent])
            ent = torch.stack([b/(1+len(trace.members)+len(trace.priority)) for (_, b), (_, trace, _, _)
                               in zip(lp_ent, batch)])
            old = lp.new_tensor([old for _, _, old, _ in batch])
            adv = lp.new_tensor([a for _, _, _, a in batch])
            ratio = (lp-old).clamp(-20, 20).exp()
            gain = torch.minimum(ratio*adv, ratio.clamp(.80, 1.20)*adv)
            loss = -gain.mean() - .001*ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            diagnostics.append(torch.stack((loss.detach(), ent.mean().detach(),
                                           ((ratio-1).abs()>.20).float().mean().detach())))
    return torch.stack(diagnostics).mean(0).tolist()


def record_curves(out, history):
    atomic_json(out / "history.json", history)
    write_curve_csv(out,history)


def write_curve_csv(out, history):
    rows = [dict(stage="imitation",seed=1517,epoch=i,loss=loss,lr=.0003)
            for i,loss in enumerate(history["warm_loss"],1)]
    rows.extend(dict(row,stage="warm_selection" if row["epoch"]==0 else "PPO")
                for run in history["runs"].values() for row in run)
    columns = ("stage", "seed", "epoch", "selection_WT", "low_WT", "high_WT", "sample_WT", "reward",
               "loss", "entropy_per_action", "clip_fraction", "lr")
    path = out / "training_curve.csv"
    with path.with_suffix(".tmp").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def train(out, teachers, pool):
    from .hgat_repair import HGATRepairNet
    if os.getenv("CUDA_VISIBLE_DEVICES") != "0" or "2080 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError("expected only PCI-ordered GPU 0, RTX 2080 Ti")
    torch.cuda.set_per_process_memory_fraction(.20, 0)
    torch.manual_seed(1517)
    model = HGATRepairNet().to("cuda:0")
    warm = out / "warm.pt"
    hp = out / "history.json"
    if hp.exists():
        history = json.loads(hp.read_text())
    else:
        rows = teacher_rows(teachers)
        history = dict(warm_loss=imitate(model, rows, np.random.default_rng(1517)), teacher_visits=len(rows),
                       teacher_winners=dict(Counter("dynamic" if x[4] else "atc" for x in teachers)), runs={},
                       torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                       host=platform.node(), gpu=torch.cuda.get_device_name(0), parameters=sum(p.numel() for p in model.parameters()))
        save_checkpoint(model, warm, epoch=0)
        history["warm_selection"], history["warm_panel"] = selection(pool, warm, 0)
        record_curves(out, history)
    for seed in (42, 102, 202):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.load_state_dict(torch.load(warm, map_location="cpu", weights_only=True)["model"])
        path = out / f"current_seed{seed}.pt"
        best = out / f"hgat_repair_seed{seed}.pt"
        means = history["warm_selection"]
        run = history["runs"].setdefault(str(seed), [dict(seed=seed, epoch=0, selection_WT=means["medium"],
                                                           low_WT=means["low"], high_WT=means["high"])])
        if not best.exists():
            shutil.copyfile(warm, best)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-5)
        resume = out / f"resume_seed{seed}.pt"
        start_epoch = 1
        if resume.exists():
            state = torch.load(resume, map_location="cuda:0", weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            rng.bit_generator.state = state["rng"]
            start_epoch = state["epoch"]+1
        save_checkpoint(model, path, seed=seed, epoch=start_epoch-1)
        for epoch in range(start_epoch, 21):
            lr = 2.e-6 + 1.e-5 * .5 * (1+math.cos(math.pi*(epoch-1)/19))
            for group in opt.param_groups:
                group["lr"] = lr
            cases = rng.choice(np.arange(10600, 11880), size=40, replace=False)
            seeds = rng.integers(0, 2**31, size=len(cases))
            pairs = pool.map(sample_episode, [(int(c), str(path), epoch*2, int(s)) for c,s in zip(cases, seeds)], chunksize=1)
            loss, entropy, clip = update(model, opt, pairs, rng)
            save_checkpoint(model, path, seed=seed, epoch=epoch)
            means, panel = selection(pool, path, epoch*2+1)
            row = dict(seed=seed, epoch=epoch, selection_WT=means["medium"], low_WT=means["low"],
                       high_WT=means["high"], sample_WT=float(np.mean([w for _, eps in pairs for _, w, _ in eps])),
                       reward=float(np.mean([r for _, eps in pairs for r, _, _ in eps])), loss=loss,
                       entropy_per_action=entropy, clip_fraction=clip, lr=lr, case_ids=cases.tolist(),
                       draw_seeds=seeds.tolist(), selection_panel=panel)
            if row["selection_WT"] < min(x["selection_WT"] for x in run if x["epoch"] < epoch):
                shutil.copyfile(path, best)
            run[:] = [x for x in run if x["epoch"] < epoch] + [row]
            record_curves(out, history)
            tmp = resume.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                            rng=rng.bit_generator.state), tmp)
            tmp.replace(resume)
            print("RL", seed, epoch, "selection WT", means["medium"], "reward", row["reward"], flush=True)
    # Select the deployed seed on the training panel before reading validation outcomes.
    bestrow = min((row for run in history["runs"].values() for row in run), key=lambda x: x["selection_WT"])
    chosen = bestrow["seed"]
    shutil.copyfile(out / f"hgat_repair_seed{chosen}.pt", out / "hgat_repair_best.pt")
    history["best"] = {k: bestrow[k] for k in ("epoch", "seed", "selection_WT")}
    record_curves(out, history)


def profile(out):
    from .hgat_repair import CoGuardRepairPolicy, build_repair_graph, _CACHE
    results = []
    checkpoint = str(out / "hgat_repair_best.pt")
    devices = ("cpu", "cuda:0")
    policies = {(d, v): CoGuardRepairPolicy(checkpoint, v, d, seed=477)
                for d in devices for v in ("coguard_g", "coguard_s")}
    for size in ("medium", "large", "xxl"):
        for seed in range(20000, 20010):
            p, q = generate_instance(seed, size, TOPO[seed % 2])
            seen = []
            def observe(public, snap, tm):
                seen.append(snap)
                return snap.plan, "none", (), tm
            simulate(p, q, observe, collect_pairs=False)
            snap, tm = seen[0], REGIMES["medium"]
            for (device, variant), ctrl in policies.items():
                ctrl(p, snap, tm)
                for rep in range(3):
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(0)
                    start = perf_counter_ns()
                    ctrl(p, snap, tm)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(0)
                    results.append(dict(size=size, seed=seed, method=variant, device=device,
                                        metric="decision_ms", rep=rep, ms=(perf_counter_ns()-start)/1e6))
            for rep in range(4):
                _CACHE.clear()
                for label in ("cold_graph_ms", "warm_graph_ms"):
                    start = perf_counter_ns()
                    build_repair_graph(p, snap, tm)
                    results.append(dict(size=size, seed=seed, method="graph", device="cpu",
                                        metric=label, rep=rep, ms=(perf_counter_ns()-start)/1e6))
            for name in METHODS:
                if name.startswith("coguard_"):
                    continue
                from .baselines import policy
                controller = BASELINES.get(name, policy(name))
                start = perf_counter_ns()
                controller(p, snap, tm)
                results.append(dict(size=size, seed=seed, method=name, device="cpu", metric="decision_ms",
                                    rep=0, ms=(perf_counter_ns()-start)/1e6))
            atomic_json(out / "profile_rows.json", results)
            print("profile", size, seed, flush=True)


@torch.inference_mode()
def component_profile(out):
    from unittest.mock import patch
    from . import hgat_repair as repair
    ckpt = str(out / "hgat_repair_best.pt")
    path = out / "profile_rows.json"
    rows = [r for r in json.loads(path.read_text()) if r["metric"] not in ("physical_ms", "decode_ms", "encoder_heads_transfer_ms")]
    models = {device: repair.CoGuardRepairPolicy(ckpt, device=device) for device in ("cpu", "cuda:0")}
    for size in ("medium","large","xxl"):
        for seed in range(20000,20010):
            p,q = generate_instance(seed,size,TOPO[seed % 2])
            visits = []
            def observe(pub,snap,tm):
                visits.append(snap)
                return snap.plan,"none",(),tm
            simulate(p,q,observe,collect_pairs=False)
            snap,tm = visits[0],REGIMES["medium"]
            with patch.object(repair,"physical_features",wraps=repair.physical_features) as call:
                graph = repair.build_repair_graph(p,snap,tm)
                args = call.call_args.args
            def timed(fn,method,device,metric,rep):
                start = perf_counter_ns()
                value = fn()
                rows.append(dict(size=size,seed=seed,method=method,device=device,metric=metric,rep=rep,
                                 ms=(perf_counter_ns()-start)/1e6))
                return value
            for rep in range(8):
                timed(lambda:repair.physical_features(*args),"graph","cpu","physical_ms",rep)
            for device,ctrl in models.items():
                ctrl(p,snap,tm)
                for rep in range(4):
                    out_host = timed(lambda:repair.host_scores(ctrl.model([graph])[0]),"coguard_g",device,
                                     "encoder_heads_transfer_ms",rep)
                    timed(lambda:repair.decode_teams(graph,out_host,None),"coguard_g",device,"decode_ms",rep)
    atomic_json(path,rows)


def verify_inference(out, pool):
    """Replay every frozen neural validation episode after equivalent inference optimizations."""
    path = out/"validation_rows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keys = ("seed","size","topology","latency","policy")
    ids = [i for i,r in enumerate(rows) if r["policy"] in ("coguard_g","coguard_s")]
    if len(ids) != 400:
        raise ValueError("expected all 400 frozen neural validation episodes")
    jobs = [(*[rows[i][k] for k in keys],str(out/"hgat_repair_best.pt")) for i in ids]
    for i, replay in zip(ids,pool.imap(eval_case,jobs,chunksize=2)):
        original = rows[i]
        mismatch = [k for k in original if k not in ("mean_decision_ms","decision_ms") and original[k] != replay[k]]
        if mismatch:
            raise ValueError((jobs[ids.index(i)],mismatch))
        rows[i] = replay
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    if not (out/"validation_before_optimization.jsonl").exists():
        shutil.copyfile(path,out/"validation_before_optimization.jsonl")
    tmp.replace(path)
    atomic_json(out/"inference_equivalence.json",dict(episodes=len(ids),mismatches=0,
                compared="all per-episode values except the two wall-clock timing fields"))


def diagnostic_case(args):
    seed, size, topo, regime, label, path, ablation = args
    if not 20000 <= seed < 20020:
        raise ValueError("validation seed")
    p, q = generate_instance(seed, size, topo)
    ctrl = learned(path, "coguard_g", 0)
    ctrl.ablation = ablation
    metrics = simulate(p, q, ctrl, REGIMES[regime], collect_pairs=True).metrics
    return dict(seed=seed, size=size, topology=topo, latency=regime, policy=label, **metrics)


def diagnostics(out, pool):
    from .hgat_repair import ABLATIONS
    best = out / "hgat_repair_best.pt"
    settings = [("warm", out/"warm.pt", "full")]
    settings += [(f"RL_seed{s}", out/f"hgat_repair_seed{s}.pt", "full") for s in (42,102,202)]
    settings += [(name, best, name) for name in ABLATIONS if name != "full"]
    file = out/"diagnostic_rows.json"
    rows = json.loads(file.read_text()) if file.exists() else []
    done = {(r["seed"],r["size"],r["topology"],r["latency"],r["policy"]) for r in rows}
    jobs = [(s,size,t,regime,label,str(path),abl) for label,path,abl in settings
            for size in ("small","medium","large") for t in TOPO
            for regime in (REGIMES if size=="medium" else ("medium",))
            if abl=="full" or (size=="medium" and regime=="medium")
            for s in range(20000,20020) if (s,size,t,regime,label) not in done]
    rows.extend(pool.map(diagnostic_case,jobs,chunksize=3))
    atomic_json(file, rows)


def summarize_rows(rows):
    def mean(key):
        return float(np.mean([r[key] for r in rows if r[key] is not None]))
    attempts = sum(r["commits"]+r["aborts"] for r in rows)
    urgents = sum(r["urgent_count"] for r in rows)
    ontime = sum(round(r["urgent_count"]*(r["urgent_on_time_rate"] or 0.)) for r in rows)
    return dict(n=len(rows), WT=mean("WT"), urgent_pct=100*ontime/urgents if urgents else None,
                makespan=mean("makespan"), RT_total=mean("RT_total"), A_plus=mean("collateral_delay_A_plus"),
                commit_pct=100*sum(r["commits"] for r in rows)/attempts if attempts else None,
                decisions=sum(len(r["decision_ms"]) for r in rows),
                decision_ms=float(np.mean([x for r in rows for x in r["decision_ms"]])),
                audited=sum(bool(r["audit_pass"]) for r in rows))


def paired(first, reference):
    keys = ("seed","size","topology","latency")
    def index(rows):
        return {tuple(r[k] for k in keys): r["WT"] for r in rows}
    a, b = index(first), index(reference)
    if a.keys() != b.keys() or len(a) != len(first) or len(a) != len(reference):
        raise ValueError("unmatched or duplicate validation rows")
    groups = defaultdict(list)
    for key in a:
        groups[key[0]].append(a[key]-b[key])
    if len(groups) != 20:
        raise ValueError("expected twenty independent seed clusters")
    deltas = np.array([np.mean(x) for x in groups.values()])
    vector = np.array([v for x in groups.values() for v in x])
    mean = float(deltas.mean())
    half = 2.0930240544 * deltas.std(ddof=1) / len(deltas)**.5
    return dict(delta=mean, ci95=[float(mean-half),float(mean+half)], wins=int(sum(vector < -1e-8)),
                ties=int(sum(abs(vector) <= 1e-8)), losses=int(sum(vector > 1e-8)), pairs=len(vector))


def report(out):
    import re
    from .hgat_repair import ABLATIONS
    raw = [json.loads(x) for x in (out/"validation_rows.jsonl").read_text().splitlines()]
    hist = json.loads((out/"history.json").read_text())
    write_curve_csv(out,hist)
    diag = json.loads((out/"diagnostic_rows.json").read_text())
    prof = json.loads((out/"profile_rows.json").read_text())
    if len(raw) != 2200 or len(diag) != 1000:
        raise ValueError("incomplete W7 validation matrix")
    keys = ("size","topology","latency")
    settings = sorted({tuple(r[k] for k in keys) for r in raw},
                      key=lambda x: (("small","medium","large").index(x[0]), TOPO.index(x[1]),list(REGIMES).index(x[2])))
    tables, comparisons = {}, {}
    for key in [None, *settings]:
        name = "/".join(key) if key else "all"
        subset = [r for r in raw if key is None or tuple(r[k] for k in keys)==key]
        by = {m:[r for r in subset if r["policy"]==m] for m in METHODS}
        tables[name] = {m:summarize_rows(rows) for m,rows in by.items()}
        comparisons[name] = {f"{m} vs {b}":paired(by[m],by[b]) for m in ("coguard_g","coguard_s")
                             for b in ("atc_resident_rec","lns_rec")}
    by_diag = {name:[r for r in diag if r["policy"]==name] for name in {r["policy"] for r in diag}}
    by_diag["full"] = [r for r in raw if r["policy"]=="coguard_g" and r["size"]=="medium" and r["latency"]=="medium"]
    diagnostic = {k: summarize_rows(v) for k,v in sorted(by_diag.items())}
    warm_deltas = {k:paired(v,by_diag["warm"]) for k,v in by_diag.items() if k.startswith("RL_seed")}
    medium_diag = {k:[r for r in v if r["size"]=="medium" and r["latency"]=="medium"] for k,v in by_diag.items()}
    medium_deltas = {k:paired(v,medium_diag["warm"]) for k,v in medium_diag.items() if k.startswith("RL_seed")}
    profile_stats = {}
    for size in ("medium","large","xxl"):
        bucket = defaultdict(list)
        for r in prof:
            if r["size"]==size:
                bucket["/".join((r["method"],r["device"],r["metric"]))].append(r["ms"])
        profile_stats[size] = {k:dict(mean=float(np.mean(v)),median=float(np.median(v)),
                                     p95=float(np.percentile(v,95)),n=len(v)) for k,v in sorted(bucket.items())}
    testlog = (out/"tests.log").read_text()
    test_results = re.findall(r"^test_\S+ \([^\n)]+\)",testlog,re.M)
    totals = re.findall(r"Ran (\d+) tests? in ([\d.]+)s",testlog)
    if not totals or "FAILED (" in testlog or not re.search(r"^OK$",testlog,re.M):
        raise ValueError("four-suite test evidence incomplete")
    tests = {"total":sum(int(n) for n,_ in totals),"seconds":sum(float(s) for _,s in totals),
             "suites":dict(Counter(re.search(r"test_(coguard_core|live_kinematic|hgat_repair|hgat)\.",l).group(1)
                                    for l in test_results if re.search(r"test_(coguard_core|live_kinematic|hgat_repair|hgat)\.",l)))}
    required = {"coguard_core", "live_kinematic", "hgat", "hgat_repair"}
    if set(tests["suites"]) != required or sum(tests["suites"].values()) != tests["total"]:
        raise ValueError(f"missing named test evidence: {tests}")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    artifacts = {p.name:sha(p) for p in [out/"warm.pt", out/"hgat_repair_best.pt", out/"training_curve.csv",
                  out/"history.json", out/"validation_rows.jsonl", out/"diagnostic_rows.json", out/"profile_rows.json",
                  out/"teacher.pkl",out/"tests.log", *(out/f"hgat_repair_seed{s}.pt" for s in (42,102,202))]}
    sources = json.loads((out/"sync_sources.json").read_text())
    limits = {p.stem:json.loads(p.read_text()) for p in out.glob("resources_*.json")}
    config = dict(teacher_range=[10000,10599], train_range=[10600,11879], selections=list(range(11880,11920,2)),
                  validation=list(range(20000,20020)), heldout_used=False, initialization_seed=1517,
                  rl_seeds=[42,102,202], encoder_width=128, attention_heads=4, encoder_layers=2,
                  warm_epochs=6, imitation_lr=.0003, warm_batch=20, rl_epochs=20,
                  instances_per_epoch=40, paired_samples=4, passes_per_epoch=2, ppo_batch_decisions=16,
                  lr_initial=.000012,lr_final=.000002,lr_schedule="cosine",clip=.20,entropy_weight=.001,
                  priority_std=.22,coalition_temperature=.65, inference_samples=6,
                  latency_regimes={k:asdict(v) for k,v in REGIMES.items()},
                  continuous_latency={"c":[0,.9],"g":[.05,.12],"w_wait":[0,1.4]},
                  reward_weights={"normalized_WT":-1.,"urgent_on_time":.15,"normalized_RT":-.04},
                  selection="minimum mean WT under medium logical latency, both topologies, including warm checkpoint",
                  paired_ci="two-sided t(19) on differences averaged within each instance seed",
                  worker_device="cpu",optimizer_device="cuda:0",gpu_fraction=.20,
                  horizon_progress_feature="observed fraction of tasks already started")
    graph_file = out/"graph_after.json"
    parity = json.loads((out/"inference_equivalence.json").read_text()) if (out/"inference_equivalence.json").exists() else {}
    if graph_file.exists() and (out/"graph_before.json").exists():
        before, after = (json.loads(p.read_text()) for p in (out/"graph_before.json",graph_file))
        parity["public_graph_snapshots"] = len(before)
        parity["graph_fingerprints_identical"] = before == after
    data = dict(protocol="W7", output_directory=str(out), configuration=config, training=hist, selection_panel=PANEL,
                test_results=tests, resource_envelope=limits, policy_metrics=tables, paired_WT=comparisons,
                diagnostics=diagnostic, independent_validation_RL_minus_warm=warm_deltas,
                medium_validation_RL_minus_warm=medium_deltas, runtime_ms=profile_stats,
                inference_equivalence=parity,
                source_sha256=sources, artifacts_sha256=artifacts, validation_episodes=raw,
                diagnostic_episodes=diag, timing_observations=prof)
    atomic_json(out/"w7_summary.json",data)
    def f(x):
        return "—" if x is None else f"{x:.2f}"
    def diff(v):
        return f"{v['delta']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]，{v['wins']}/{v['ties']}/{v['losses']}"
    def table(head, rows):
        return ["| "+" | ".join(head)+" |", "| "+" | ".join("---" for _ in head)+" |",
                *["| "+" | ".join(map(str,r))+" |" for r in rows], ""]
    lines = ["# W7 在线多机器人联盟修复验证", "",
             f"按训练子集的中延迟 WT 选定 RL 种子 {hist['best']['seed']}、第 {hist['best']['epoch']} 轮。"
             f"在 200 个配对验证场景中，CoGuard-G、CoGuard-S、ATC-Resident-Rec 和 LNS-Rec 的平均 WT 分别为 "
             + "、".join(f(tables["all"][k]["WT"]) for k in ("coguard_g","coguard_s","atc_resident_rec","lns_rec"))+"。",
             "", "## 训练与选择", "",
             f"模型有 {hist['parameters']:,} 个参数。600 个实例分别完整运行两个教师策略，按闭环 WT 选取整条轨迹，"
             f"共 {hist['teacher_visits']} 个公开观测。入选次数为 ATC {hist['teacher_winners']['atc']} 和动态联盟 "
             f"{hist['teacher_winners']['dynamic']}。六轮模仿损失依次为 "+", ".join(f"{x:.4f}" for x in hist["warm_loss"])+"。",
             "", "教师实例为 10000–10599，RL 实例为 10600–11879。三个独立 RL 种子共用一次冻结的热启动，"
             "每个种子运行 20 轮，每轮 40 个实例，每个实例使用相同的隐藏时长和扰动运行四次独立采样，共 9,600 条训练轨迹。"
             "训练均匀抽取 small、intermediate、medium，两类拓扑、两类扰动，三档标称延迟和一档连续随机延迟。"
             "20 个选择种子取 11880–11918 的偶数，分别运行两类拓扑和三档延迟，采用中延迟 40 个回合的平均 WT 选模型。"
             "独立验证使用 20000–20019。", "",
             "四次回报以各自 no-update 的 WT 和 makespan 归一化，紧急按时率系数为 0.15，资源时间惩罚系数为 0.04。"
             "式（7）的样本均值包含自身，会把独立采样时的期望得分梯度缩小到 3/4。实现乘以 4/3 恢复留一法尺度，"
             "再进行两轮按决策联合似然裁剪的 PPO 更新。裁剪目标本身是代理目标。"
             "此处使用的随机执行、事务、奖励和图模型属于本实验。[Dai 等原文](https://marmotlab.org/publications/73-RAL2025-HetMRTA.pdf) · "
             "[Bezerra 等原文](https://arxiv.org/abs/2412.20397)", ""]
    lines += table(["轮次（0 为热启动）","种子 42 选择 WT","种子 102 选择 WT","种子 202 选择 WT"],
                   [[ep,*[f(hist["runs"][str(s)][ep]["selection_WT"]) for s in (42,102,202)]] for ep in range(21)])
    lines += ["以下结果覆盖全部 200 个配对验证场景。另列中规模中延迟 40 个场景的配对区间。差值为各自冻结的 RL 检查点减热启动，胜/平/负按单回合统计。",""]
    lines += table(["种子","选择轮次","选择 WT","全设置验证 WT","全设置相对热启动 WT 差值 [95% CI]，胜/平/负","中规模中延迟差值 [95% CI]，胜/平/负"],
                   [[s,(row:=min(hist["runs"][str(s)],key=lambda x:x["selection_WT"]))["epoch"],f(row["selection_WT"]),
                     f(diagnostic[f"RL_seed{s}"]["WT"]),diff(warm_deltas[f"RL_seed{s}"]),
                     diff(medium_deltas[f"RL_seed{s}"])] for s in (42,102,202)])
    warm_supported = sum(v["ci95"][1]<0 for v in warm_deltas.values())
    medium_cross = sum(v["ci95"][0]<=0<=v["ci95"][1] for v in medium_deltas.values())
    lines += [f"全设置验证面板的热启动平均 WT 为 {f(diagnostic['warm']['WT'])}。三个训练种子中，"
              f"{warm_supported} 个在该面板上的配对 95% 区间全部低于零，中规模中延迟面板有 {medium_cross} 个区间跨零。", "",
              "## 闭环验证", "",
              "每种方法均使用相同实例和实际扰动，每个设置 20 个种子，共 10 个设置、11 种策略和 2,200 个回合。"
              "表中为平均 WT、按紧急任务数汇总的按时率、平均 makespan、平均资源占用时间、按事务累加的配对 A+ 和合并的提交率。"
              "未产生事务时提交率记为 —。大规模 32R/8S/120T 只用于验证。"
              "执行器采用分档逻辑延迟，实测决策时间另列。", ""]
    for key, by in tables.items():
        lines += ["### "+("全部设置" if key=="all" else key),""]
        lines += table(["策略","WT","紧急按时 %","Makespan","RT_total","A+","提交 %","CPU 决策均值 ms"],
                       [[m,*[f(by[m][k]) for k in ("WT","urgent_pct","makespan","RT_total","A_plus","commit_pct","decision_ms")]]
                        for m in METHODS])
    lines += ["## 配对 WT 差值", "", "差值为学习策略减对照，负值有利。区间为 20 个独立种子上的双侧配对 t 区间。"
              "跨设置时先在每个种子内取平均。胜/平/负按所有配对回合计数，表中区间均为单项 95% 区间。",""]
    lines += table(["设置","G 对 ATC","G 对 LNS","S 对 ATC","S 对 LNS"],
                   [[name,*[diff(v) for v in row.values()]] for name,row in comparisons.items()])
    below = [k for k,v in comparisons["all"].items() if v["ci95"][1] < 0]
    cross = [k for k,v in comparisons["all"].items() if v["ci95"][0] <= 0 <= v["ci95"][1]]
    lines += ["全设置配对区间全部低于零的比较为 "+"、".join(below)+"。区间跨零的比较为 "+"、".join(cross)+"。",""]
    lines += ["## 组件消融", "", "冻结所选模型，在同一中规模中延迟面板运行各消融。严格模式采用完整行验证，"
              "按 guard 数计算实际逻辑 PREPARE，并按缩短后的时钟再次检验删除操作。"
              "实测时钟模式在决策返回前无法精确知道安装时刻，因此严格模式覆盖全部改动行。",""]
    lines += table(["方法","WT","紧急按时 %","RT_total","A+","提交 %"],
                   [[m,*[f(diagnostic[m][k]) for k in ("WT","urgent_pct","RT_total","A_plus","commit_pct")]] for m in ABLATIONS])
    lines += ["## 单线程时延", "",
              "每个规模使用 10 个种子的首次真实扰动快照，两类拓扑各半。神经策略每例热身一次，记录三次完整 hook 调用，"
              "CUDA 调用前后同步。每项列出均值 / P95（ms）。CPU 基线每例一次；GPU 列覆盖有 GPU 实现的神经策略。"
              "组图冷测清空公开拓扑缓存，热测复用同一实例拓扑。六样本共用一次编码，再用公开名义预测选择方案。",""]
    latency_rows = []
    for name in profile_stats["medium"]:
        latency_rows.append([name,*[f"{f(profile_stats[sz][name]['mean'])} / {f(profile_stats[sz][name]['p95'])}"
                                    for sz in ("medium","large","xxl")]])
    lines += table(["计时项","16R/4S/60T","32R/8S/120T","100R/16S/400T"],latency_rows)
    for sz, graph_limit, decode_limit, decision_limit in (("medium",1,4,10),("xxl",4,12,30)):
        stats = profile_stats[sz]
        checks = (("冷组图","graph/cpu/cold_graph_ms",graph_limit),("热组图","graph/cpu/warm_graph_ms",graph_limit),
                  ("物理特征","graph/cpu/physical_ms",.3),("CPU 解码","coguard_g/cpu/decode_ms",decode_limit),
                  ("CPU 完整 G","coguard_g/cpu/decision_ms",decision_limit),
                  ("GPU 完整 G","coguard_g/cuda:0/decision_ms",decision_limit))
        items = [f"{name}均值 {stats[k]['mean']:.3f} ms（{'达到' if stats[k]['mean'] < target else '超过'} {target} ms 目标）"
                 for name,k,target in checks]
        lines += [sz+" 规模下，"+"，".join(items)+"。",""]
    lines += ["## 复现与审计", "",
              f"远端 {hist['host']}，{hist['gpu']}，PyTorch {hist['torch']}，NumPy {hist['numpy']}，Python {hist['python']}。"
              "GPU 可见集只包含 PCI 顺序 GPU 0，PyTorch 分配器上限 20%，CPU 池采用 4 个低优先级工作进程。"
              "四个数值线程变量和 PyTorch 内外并行均为 1。训练子进程在 CPU 生成轨迹，模型梯度更新使用 GPU 0。", "",
              f"四个指定测试文件合计通过 {tests['total']} 项。主验证通过 {sum(r['audit_pass'] for r in raw)}/{len(raw)} 次执行审计，"
              f"冻结检查点与消融诊断通过 {sum(r['audit_pass'] for r in diag)}/{len(diag)} 次。", "",
              "图输入只取公开实例、快照和时钟。边包含双向 DAG、现行分配、任务与工位，以及机器人到当前位置、目的地、归属和等距最近工位的关系。"
              "优先级为可学习高斯均值加公开紧急性先验。派工时按分数分成 16 档，逐角色选队并更新资源日历，已执行行保留。"
              "W7 的 LNS 从 ATC、动态派工及现行计划中选择名义 WT 最佳者，进行 16 轮沿关键资源或前序弧的破坏与重插。"
              "任务描述中先前诊断的数值未作为本次对照结果。", "",
              f"冻结权重后的特征与解码加速在 {parity.get('public_graph_snapshots',0)} 个公开快照上逐字段核对了图指纹，"
              f"并重放 {parity.get('episodes',0)} 个神经策略回合，全部非计时输出一致。"
              "正式运行开始前修正了等距工位的重编号行为，初次试跑记录独立保存在 preliminary_before_equivariance_fix。","",
              "远端实验目录为 `"+str(out)+"`。完整逐回合数据、定时采样、各轮训练种子、学习曲线和产物 SHA-256 见同目录与本地 `w7_summary.json`。",""]
    lines += table(["源码","本地 SHA-256","Remote SHA-256"],[[k,v["local"],v["remote"]] for k,v in sources.items()])
    (out/"w7_report.md").write_text("\n".join(lines)+"\n")


def entry():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--stage", choices=("teachers", "baselines", "train", "eval", "profile", "components",
                                           "verify_inference", "diagnostics", "report", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch_threads()
    if args.stage == "report":
        report(out)
        return
    envelope = resource_envelope(args.workers)
    print(json.dumps(envelope), flush=True)
    atomic_json(out / ("resources_" + args.stage + ".json"), envelope)
    with mp.get_context("spawn").Pool(envelope["workers"], initializer=torch_threads) as pool:
        if args.stage in ("teachers", "all", "train"):
            teachers = collect_teachers(out, pool)
            print("teacher episodes", len(teachers), Counter(row[4] for row in teachers), flush=True)
        if args.stage in ("train", "all"):
            train(out, teachers, pool)
        if args.stage in ("baselines", "eval", "all"):
            evaluate(out, pool, args.stage == "baselines")
        if args.stage in ("profile", "all"):
            profile(out)
        if args.stage == "verify_inference":
            verify_inference(out, pool)
        if args.stage in ("components", "all"):
            component_profile(out)
        if args.stage in ("diagnostics", "all"):
            diagnostics(out, pool)


if __name__ == "__main__":
    entry()

