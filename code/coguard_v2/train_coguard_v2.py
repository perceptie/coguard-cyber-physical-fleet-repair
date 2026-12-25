"""GPU-0 imitation and paired four-draw closed-loop PPO."""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import pickle
import platform
import shutil
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
from coguard.runtime_limits import torch_threads
from .instances_v2 import SPLITS, Timing, validate_seed
from .curriculum import curriculum, Regime
from .teachers import worker_count, collect
from .sim_v2 import run
from .hgat_v2 import HGATRepairNetV2, CoGuard2Policy

def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def teacher_rows(teachers):
    from .hgat_v2 import admit, build_repair_graph, decode_teams, make_trace
    result = []
    for seed, p, regime, visits, winner, realized in teachers:
        tm = regime.timing
        for snap, action, pd in visits:
            g = build_repair_graph(p, snap, tm, pd)
            if not len(g.pending):
                continue
            t, r, s = len(g.task), len(g.robot), len(g.station)
            dummy = (np.zeros(t), np.zeros((t, r)), np.zeros((3, 5)), np.zeros(r+s), np.ones(2))
            _, _, path = decode_teams(g, dummy, None, record=True, teacher=action[0])
            target = np.array([1.2 - 2.4 * action[0][i].priority/15 for i in g.pending])
            _, gate = admit(p, snap, tm, g, action[0], dummy, None, "full", teacher=action, lease="adaptive" if regime.drop is not None else None)
            result.append((g, make_trace(target, path, gate)))
    return result


def imitate(model, rows, rng, epochs=8):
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
                head = (mode @ ten(d.gate_features) + ten(d.log_survival)).masked_fill(~ten(d.gates), -1e9)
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


def update(model, opt, pairs, rng):
    from .hgat_v2 import likelihood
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



@lru_cache(maxsize=1)
def load_model(checkpoint, version):
    model = HGATRepairNetV2()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
    return model.eval()

def sample(job):
    case, checkpoint, version, draw_seed = job
    regime = curriculum(case, "rl")
    public,private = regime.instance(case)
    base = run(public,private,"no_update",regime.timing,case,drop=regime.drop)
    episodes = []
    for child in np.random.SeedSequence(draw_seed).spawn(4):
        hook = CoGuard2Policy(model=load_model(checkpoint,version),seed=child,stochastic=True,record=True)
        result = run(public,private,hook,regime.timing,case,drop=regime.drop)
        reward = (-result["WT"]/max(1.,base["WT"]) + .28*(result["urgent_on_time_rate"] or 0.)
                    - .04*result["RT_total"]/max(1.,(len(public.robots)+len(public.stations))*base["makespan"]))
        episodes.append((reward,result["WT"],hook.trajectory))
    return case,episodes

@lru_cache(maxsize=80)
def selection_instance(case, panel):
    validate_seed(case,"select")
    topo = panel if panel in ("balanced","hub") else ("balanced" if (case//2)%2==0 else "hub")
    regime = Regime("medium",topo,"multi_wave",(10,10) if panel=="amr" else (24,34),
                    .15 if panel=="wireless" else None,Timing())
    p,q = regime.instance(case)
    base = run(p,q,"no_update",regime.timing,case,drop=regime.drop)
    return p,q,regime,base["WT"]

def select_case(job):
    case,panel,path,version = job
    p,q,regime,wt0 = selection_instance(case,panel)
    hook = CoGuard2Policy(model=load_model(path,version))
    result = run(p,q,hook,regime.timing,case,drop=regime.drop)
    return dict(case=case,panel=panel,wt=result["WT"],wt0=wt0,normalized=result["WT"]/max(1.,wt0))

def selection(pool, path, version):
    panel = pool.map(select_case, [(case,regime,str(path),version) for case in SPLITS["select"]
                            for regime in ("balanced","hub","amr","wireless")])
    return float(np.mean([x["normalized"] for x in panel])),panel

def record(out, history):
    atomic_json(out/"history.json",history)
    columns = ("stage","seed","epoch","loss","selection","sample_wt","reward","entropy","clip","lr")
    rows = [dict(stage="imitation",seed=1517,epoch=i+1,loss=v) for i,v in enumerate(history["warm_loss"])]
    rows += [dict(stage="PPO" if r["epoch"] else "warm_selection",**r)
             for seq in history["runs"].values() for r in seq]
    tmp = out/"curve.tmp"
    with tmp.open("w") as f:
        writer = csv.DictWriter(f,columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/"training_curve.csv")

def gpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0" or os.environ.get("CUDA_DEVICE_ORDER")!="PCI_BUS_ID":
        raise RuntimeError("GPU 0 PCI selection required")
    if torch.cuda.device_count()!=1 or "2080 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError("expected only RTX 2080 Ti")
    torch.cuda.set_per_process_memory_fraction(.30,0)

def train(out, workers):
    gpu()
    torch.manual_seed(1517)
    model = HGATRepairNetV2().to("cuda:0")
    warm = out/"coguard_v2_warm.pt"
    hp = out/"history.json"
    if hp.exists():
        history = json.loads(hp.read_text())
    else:
        experts = []
        for case in SPLITS["warm"]:
            with (out/"teachers"/f"{case}.pkl").open("rb") as f:
                experts.append(pickle.load(f))
        graphs = teacher_rows(experts)
        losses = imitate(model,graphs,np.random.default_rng(1517))
        history = dict(warm_loss=losses,teacher_visits=len(graphs),teacher_winners=dict(Counter(x[4] for x in experts)),
                       runs={},torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
                       device=torch.cuda.get_device_name(0),width=64,host=platform.node(),workers=workers)
        del graphs,experts
        save_checkpoint(model,warm,epoch=0)
        record(out,history)
    ctx = mp.get_context("spawn")
    pool = None
    count = None
    try:
        for seed in (42,102,202):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-5)
            model.load_state_dict(torch.load(warm,map_location="cpu",weights_only=True)["model"])
            live = out/f"current_{seed}.pt"
            best = out/f"coguard_v2_seed{seed}.pt"
            resume = out/f"resume_{seed}.pt"
            first = 1
            if resume.exists():
                state = torch.load(resume,map_location="cuda:0",weights_only=False)
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                rng.bit_generator.state = state["rng"]
                first = state["epoch"]+1
            save_checkpoint(model,live,epoch=first-1)
            for epoch in range(first,23):
                cap = worker_count(workers)
                if count != cap:
                    if pool:
                        pool.close()
                        pool.join()
                    pool = ctx.Pool(cap,initializer=torch_threads)
                    count = cap
                if "warm_selection" not in history:
                    history["warm_selection"],history["warm_panel"] = selection(pool,warm,0)
                    record(out,history)
                rows = history["runs"].setdefault(str(seed),[dict(epoch=0,seed=seed,selection=history["warm_selection"])])
                if not best.exists():
                    shutil.copyfile(warm,best)
                lr = 2.e-6+1.e-5*.5*(1+math.cos(math.pi*(epoch-1)/21))
                for group in opt.param_groups:
                    group["lr"]=lr
                cases = rng.choice(np.asarray(SPLITS["rl"]),48,replace=False).tolist()
                draws = rng.integers(2**31,size=48).tolist()
                pairs = pool.map(sample, [(c,str(live),epoch*2,d) for c,d in zip(cases,draws)],chunksize=1)
                loss,entropy,clip = update(model,opt,pairs,rng)
                save_checkpoint(model,live,seed=seed,epoch=epoch)
                score,panel = selection(pool,live,epoch*2+1)
                row = dict(seed=seed,epoch=epoch,selection=score,panel=panel,loss=loss,entropy=entropy,clip=clip,
                           sample_wt=float(np.mean([w for _,eps in pairs for _,w,_ in eps])),
                           reward=float(np.mean([r for _,eps in pairs for r,_,_ in eps])),
                           cases=cases,draw_seeds=draws,lr=lr,workers=count)
                del pairs
                rows[:] = [x for x in rows if x["epoch"]<epoch]
                if score < min(x["selection"] for x in rows):
                    shutil.copyfile(live,best)
                rows.append(row)
                record(out,history)
                tmp = resume.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,epoch=epoch),tmp)
                tmp.replace(resume)
                print("RL",seed,epoch,score,flush=True)
        chosen = min((r for rows in history["runs"].values() for r in rows),key=lambda r:r["selection"])
        shutil.copyfile(out/f"coguard_v2_seed{chosen['seed']}.pt",out/"coguard_v2_best.pt")
        history["best"] = {k:chosen[k] for k in ("epoch","seed","selection")}
        record(out,history)
    finally:
        if pool:
            pool.close()
            pool.join()

if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    torch_threads()
    collect(args.output,args.workers)
    train(args.output.resolve(),args.workers)
