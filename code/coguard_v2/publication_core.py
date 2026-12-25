"""Controllers and audited deterministic held-out episodes."""
from functools import lru_cache
from pathlib import Path
import os
import signal
import numpy as np
import torch
from coguard.audit import audit_trace
from coguard.baselines import LEGACY, policy
from coguard.hgat_repair import CoGuardRepairPolicy, decode_teams, host_scores
from coguard.lns_baseline import atc_resident_rec, greedy_rec, lns_rec
from coguard.simulator import Result, initial_snapshot, simulate
from .batch_decoder import greedy_plan
from .hgat_v2 import HGATRepairNetV2, CoGuard2Policy, build_repair_graph, admit, fixed_cover
from .indexed_floor import IndexedFloor
from .instances_v2 import Timing, generate_instance
from .publication_design import ABL, ZONE
from .zone_policy import ZonePolicy, ZoneFloor

def checkpoint_dir():
    return Path(os.environ["COGUARD_TRAINING"])

@lru_cache(None)
def network(filename, device):
    ck = torch.load(checkpoint_dir()/filename, map_location="cpu", weights_only=True)
    model = HGATRepairNetV2()
    model.load_state_dict(ck["model"])
    if device != "cpu":
        assert device == "cuda:0" and torch.cuda.device_count() == 1 and "2080 Ti" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(.30, 0)
    return model.to(device).eval()

class Ablated:
    def __init__(self, model, ablation):
        self.model, self.ablation = model, ablation

    @torch.inference_mode()
    def __call__(self, p, snap, tm):
        g = build_repair_graph(p, snap, tm)
        if not len(g.pending):
            return snap.plan, "none", (), tm
        out = host_scores(self.model([g])[0])
        if self.ablation in ("no_learned_prio", "no_learned_team"):
            plan = decode_teams(g, out, None, ablation=self.ablation)[0][0]
        else:
            plan = greedy_plan(g, out)
        action = admit(p, snap, tm, g, plan, out, None, self.ablation)[0]
        if self.ablation == "no_imminence" and plan != snap.plan:
            changed = np.asarray([a != b for a,b in zip(snap.plan, plan)])
            guards = fixed_cover(p, snap, tm, g, changed, out[3], all_changes=True)
            return plan, "strict", guards, tm
        return action

def controller(method, seed, device="cpu"):
    assert 30000 <= seed <= 39999
    ordinary = {"greedy_rec":greedy_rec, "atc_resident_rec":atc_resident_rec, "lns_rec":lns_rec,
                "atc_rec_lease":atc_resident_rec, "lns_rec_lease":lns_rec}
    if method in ordinary:
        return ordinary[method]
    if method in (*LEGACY, "rollout_mpc", "direct_atomic"):
        return policy(method)
    if method in ("naive_unbounded", "naive_v1_coguard"):
        return CoGuardRepairPolicy(str(checkpoint_dir().parent/"hgat_repair_v1"/"hgat_repair_best.pt"),
                    ablation="always_guard" if method=="naive_unbounded" else "full", variant="coguard_g", seed=seed+4321)
    filename = "coguard_v2_best.pt"
    variant = method
    if method == "coguard_v2_warm":
        filename, variant = method+".pt", "coguard2_g"
    elif method.startswith("rl_seed"):
        _, tag, mode = method.split("_")
        filename, variant = f"coguard_v2_{tag}.pt", "coguard2_"+mode
    elif method.startswith("fixed_lease") or method == "coguard2_lease_adapt":
        variant = "coguard2_lease"
    elif method == "coguard2_lease_opt":
        variant = "adaptive_lease_opt"
    elif method in ("coguard2_full","coguard2_no_redirect"):
        variant = "coguard2_anytime"
    model = network(filename, device)
    if method in ABL or method=="coguard2_strict":
        return Ablated(model, "no_reconcile" if method=="coguard2_strict" else method)
    return CoGuard2Policy(model=model, variant=variant, device=device, seed=seed+4321)

class BudgetExceeded(Exception):
    pass

def budget_alarm(*_):
    raise BudgetExceeded()

def logical(case):
    assert 30000 <= case.seed <= 39999
    p, q = generate_instance(case.seed, case.size, case.topology, case.disturbance, tail=case.tail, held_out=True)
    tm = Timing(c=case.c, w_wait=case.w_wait)
    if case.exp != "exp5_mega_scaling":
        return simulate(p, q, controller(case.method, case.seed), tm, collect_pairs=False).metrics
    snap = initial_snapshot(p)
    if case.method in ZONE:
        hook = ZonePolicy(p, case.topology, network("coguard_v2_best.pt", "cpu"), case.method, "cpu", case.seed+4321)
        f = ZoneFloor(p, snap, q.actual_durations, q.waves, hook, tm)
    else:
        hook = controller(case.method, case.seed)
        misses = []
        def capped(p, snap, tm):
            signal.setitimer(signal.ITIMER_REAL, 10.)
            try:
                return hook(p, snap, tm)
            except BudgetExceeded:
                misses.append(snap.now)
                return snap.plan, "none", (), tm
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        limited = case.size.startswith("mega") and case.method == "atc_resident_rec"
        if limited:
            signal.signal(signal.SIGALRM, budget_alarm)
        f = IndexedFloor(p, snap, q.actual_durations, q.waves, capped if limited else hook, tm)
    f.run()
    m = audit_trace(p, Result(f.events, {}, []), require_pairs=False)
    if case.method in ZONE:
        m["zone_decisions"] = hook.decisions
        for key in ("urgent","urgent_included","pending","included"):
            m[key] = sum(d[key] for d in hook.decisions)
    else:
        m["budget_timeouts"] = len(misses)
    return m
