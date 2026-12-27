"""Controlled closed-loop mechanism separation and wave-by-wave audit.

Runs locally on CPU using the pure-Python Floor executor and deterministic rule
planners (dynamic_rec calendar rule and localized atc_resident_rec) on the 200
Exp 3A three-wave workloads (seeds 32000-32049, Medium/Large, Balanced/Hub).
Keeps the frozen replication release read-only.

Three initial-schedule / planner regimes are compared (4,200 audited episodes):
  - random_init:       original generator initial plan (random teams, all priority 8) + dynamic_rec
  - calendar_init:     legal initial plan produced at t=0 by dynamic_rec + dynamic_rec
  - atc_calendar_init: legal initial plan produced at t=0 by dynamic_rec + localized atc_resident_rec

Within each regime, seven arms share the same workloads, disturbances,
deterministic planner, and communication timing (c=0.55, g=0.075, w_wait=0.85,
delta_phase=0.5, max_retries=4):
  1. strict:             whole-proposal validation + Eq.(6), staged fence, no early guard
  2. prio_only:          restore stale priority edits only (reject stale team edits) + Eq.(6), staged
  3. filter_only:        restore all started rows without Eq.(6), staged
  4. reconcile:          full partial-commit reconciliation + Eq.(6), staged (participant holds only)
  5. reconcile_guard:    full reconciliation + Eq.(6) + selective 1-station guard
  6. reconcile_frontier: full reconciliation + Eq.(6) + mandatory fixed-point frontier cover
  7. immediate:          full reconciliation + Eq.(6) published atomically on receipt (no holds)
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O so all assertions remain active.")

THIS_DIR = Path(__file__).resolve().parent
if (Path.cwd() / "code" / "coguard").is_dir():
    RELEASE_ROOT = Path.cwd()
else:
    RELEASE_ROOT = THIS_DIR.parents[1]
    if not (RELEASE_ROOT / "code" / "coguard").is_dir():
        raise SystemExit("Run this script from the root of the replication repository.")
SCOPE_PATH = THIS_DIR / "scope.json"
sys.path.insert(0, str(RELEASE_ROOT / "code"))

from coguard.audit import audit_trace
from coguard.forecast import forecast
from coguard.formal import changed_rows, compute_active_race_set, minimal_cover, reconcile_suffix, solve_direct_cover
from coguard.instances import EPS, Timing, make_public, valid_plan
from coguard.lns_baseline import atc_resident_rec, dynamic_rec
from coguard.simulator import Floor, Result, initial_snapshot
from coguard_v2.instances_v2 import generate_instance

SEEDS = tuple(range(32000, 32050))
SIZES = ("medium", "large")
TOPOLOGIES = ("balanced", "hub")
TIMING_ARGS = dict(c=0.55, g=0.075, w_wait=0.85, delta_phase=0.5, max_retries=4)
ARMS = (
    "strict",
    "prio_only",
    "filter_only",
    "reconcile",
    "reconcile_guard",
    "reconcile_frontier",
    "immediate",
)
REGIMES = ("random_init", "calendar_init", "atc_calendar_init")


def exact_pratt_p(diffs: list[float]) -> float:
    """Two-sided exact Pratt signed-rank p-value (zeros retain ranks)."""
    n = len(diffs)
    if n == 0:
        return 1.0
    mags = sorted((abs(x), i) for i, x in enumerate(diffs))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(mags[j + 1][0] - mags[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[mags[k][1]] = avg_rank
        i = j + 1
    # Scale ranks by 2 to get exact integers
    nz_ranks = [int(round(2 * ranks[idx])) for idx, val in enumerate(diffs) if abs(val) > 1e-12]
    if not nz_ranks:
        return 1.0
    obs_pos = sum(int(round(2 * ranks[idx])) for idx, val in enumerate(diffs) if val > 1e-12)
    total = sum(nz_ranks)
    obs_extreme = max(obs_pos, total - obs_pos)
    # Exact DP for subset sums of nz_ranks
    dp = {0: 1}
    for r in nz_ranks:
        nxt = dict(dp)
        for s, cnt in dp.items():
            nxt[s + r] = nxt.get(s + r, 0) + cnt
        dp = nxt
    denom = 1 << len(nz_ranks)
    if 2 * obs_extreme == total:
        return 1.0
    tail = sum(cnt for s, cnt in dp.items() if s >= obs_extreme or s <= total - obs_extreme)
    return min(1.0, tail / denom)


def frontier_cover(public, snap, plan, timing):
    """Fixed-point unweighted frontier cover matching the manuscript's protocol."""
    def edges(k):
        h = timing.prep(public, snap.now + timing.c * public.median, k)
        race, _ = compute_active_race_set(public, snap, plan, h)
        return [public.resources(i, snap.plan[i]) for i in sorted(race)]

    k = 0
    while True:
        guards = solve_direct_cover(edges(k), method="weighted_greedy")
        if len(guards) <= k:
            break
        k = len(guards)
    while True:
        subset = minimal_cover(guards, edges(len(guards)))
        if subset != guards:
            guards = subset
            continue
        if not guards:
            break
        shorter = edges(max(0, len(guards) - 1))
        removable = next(
            (r for r in guards if all(set(guards).difference((r,)).intersection(e) for e in shorter)),
            None,
        )
        if removable is None:
            break
        guards = tuple(r for r in guards if r != removable)
    return guards


class ControlledFloor(Floor):
    """Floor subclass enforcing clean single-factor validation semantics."""

    def __init__(self, *args, val_mode="reconcile", **kwargs):
        super().__init__(*args, **kwargs)
        self.val_mode = val_mode
        self.wave_first_stats = []
        self.attempt_outcomes = []

    def begin(self, plan, mode, guards, timing, wave=0, retry=0, ms=0.0, inst=None, prep=None, suppress=False):
        if retry == 0:
            pend = self.pending
            edits = changed_rows(self.plan, plan)
            team_edits = sum(self.plan[i].team != plan[i].team for i in edits)
            self.wave_first_stats.append(
                dict(
                    wave=wave,
                    pending=len(pend),
                    edits=len(edits),
                    team_edits=team_edits,
                    guards=len(guards),
                )
            )
        super().begin(plan, mode, guards, timing, wave, retry, ms, inst, prep, suppress)

    def validate(self):
        tx = self.tx
        if tx["epoch"] != self.epoch or tx["old"] != self.plan:
            return self.plan, False
        started = set(range(len(self.plan))) - self.pending
        cand = tx["candidate"]
        if not valid_plan(self.p, cand):
            return self.plan, False

        stale = [i for i in tx["changes"] if i in started]
        stale_team = [i for i in stale if cand[i].team != self.plan[i].team]

        if self.val_mode == "strict":
            if stale:
                return self.plan, False
            rows = cand
            if rows == self.plan:
                return self.plan, False
            base = forecast(self.p, self.snapshot(), self.plan)
            good = forecast(self.p, self.snapshot(), rows, base).wt - base.wt <= EPS
            return (rows if good else self.plan), bool(good)

        if self.val_mode == "prio_only":
            if stale_team:
                return self.plan, False
            rows_list = list(cand)
            for i in stale:
                rows_list[i] = self.plan[i]
            rows = tuple(rows_list)
            if rows == self.plan:
                return self.plan, False
            base = forecast(self.p, self.snapshot(), self.plan)
            good = forecast(self.p, self.snapshot(), rows, base).wt - base.wt <= EPS
            return (rows if good else self.plan), bool(good)

        if self.val_mode == "filter_only":
            rows_list = list(cand)
            for i in stale:
                rows_list[i] = self.plan[i]
            rows = tuple(rows_list)
            if rows == self.plan:
                return self.plan, False
            return rows, True

        # Default full reconciliation (identical to Floor reconcile=True)
        rows, ok, _ = reconcile_suffix(self.p, self.snapshot(), self.plan, cand, started)
        return rows, ok

    def commit(self):
        tx = self.tx
        started = set(range(len(self.plan))) - self.pending
        stale = sum(1 for i in tx["changes"] if i in started)
        rows, ok = self.validate()
        self.attempt_outcomes.append(
            dict(
                wave=tx["wave"],
                retry=tx["retry"],
                committed=bool(ok),
                partial=bool(ok and stale > 0),
                stale=stale,
                edits=len(tx["changes"]),
                retained=len(changed_rows(self.plan, rows)) if ok else 0,
            )
        )
        super().commit()


def make_policy(arm: str, planner_name: str = "calendar"):
    base_fn = dynamic_rec if planner_name == "calendar" else atc_resident_rec

    def hook(public, snap, timing):
        plan, mode, guards, out_tm = base_fn(public, snap, timing)
        if mode == "none" or plan == snap.plan:
            return snap.plan, "none", (), out_tm
        if arm in ("strict", "prio_only", "filter_only", "reconcile"):
            return plan, "optimistic", (), out_tm
        if arm == "reconcile_guard":
            if planner_name == "calendar":
                return plan, mode, guards, out_tm
            # For ATC, apply the same single nonurgent station guard rule on the urgent frontier
            horizon = out_tm.prep(public, snap.now + out_tm.c * public.median, 1)
            race, _ = compute_active_race_set(public, snap, plan, horizon)
            urgent_stations = {
                public.tasks[i].station
                for i in range(len(plan))
                if snap.weights[i] >= 10 and snap.starts[i] is None
            }
            cands = [i for i in race if snap.weights[i] < 10 and public.tasks[i].station in urgent_stations]
            if cands:
                i = max(cands, key=lambda j: public.tasks[j].nominal)
                return plan, "selective", (len(public.robots) + public.tasks[i].station,), out_tm
            return plan, "optimistic", (), out_tm
        if arm == "reconcile_frontier":
            cov = frontier_cover(public, snap, plan, out_tm)
            return plan, ("selective" if cov else "optimistic"), cov, out_tm
        if arm == "immediate":
            return plan, "atomic", (), out_tm
        raise ValueError(arm)

    return hook


def audit_controlled(public, events, initial, val_mode: str):
    """Independent event-by-event replay audit matching coguard.audit._replay."""
    from itertools import chain

    n = len(public.robots)
    starts, finishes = list(initial.starts), list(initial.finishes)
    pos, legs = list(initial.positions), list(initial.legs)
    reserved, outages = set(initial.reservations), list(initial.unavailable_until)
    weights, deadlines = list(initial.weights), list(initial.deadlines)
    plan, epoch, prev = initial.plan, initial.epoch, initial.now
    occupied = {}
    held, spans, stages = {}, [], {}
    commits = aborts = 0
    live = None

    def close(a, b):
        return abs(a - b) <= 1e-7

    def snapshot(t):
        from coguard.instances import Snapshot
        return Snapshot(
            t, epoch, plan, tuple(starts), tuple(finishes), tuple(pos), tuple(legs),
            tuple(sorted(reserved)), tuple(outages), tuple(weights), tuple(deadlines),
        )

    def verify(tx, t):
        ob = tx["obs"]
        if ob["epoch"] != epoch or ob["old"] != plan:
            return plan, False
        cand = ob["candidate"]
        assert valid_plan(public, cand)
        stale = [i for i in tx["changes"] if starts[i] is not None]
        stale_team = [i for i in stale if cand[i].team != plan[i].team]
        if val_mode == "strict":
            if stale:
                return plan, False
            rows = cand
            if rows == plan:
                return plan, False
            snap = snapshot(t)
            ok = forecast(public, snap, rows).wt - forecast(public, snap, plan).wt <= EPS
            return (rows if ok else plan), ok
        if val_mode == "prio_only":
            if stale_team:
                return plan, False
            rows = tuple(plan[i] if starts[i] is not None else cand[i] for i in range(len(plan)))
            if rows == plan:
                return plan, False
            snap = snapshot(t)
            ok = forecast(public, snap, rows).wt - forecast(public, snap, plan).wt <= EPS
            return (rows if ok else plan), ok
        if val_mode == "filter_only":
            rows = tuple(plan[i] if starts[i] is not None else cand[i] for i in range(len(plan)))
            return (rows, True) if rows != plan else (plan, False)
        rows = tuple(plan[i] if starts[i] is not None else cand[i] for i in range(len(plan)))
        if rows == plan:
            return plan, False
        snap = snapshot(t)
        ok = forecast(public, snap, rows).wt - forecast(public, snap, plan).wt <= EPS
        return (rows if ok else plan), ok

    for e in events:
        t, k = e["t"], e["event"]
        assert math.isfinite(t) and t >= prev - EPS
        prev = t
        if k == "WAVE":
            for i in e["urgent"]:
                if starts[i] is None:
                    weights[i] = 12.0
                    deadlines[i] = min(deadlines[i], t + e["due_after"])
            for r, dur in e["outages"]:
                outages[r] = max(outages[r], t + dur)
        elif k == "DECISION":
            pass
        elif k == "DISPATCH":
            i = e["task"]
            assert starts[i] is None and i not in reserved and e["team"] == plan[i].team and e["epoch"] == epoch
            edge = set(public.resources(i, plan[i]))
            other = set(chain.from_iterable(public.resources(j, plan[j]) for j in reserved))
            assert edge.isdisjoint(other) and all(starts[p] is not None for p in public.tasks[i].pred)
            reserved.add(i)
        elif k == "DEPART":
            r, i = e["robot"], e["task"]
            assert i in reserved and r in plan[i].team and legs[r] is None and r not in occupied
            assert pos[r] == e["origin"] and t + EPS >= outages[r]
            legs[r] = (e["dest"], t + public.travel(r, pos[r], e["dest"]))
        elif k == "ARRIVE":
            r = e["robot"]
            assert legs[r] is not None and legs[r][0] == e["dest"] and close(legs[r][1], t)
            pos[r], legs[r] = e["dest"], None
        elif k == "START":
            i, s = e["task"], public.tasks[e["task"]].station
            edge = public.resources(i, plan[i])
            assert starts[i] is None and i in reserved and e["epoch"] == epoch and e["team"] == plan[i].team
            assert all(finishes[p] is not None for p in public.tasks[i].pred)
            assert all(r not in occupied for r in edge)
            assert all(r not in edge for _, r in held)
            assert all(legs[r] is None and pos[r] == s and outages[r] <= t + EPS for r in e["team"])
            starts[i] = t
            reserved.remove(i)
            occupied.update((r, i) for r in edge)
        elif k == "FINISH":
            i = e["task"]
            assert starts[i] is not None and finishes[i] is None and t + EPS >= starts[i]
            for r in public.resources(i, plan[i]):
                assert occupied.pop(r, None) == i
            finishes[i] = t
        elif k == "OBSERVE":
            aid = e["id"]
            assert aid not in stages and live is None and not held and e["old"] == plan and e["epoch"] == epoch
            live = aid
            stages[aid] = dict(obs=e, changes=changed_rows(plan, e["candidate"]), sel=set(), part=set())
        else:
            aid = e["id"]
            tx, ob = stages[aid], stages[aid]["obs"]
            if k == "INSTALL":
                assert close(t, ob["inst"])
                tx["install"] = t
            elif k == "GUARD":
                cat, r = e["category"], e["resource"]
                assert (cat, r) not in held
                (tx["sel"] if cat == "selected" else tx["part"]).add(r)
                held[cat, r] = (aid, t)
            elif k == "PREPARE":
                rows, ok = verify(tx, t)
                assert ok == e["positive"] and rows == e["proposed"]
                tx["positive"] = ok
            elif k in ("ACK", "NEGATIVE_ACK"):
                pass
            elif k in ("COMMIT", "ABORT"):
                rows, ok = verify(tx, t)
                if k == "COMMIT":
                    assert ok and rows == e["plan"] and e["epoch"] == epoch + 1
                    assert all(starts[i] is None or rows[i] == plan[i] for i in range(len(plan)))
                    plan, epoch = rows, epoch + 1
                    reserved.clear()
                    commits += 1
                else:
                    aborts += 1
                tx["closed"] = t
                live = None
            elif k == "RELEASE":
                key = (e["category"], e["resource"])
                assert key in held and held[key][0] == aid and close(t, tx["closed"])
                _, begin = held.pop(key)
                spans.append((key[1], begin, t, key[0]))
            else:
                raise AssertionError(f"Unknown event {k}")

    assert not held and not occupied and live is None
    assert all(v is not None for v in finishes) and all(leg is None for leg in legs)
    sums = Counter()
    last = {}
    rt = 0.0
    for r, a, b, cat in sorted(spans):
        sums[cat] += b - a
        rt += max(0.0, b - max(a, last.get(r, a)))
        last[r] = max(b, last.get(r, a))
    urgent = [i for i, w in enumerate(weights) if w >= 10]
    return dict(
        WT=sum(w * max(0.0, f - d) for w, f, d in zip(weights, finishes, deadlines)),
        urgent_on_time_rate=sum(finishes[i] <= deadlines[i] + EPS for i in urgent) / len(urgent),
        urgent_count=len(urgent),
        RT_selected=sums["selected"],
        RT_participant=sums["participant"],
        RT_total=rt,
        commit_rate=commits / (commits + aborts) if (commits + aborts) else 1.0,
        commits=commits,
        aborts=aborts,
        completed=len(finishes),
        audit_pass=True,
        guard_bypasses=0,
        occupancy_overlaps=0,
        precedence_violations=0,
        invalid_commits=0,
        open_guards=0,
    )


def run_case(args):
    regime, size, topology, seed = args
    public, private = generate_instance(seed, size, topology, "multi_wave", held_out=True)
    tm = Timing(**TIMING_ARGS)

    if regime in ("calendar_init", "atc_calendar_init"):
        snap0 = initial_snapshot(public)
        plan0, _, _, _ = dynamic_rec(public, snap0, tm)
        assert valid_plan(public, plan0)
        public = make_public(
            public.stations,
            public.robots,
            public.tasks,
            plan0,
            public.alpha_min,
            public.alpha_max,
            public.tail,
        )

    planner_name = "atc" if regime == "atc_calendar_init" else "calendar"
    out_rows = []
    first_obs_ref = None
    first_plan_ref = None
    first_urgent_ref = None

    for arm in ARMS:
        val_mode = arm if arm in ("strict", "prio_only", "filter_only") else "reconcile"
        hook = make_policy(arm, planner_name=planner_name)
        first_seen = []

        def wrapped(pub, snap, timing):
            res = hook(pub, snap, timing)
            if not first_seen:
                first_seen.append((snap, res[0]))
            return res

        floor = ControlledFloor(
            public,
            initial_snapshot(public),
            private.actual_durations,
            private.waves,
            wrapped,
            tm,
            reconcile=(val_mode != "strict"),
            collect_pairs=False,
            val_mode=val_mode,
        )
        floor.run()
        if val_mode == "reconcile":
            metrics = audit_trace(public, Result(floor.events, {}, floor.pairs), require_pairs=False)
            metrics["open_guards"] = 0
            ctrl_metrics = audit_controlled(public, floor.events, initial_snapshot(public), val_mode)
            assert abs(metrics["WT"] - ctrl_metrics["WT"]) < 1e-9
            assert abs(metrics["RT_total"] - ctrl_metrics["RT_total"]) < 1e-9
        else:
            metrics = audit_controlled(public, floor.events, initial_snapshot(public), val_mode)
        assert metrics["audit_pass"], (regime, size, topology, seed, arm, metrics)
        assert metrics["completed"] == len(public.tasks)
        assert metrics["occupancy_overlaps"] == 0
        assert metrics["precedence_violations"] == 0
        assert metrics["guard_bypasses"] == 0
        assert metrics["invalid_commits"] == 0
        assert metrics["open_guards"] == 0

        # Check matched initial snapshot and first proposal across all 7 arms
        assert len(first_seen) == 1
        snap1, plan1 = first_seen[0]
        if first_obs_ref is None:
            first_obs_ref = snap1
            first_plan_ref = plan1
            first_urgent_ref = [i for i, w in enumerate(snap1.weights) if w >= 10]
            assert first_urgent_ref and all(snap1.starts[i] is None for i in first_urgent_ref)
        else:
            assert snap1 == first_obs_ref and plan1 == first_plan_ref

        # Also check no-repair baseline WT on first arm only
        urgent_all = [i for i, w in enumerate(floor.weights) if w >= 10]
        on_time_all = sum(1 for i in urgent_all if floor.finishes[i] <= floor.deadlines[i] + EPS)
        on_time_first = sum(1 for i in first_urgent_ref if floor.finishes[i] <= first_obs_ref.deadlines[i] + EPS)
        attempts = metrics["commits"] + metrics["aborts"]

        wave_map = {w["wave"]: w for w in floor.wave_first_stats}
        row = dict(
            regime=regime,
            arm=arm,
            size=size,
            topology=topology,
            seed=seed,
            WT=metrics["WT"],
            RT_total=metrics["RT_total"],
            RT_selected=metrics["RT_selected"],
            RT_participant=metrics["RT_participant"],
            urgent_count=len(urgent_all),
            on_time=on_time_all,
            urgent_on_time_rate=on_time_all / len(urgent_all),
            first_urgent_count=len(first_urgent_ref),
            first_on_time=on_time_first,
            first_ot_rate=on_time_first / len(first_urgent_ref),
            commits=metrics["commits"],
            aborts=metrics["aborts"],
            attempts=attempts,
            commit_rate=(metrics["commits"] / attempts) if attempts else 1.0,
            partial_commits=sum(1 for a in floor.attempt_outcomes if a["partial"]),
            intact_commits=sum(1 for a in floor.attempt_outcomes if a["committed"] and not a["partial"]),
            w0_pending=wave_map.get(0, {}).get("pending", 0),
            w0_edits=wave_map.get(0, {}).get("edits", 0),
            w0_team_edits=wave_map.get(0, {}).get("team_edits", 0),
            w1_pending=wave_map.get(1, {}).get("pending", 0),
            w1_edits=wave_map.get(1, {}).get("edits", 0),
            w1_team_edits=wave_map.get(1, {}).get("team_edits", 0),
            w2_pending=wave_map.get(2, {}).get("pending", 0),
            w2_edits=wave_map.get(2, {}).get("edits", 0),
            w2_team_edits=wave_map.get(2, {}).get("team_edits", 0),
        )
        out_rows.append(row)
    return out_rows


def bootstrap_contrast(rows_lhs, rows_rhs, metric: str):
    key = lambda r: (r["seed"], r["size"], r["topology"])
    map_l = {key(r): r for r in rows_lhs}
    map_r = {key(r): r for r in rows_rhs}
    ids = sorted(map_l)
    assert ids == sorted(map_r) and len(ids) == 200

    def val(r):
        if metric == "urgent_on_time_rate":
            return Fraction(r["on_time"], r["urgent_count"])
        if metric == "first_ot_rate":
            return Fraction(r["first_on_time"], r["first_urgent_count"])
        if metric == "commit_rate":
            return Fraction(r["commits"], r["attempts"]) if r["attempts"] else Fraction(1, 1)
        return r[metric]

    seed_blocks = defaultdict(list)
    cell_diffs = defaultdict(list)
    left_vals, right_vals = [], []
    for k in ids:
        lv, rv = val(map_l[k]), val(map_r[k])
        left_vals.append(lv)
        right_vals.append(rv)
        d = lv - rv
        seed_blocks[k[0]].append(d)
        cell_diffs[f"{k[1]}_{k[2]}"].append(float(d))

    block_means = np.array([float(sum(v) / len(v)) for _, v in sorted(seed_blocks.items())])
    assert len(block_means) == 50
    rng = np.random.default_rng(20261210)
    idx = rng.integers(0, 50, size=(10000, 50))
    lo, hi = np.percentile(block_means[idx].mean(axis=1), [2.5, 97.5])
    pratt_p = exact_pratt_p(block_means.tolist())
    return dict(
        lhs_mean=float(sum(left_vals) / len(left_vals)),
        rhs_mean=float(sum(right_vals) / len(right_vals)),
        diff=float(block_means.mean()),
        lo=float(lo),
        hi=float(hi),
        pratt_p=float(pratt_p),
        blocks_neg_eq_pos=[
            int((block_means < -1e-12).sum()),
            int((np.abs(block_means) <= 1e-12).sum()),
            int((block_means > 1e-12).sum()),
        ],
        by_cell={c: float(fmean(vs)) for c, vs in sorted(cell_diffs.items())},
    )


def verify_against_existing_scope(rows):
    """Cross-check random_init calendar runs against frozen scope.json."""
    scope = json.loads(SCOPE_PATH.read_text(encoding="utf-8"))
    orders = scope["orders"]
    mapping = {"reconcile_guard": "default", "reconcile": "staged", "immediate": "immediate"}
    ref = {
        (o["rule"], o["size"], o["topology"], o["seed"]): o
        for o in orders
        if o["planner"] == "calendar"
    }
    checked = 0
    for r in rows:
        if r["regime"] == "random_init" and r["arm"] in mapping:
            o = ref[(mapping[r["arm"]], r["size"], r["topology"], r["seed"])]
            assert abs(r["WT"] - o["WT"]) < 1e-9, (r, o)
            assert abs(r["RT_total"] - o["RT_total"]) < 1e-9, (r, o)
            assert abs(r["commit_rate"] - o["commit_rate"]) < 1e-12, (r, o)
            assert r["on_time"] == len(o["on_time"]) and r["urgent_count"] == len(o["urgent"])
            assert r["first_on_time"] == len(o["first_on_time"]) and r["first_urgent_count"] == len(o["first"])
            checked += 1
    assert checked == 600
    return checked


def compute_wave_audit():
    """Exact wave-by-wave breakdown from frozen start_audit.csv and scope.json."""
    ledger_path = RELEASE_ROOT / "supplementary" / "start_audit.csv"
    with ledger_path.open(newline="", encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    scope = json.loads(SCOPE_PATH.read_text(encoding="utf-8"))

    out = {}
    for method in ("always_guard", "coguard2_g"):
        m_out = {}
        for w in (0, 1, 2):
            wrows = [r for r in ledger if r["method"] == method and int(r["wave"]) == w]
            commits = sum(r["outcome"] != "abort" for r in wrows)
            intact = sum(r["outcome"] == "intact" for r in wrows)
            partial = sum(r["outcome"] in ("pre_install", "pre_prepare") for r in wrows)
            pre_inst = sum(r["outcome"] == "pre_install" for r in wrows)
            pre_prep = sum(r["outcome"] == "pre_prepare" for r in wrows)
            aborts = sum(r["outcome"] == "abort" for r in wrows)
            with_team = sum(int(r["team_changes"]) > 0 and r["outcome"] != "abort" for r in wrows)
            prio_only = commits - with_team
            p_edits = sum(int(r["edits"]) for r in wrows if r["outcome"] in ("pre_install", "pre_prepare"))
            p_ret = sum(int(r["retained"]) for r in wrows if r["outcome"] in ("pre_install", "pre_prepare"))
            p_stale = sum(int(r["started_at_prepare"]) for r in wrows if r["outcome"] in ("pre_install", "pre_prepare"))

            srows = [
                x
                for x in scope["attempts"]
                if x["method"] == method and x["wave"] == w and x["retry"] == 0
            ]
            pend = sum(x["pending"] for x in srows)
            ed = sum(x["edits"] for x in srows)
            te = sum(x["team_edits"] for x in srows)
            pos = [x for x in srows if x["positive"]]
            full_st = sum(x["stations"] == x["station_count"] for x in pos)

            m_out[f"wave{w}"] = dict(
                attempts=len(wrows),
                intact=intact,
                prio_only=prio_only,
                commits=commits,
                partial=partial,
                pre_install=pre_inst,
                pre_prepare=pre_prep,
                aborts=aborts,
                with_team=with_team,
                partial_edits=p_edits,
                partial_retained=p_ret,
                partial_stale=p_stale,
                first_pending=pend,
                first_edits=ed,
                first_edit_fraction=ed / pend,
                first_team_edits=te,
                first_team_fraction=te / pend,
                first_positive=len(pos),
                first_full_stations=full_st,
            )
        out[method] = m_out
    return out


def main():
    t0 = time.perf_counter()
    tasks = [
        (regime, size, topology, seed)
        for regime in REGIMES
        for size in SIZES
        for topology in TOPOLOGIES
        for seed in SEEDS
    ]
    workers = min(8, os.cpu_count() or 4)
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for batch in ex.map(run_case, tasks, chunksize=5):
            all_rows.extend(batch)
    elapsed = time.perf_counter() - t0
    assert len(all_rows) == len(REGIMES) * len(ARMS) * 200 == 4200

    matched_scope = verify_against_existing_scope(all_rows)

    # Extract exact verifiable Hub 36005 wave-0 timeline holds from frozen case study
    hub_path = RELEASE_ROOT / "data" / "case_study" / "medium_hub_36005_coguard2_full.json"
    hub = json.loads(hub_path.read_text(encoding="utf-8"))
    tx1_locks = defaultdict(list)
    for ev in hub["events"]:
        if ev.get("id") == 1 and ev["event"] in ("LOCK", "UNLOCK"):
            tx1_locks[ev["r"]].append((ev["event"], ev.get("category", ev.get("why")), ev["t"]))
    s0_ev = tx1_locks[16]
    r0_ev = tx1_locks[0]
    for r in range(20):
        if r != 16:
            assert len(tx1_locks[r]) == 2 and abs(tx1_locks[r][0][2] - r0_ev[0][2]) < 1e-12
            assert abs(tx1_locks[r][1][2] - r0_ev[1][2]) < 1e-12
    ev_prep = next(e for e in hub["events"] if e.get("id") == 1 and e["event"] == "PREPARED")
    ev_ack_deliv = next(e for e in hub["events"] if e.get("id") == 1 and e["event"] == "DELIVER" and e.get("message") == "PREPARE_ACK")
    ev_rel_deliv = next(e for e in hub["events"] if e.get("id") == 1 and e["event"] == "DELIVER" and e.get("message") == "RELEASE")
    ev_s44 = next(e for e in hub["events"] if e["event"] == "START" and e.get("task") == 44)
    ev_s57 = next(e for e in hub["events"] if e["event"] == "START" and e.get("task") == 57)
    ev_f57 = next(e for e in hub["events"] if e["event"] == "FINISH" and e.get("task") == 57)
    hub_timeline = dict(
        start_44=ev_s44["t"],
        start_57=ev_s57["t"],
        finish_57=ev_f57["t"],
        prepare=ev_prep["t"],
        prepare_ack_delivered=ev_ack_deliv["t"],
        release_delivered=ev_rel_deliv["t"],
        s0_total_hold=s0_ev[2][2] - s0_ev[0][2],
        s0_early_hold=s0_ev[1][2] - s0_ev[0][2],
        participant_hold=r0_ev[1][2] - r0_ev[0][2],
        participant_count=len(tx1_locks),
        other_participant_count=len(tx1_locks) - 1,
    )

    summary = dict(
        provenance=dict(
            planners="dynamic_rec (calendar rule) and atc_resident_rec (localized ATC), deterministic pure Python",
            workloads="Exp 3A 200 three-wave cases (seeds 32000-32049, Medium/Large x Balanced/Hub)",
            timing=TIMING_ARGS,
            regimes=list(REGIMES),
            arms=list(ARMS),
            total_episodes=len(all_rows),
            matched_frozen_scope_orders=matched_scope,
            elapsed_seconds=round(elapsed, 2),
            python=platform.python_version(),
            machine=platform.machine(),
            bootstrap_draws=10000,
            bootstrap_seed=20261210,
        ),
        hub_timeline=hub_timeline,
        wave_audit=compute_wave_audit(),
        regimes={},
    )

    contrast_pairs = (
        ("prio_only", "strict"),
        ("reconcile", "strict"),
        ("reconcile", "prio_only"),
        ("filter_only", "reconcile"),
        ("reconcile_guard", "reconcile"),
        ("reconcile_frontier", "reconcile"),
        ("reconcile_guard", "reconcile_frontier"),
        ("immediate", "reconcile"),
        ("immediate", "reconcile_guard"),
    )

    for regime in REGIMES:
        r_rows = [r for r in all_rows if r["regime"] == regime]
        by_arm = {arm: [r for r in r_rows if r["arm"] == arm] for arm in ARMS}
        arm_summary = {}
        for arm, arows in by_arm.items():
            arm_summary[arm] = dict(
                n=len(arows),
                WT=fmean(r["WT"] for r in arows),
                RT_total=fmean(r["RT_total"] for r in arows),
                RT_selected=fmean(r["RT_selected"] for r in arows),
                RT_participant=fmean(r["RT_participant"] for r in arows),
                urgent_on_time_rate=fmean(r["urgent_on_time_rate"] for r in arows),
                first_ot_rate=fmean(r["first_ot_rate"] for r in arows),
                commit_rate=fmean(r["commit_rate"] for r in arows),
                commits_sum=sum(r["commits"] for r in arows),
                aborts_sum=sum(r["aborts"] for r in arows),
                attempts_sum=sum(r["attempts"] for r in arows),
                intact_sum=sum(r["intact_commits"] for r in arows),
                partial_sum=sum(r["partial_commits"] for r in arows),
                w0_edit_frac=sum(r["w0_edits"] for r in arows) / sum(r["w0_pending"] for r in arows),
                w0_team_frac=sum(r["w0_team_edits"] for r in arows) / sum(r["w0_pending"] for r in arows),
                w1_edit_frac=sum(r["w1_edits"] for r in arows) / sum(r["w1_pending"] for r in arows),
                w1_team_frac=sum(r["w1_team_edits"] for r in arows) / sum(r["w1_pending"] for r in arows),
                w2_edit_frac=sum(r["w2_edits"] for r in arows) / sum(r["w2_pending"] for r in arows),
                w2_team_frac=sum(r["w2_team_edits"] for r in arows) / sum(r["w2_pending"] for r in arows),
            )
        contrasts = {}
        for lhs, rhs in contrast_pairs:
            cname = f"{lhs}_minus_{rhs}"
            contrasts[cname] = {
                m: bootstrap_contrast(by_arm[lhs], by_arm[rhs], m)
                for m in ("WT", "RT_total", "urgent_on_time_rate", "first_ot_rate", "commit_rate")
            }
        summary["regimes"][regime] = dict(arms=arm_summary, contrasts=contrasts)

    out_dir = Path(os.environ["COGUARD_OUTPUT"]) if os.environ.get("COGUARD_OUTPUT") else (Path.cwd() / "controlled_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "controlled_mechanisms.csv"
    out_json = out_dir / "controlled_mechanisms.json"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Completed {len(all_rows)} audited episodes in {elapsed:.2f}s (matched {matched_scope}/600 frozen scope orders).")
    for regime in REGIMES:
        print(f"\n=== Regime: {regime} ===")
        for arm in ARMS:
            a = summary["regimes"][regime]["arms"][arm]
            print(
                f"  {arm:18s}: WT={a['WT']:8.1f}  OT={a['urgent_on_time_rate']*100:5.1f}%  "
                f"RT={a['RT_total']:6.1f} (sel={a['RT_selected']:5.1f}, part={a['RT_participant']:5.1f})  "
                f"Commit={a['commit_rate']*100:5.1f}%  w0_ed={a['w0_edit_frac']*100:5.1f}% (team={a['w0_team_frac']*100:4.1f}%)"
            )
        print("  -- Key paired contrasts (lhs - rhs) --")
        for lhs, rhs in contrast_pairs:
            c = summary["regimes"][regime]["contrasts"][f"{lhs}_minus_{rhs}"]
            wt, rt = c["WT"], c["RT_total"]
            print(
                f"  {lhs:18s} - {rhs:18s}: dWT={wt['diff']:+8.1f} [{wt['lo']:+8.1f}, {wt['hi']:+8.1f}] (p={wt['pratt_p']:.3g}) | "
                f"dRT={rt['diff']:+6.2f} [{rt['lo']:+6.2f}, {rt['hi']:+6.2f}]"
            )


if __name__ == "__main__":
    main()
