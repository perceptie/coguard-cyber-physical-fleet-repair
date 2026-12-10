import copy
import itertools
import random
import unittest
from dataclasses import replace

from coguard.audit import TraceViolation
from coguard.baselines import POLICIES, decide
from coguard.forecast import forecast
from coguard.formal import (changed_rows, compute_active_race_set, reconcile_suffix,
                            solve_direct_cover, static_d_value)
from coguard.instances import Private, Robot, Row, Task, Timing, Wave, generate_instance, make_public
from coguard.planner import commit_aware_repair, trim_tasks
from coguard.simulator import audit_trace, initial_snapshot, simulate


def fixture(tasks, rows, stations=2, spare=False):
    robots = [Robot(k, 30., s) for s in range(stations) for k in (0, 1)]
    if spare:
        robots.append(Robot(0, 30., 0))
    return make_public([(10.+30*s, 30.) for s in range(stations)], robots, tasks,
                       [Row(8, team) for team in rows])


def task(station, duration=4., pred=(), w=1., deadline=1.):
    return Task(station, (0, 1), duration, pred, w, deadline)


def draws(public):
    return Private([t.nominal for t in public.tasks], (Wave(0., (), 0.),))


def fixed(edits, mode, guard=(), trim=()):
    def choose(p, snap, tm):
        rows = list(snap.plan)
        for i, row in edits.items():
            if snap.starts[i] is None:
                rows[i] = row
        candidate = trim_tasks(snap, tuple(rows), trim)
        guards = guard(p, snap, candidate, tm) if callable(guard) else guard
        return candidate, mode, guards, tm
    return choose


class CoreTests(unittest.TestCase):
    def test_all_presets_layout_roles_duration_and_bursts(self):
        for scale in ("small", "medium", "large", "xl", "xxl"):
            for topo in ("balanced", "hub", "multi_zone", "ring_corridor"):
                p, q = generate_instance(20001, scale, topo, roles=2 if topo=="balanced" else 3)
                self.assertTrue(all(0 <= a <= 100 for s in p.stations for a in s))
                self.assertTrue(all(.75*t.nominal <= d <= 1.9*t.nominal
                                    for t, d in zip(p.tasks, q.actual_durations)))
                self.assertEqual(len(q.waves), 3)
                if topo=="hub":
                    share = sum(t.station == 0 for t in p.tasks)/len(p.tasks)
                    self.assertTrue(.6 <= share <= .7)
        p, q = generate_instance(20002, "small", "ring_corridor", tail="lognormal")
        self.assertTrue(simulate(p, q, "imminence_heur").metrics["audit_pass"])

    def test_zero_future_duration_leakage_all_policies(self):
        p, q = generate_instance(20003, "small", "hub")
        snap = initial_snapshot(p)
        snap = replace(snap, weights=tuple(10. if i%4==0 else 1. for i in range(len(p.tasks))))
        self.assertFalse(hasattr(p, "actual_durations") or hasattr(snap, "actual_durations") or hasattr(p, "seed"))
        before = [decide(name, p, snap, Timing()) for name in POLICIES]
        q.actual_durations[:] = [1.e8]*len(p.tasks)
        q.waves = ()
        self.assertEqual(before, [decide(name, p, snap, Timing()) for name in POLICIES])

    def test_all_policies_randomized_protocol_and_completion(self):
        for j, (topo, regime) in enumerate(itertools.product(
                ("balanced", "hub", "multi_zone", "ring_corridor"), ("single_wave", "multi_wave"))):
            p, q = generate_instance(20005+j, "small", topo, regime)
            for name in POLICIES:
                with self.subTest(topo=topo, regime=regime, policy=name):
                    out = simulate(p, q, name)
                    m = out.metrics
                    self.assertEqual(m["completed"], 24)
                    self.assertEqual(sum(m[x] for x in ("guard_bypasses", "occupancy_overlaps",
                                                        "precedence_violations", "invalid_commits")), 0)
                    self.assertTrue(m["audit_pass"])
                    self.assertLessEqual(m["RT_total"], m["RT_participant"]+m["RT_selected"]+1.e-7)

    def test_zero_wait_last_acquisition_precedes_prepare_at_same_time(self):
        p, q = generate_instance(20001, "medium", "balanced")
        def guarded(public, snap, tm):
            plan = decide("rescue_pause", public, snap, tm)[0]
            return plan, "strict", (0, 1), tm
        run = simulate(p, q, guarded, Timing(c=.2, w_wait=0))
        self.assertTrue(run.metrics["audit_pass"])
        prepares = [e for e in run.events if e["event"] == "PREPARE"]
        self.assertTrue(prepares)
        for event in prepares:
            last = next(e for e in run.events if e["event"] == "GUARD" and e["category"] == "selected"
                        and e["id"] == event["id"] and e["resource"] == 1)
            self.assertEqual(last["t"], event["t"])
            self.assertLess(run.events.index(last), run.events.index(event))

    def test_trace_corruption_rejected(self):
        p, q = generate_instance(20010, "small", "hub")
        out = simulate(p, q, "rescue_pause")
        for mutation in ("travel", "epoch", "completion", "guard", "receipt", "counterfactual"):
            trace = copy.deepcopy(out)
            if mutation == "travel":
                e = next(e for e in trace.events if e["event"] == "ARRIVE")
                e["dest"] = -1
            elif mutation == "epoch":
                next(e for e in trace.events if e["event"] == "START")["epoch"] += 1
            elif mutation == "completion":
                trace.events.pop(next(i for i,e in reversed(list(enumerate(trace.events))) if e["event"] == "FINISH"))
            elif mutation == "guard":
                trace.events.pop(next(i for i,e in enumerate(trace.events) if e["event"] == "GUARD"))
            elif mutation == "receipt":
                next(e for e in trace.events if e["event"] == "PREPARE")["positive"] ^= True
            else:
                trace.pairs[0][3][0]["suppress"] = False
            with self.assertRaises(TraceViolation, msg=mutation):
                audit_trace(p, trace)

    def test_direct_cover_against_exhaustive_oracle(self):
        rng = random.Random(20141)
        universe = range(7)
        for _ in range(20):
            edges = [set(rng.sample(universe, 3)) for j in range(6)]
            red = [(set(rng.sample(universe, 3)), rng.random()) for j in range(5)]
            feasible = [combo for n in range(8) for combo in itertools.combinations(universe, n)
                        if all(not e.isdisjoint(combo) for e in edges)]
            for method in ("exact", "static_d"):
                def score(x):
                    return len(x), static_d_value(x, red) if method == "static_d" else 0., x
                self.assertEqual(solve_direct_cover(edges, method, collateral=red), min(feasible, key=score))
            greedy = set(solve_direct_cover(edges, "weighted_greedy", {r:r+1 for r in universe}))
            self.assertTrue(all(greedy & e for e in edges))
            self.assertTrue(all(any(e.isdisjoint(greedy-{r}) for e in edges) for r in greedy))

    def test_forecast_incremental_and_scaled_wall_clock(self):
        p, q = generate_instance(20012, "medium")
        snap = initial_snapshot(p)
        snap = replace(snap, weights=tuple(10. if i%7==0 else 1. for i in range(len(p.tasks))))
        b = commit_aware_repair(p, snap, 5.)
        self.assertNotEqual(snap.plan, b)
        self.assertEqual(forecast(p,snap,b,forecast(p,snap,snap.plan)), forecast(p,snap,b))
        out = simulate(p,q,"imminence_heur",Timing(ms_per_unit=10.))
        self.assertTrue(out.metrics["audit_pass"])

    def test_theorem1_random_observed_races_are_reachable(self):
        for seed in range(20013, 20020):
            p,q = generate_instance(seed, "small", "hub" if seed%2 else "balanced")
            captures = []
            def hook(p, snap, tm):
                result = decide("occ_retry", p, snap, tm)
                captures.append((snap,result[0]))
                return result
            out = simulate(p,q,hook)
            scopes = [c for c in captures if c[0].plan != c[1]]
            obs = [e for e in out.events if e["event"]=="OBSERVE"]
            self.assertEqual(len(obs), len(scopes))
            for (snap, plan), o in zip(scopes, obs):
                race,_ = compute_active_race_set(p,snap,plan,o["prep"])
                begin = out.events.index(o)
                end = next(j for j in range(begin+1, len(out.events))
                           if out.events[j]["event"]=="PREPARE" and out.events[j]["id"]==o["id"])
                actual = {e["task"] for e in out.events[begin+1:end] if e["event"]=="START"
                          and e["task"] in o["changes"]}
                self.assertLessEqual(actual, race)

    def test_theorem1_strict_cover_and_resource_time_witness(self):
        p = fixture([task(0), task(1,8.),task(1,pred=(1,))], [(0,1),(2,3),(2,3)])
        edits = {0:Row(5,(0,1)),2:Row(5,(2,3))}
        tm = Timing(c=0,g=0,w_wait=.5,delta_phase=.25,max_retries=0)
        snap = initial_snapshot(p)
        b, *_ = fixed(edits,"strict")(p,snap,tm)
        race, slack = compute_active_race_set(p,snap,b,tm.prep(p,0,1))
        self.assertEqual(race,{0})
        self.assertGreater(slack[2],0)
        def cover(items):
            return solve_direct_cover(p.resources(i,snap.plan[i]) for i in items)
        full, scoped = cover(edits), cover(race)
        self.assertLess(len(scoped),len(full))
        a,b = [simulate(p,draws(p),fixed(edits,"strict",g),tm).metrics for g in (full,scoped)]
        self.assertLess(b["RT_total"],a["RT_total"])
        self.assertEqual((a["commits"], b["commits"]), (1,1))

    def test_theorem2_priority_and_team_race_rescue(self):
        p = fixture([task(0),task(1,8.),task(1,pred=(1,))], [(0,1),(2,3),(2,3)],spare=True)
        tm = Timing(c=.1,g=0,w_wait=.25,delta_phase=.15,max_retries=0)
        for first in (Row(2,(0,1)), Row(2,(4,1))):
            edits = {0:first,2:Row(3,(2,3))}
            outputs = [simulate(p,draws(p),fixed(edits,"occ"),tm,reconcile=v) for v in (False,True)]
            self.assertEqual([o.metrics["commit_rate"] for o in outputs],[0.,1.])
            committed = next(e for e in outputs[1].events if e["event"]=="COMMIT")
            self.assertEqual(committed["plan"][0],p.initial_plan[0])
            self.assertEqual(committed["plan"][2],edits[2])
            self.assertTrue(outputs[1].metrics["audit_pass"])

    def test_reconciliation_rejects_degrading_illegal_and_empty_suffixes(self):
        p = fixture([task(0,w=10.),task(0)], [(0,1),(0,1)], stations=1)
        s = initial_snapshot(p)
        for b, prefix, reason in (
            ((Row(12,(0,1)),p.initial_plan[1]),(), "degrading"),
            ((Row(2,(0,0)),p.initial_plan[1]),(), "invalid_row"),
            ((Row(2,(0,1)),p.initial_plan[1]),(0,), "empty_suffix")):
            _, ok, stats = reconcile_suffix(p,s,s.plan,b,prefix)
            self.assertFalse(ok)
            self.assertEqual(stats["reason"],reason)

    def test_inflight_legs_survive_atomic_reassignment_and_robot_outage(self):
        p = fixture([task(1),task(0,pred=(0,))], [(0,1),(0,1)], spare=True)
        q = Private([4.,4.], (Wave(.25,(),1.,((1,2.),)),))
        edits = {0:Row(2,(2,3)),1:Row(3,(0,1))}
        out = simulate(p,q,fixed(edits,"atomic"),Timing(c=0),reconcile=False)
        arrivals = [(e["robot"],e["t"]) for e in out.events if e["event"]=="ARRIVE"]
        self.assertTrue((0,1.) in arrivals and (1,1.) in arrivals)
        self.assertEqual(out.metrics["commits"],1)
        self.assertTrue(out.metrics["audit_pass"])

    def test_free_member_stages_while_station_and_teammate_are_occupied(self):
        p = fixture([task(0,8.),task(0,pred=(0,))], [(0,1),(0,3)])
        out = simulate(p,Private([8.,4.],()),"no_update")
        leg = next(e for e in out.events if e["event"]=="DEPART" and e["robot"]==3)
        arrive = next(e for e in out.events if e["event"]=="ARRIVE" and e["robot"]==3)
        finish = next(e for e in out.events if e["event"]=="FINISH" and e["task"]==0)
        start = next(e for e in out.events if e["event"]=="START" and e["task"]==1)
        self.assertEqual((leg["t"],arrive["t"],finish["t"],start["t"]), (0.,1.,8.,8.))

    def test_quantile_floor_can_miss_an_unbounded_tail_race(self):
        p = fixture([task(0,8.), task(0,pred=(0,))], [(0,1),(0,1)], stations=1)
        p = replace(p,tail="lognormal")
        s = initial_snapshot(p)
        b = (s.plan[0],Row(2,(0,1)))
        safe,_ = compute_active_race_set(p,s,b,2.)
        quantile,_ = compute_active_race_set(p,s,b,2.,alpha_min=.75)
        self.assertEqual(safe,{1})
        self.assertFalse(quantile)
        q = Private([1.,4.],(Wave(0.,(),1.),))
        out = simulate(p,q,fixed({1:b[1]},"occ"),Timing(c=0,g=0,w_wait=1/3,max_retries=0))
        self.assertEqual(out.metrics["aborts"],1)

    def test_theorem3a_every_static_cover_delays_hub_chain_linearly(self):
        tm = Timing(c=0,g=0,w_wait=1,delta_phase=.25,max_retries=0)
        for n in (4,8,16,32):
            tasks = [task(0,pred=(i-1,) if i else ()) for i in range(n)]
            tasks += [task(0,pred=(n-1,)),task(1,8.),task(1,pred=(n+1,))]
            p = fixture(tasks, [(0,1)]*(n+1)+[(2,3)]*2)
            edits = {n:Row(6,(0,1)),n+2:Row(6,(2,3))}
            ref = simulate(p,draws(p),fixed(edits,"optimistic"),tm).metrics["WT"]
            trim = simulate(p,draws(p),fixed(edits,"trim",trim=(n,)),tm).metrics["WT"]
            edges = [set(p.resources(i, p.initial_plan[i])) for i in edits]
            resources = sorted(set.union(*edges))
            for k in range(len(resources)+1):
                for cover in itertools.combinations(resources,k):
                    if all(not edge.isdisjoint(cover) for edge in edges):
                        guard = simulate(p,draws(p),fixed(edits,"strict",cover),tm).metrics["WT"]
                        self.assertGreaterEqual(guard-max(ref,trim),3.9*n)

    def test_theorem3b_optimistic_nonpreemptive_seizure_delays_urgent_chain_linearly(self):
        tm = Timing(c=0,g=0,w_wait=.5,delta_phase=.25,max_retries=4)
        for n in (4,8,16,32):
            tasks = [task(0,8.)]+[task(0,pred=(i-1,) if i>1 else (),w=10.) for i in range(1,n+1)]
            p = fixture(tasks,[(0,1)]*(n+1),stations=1)
            edits = {0:Row(13,(0,1)),1:Row(1,(0,1))}
            def scope(p,snap,b,tm):
                race,_ = compute_active_race_set(p,snap,b,tm.prep(p,snap.now,1))
                return solve_direct_cover(p.resources(i,snap.plan[i]) for i in race)
            occ = simulate(p,draws(p),fixed(edits,"occ"),tm).metrics
            guarded = simulate(p,draws(p),fixed(edits,"selective",scope),tm).metrics
            self.assertGreaterEqual(occ["WT"]-guarded["WT"],50*n)
            self.assertGreaterEqual(occ["aborts"],1)
            self.assertEqual(guarded["aborts"],0)


if __name__ == "__main__":
    unittest.main()
