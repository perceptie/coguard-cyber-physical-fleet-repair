"""W7 policy contract, information boundary, equivariance, training and timing checks."""
import inspect
import os
from dataclasses import replace
from time import perf_counter_ns
import unittest
from unittest.mock import patch

import numpy as np
import torch

from coguard.baselines import decide
from coguard.formal import compute_active_race_set
from coguard.hgat_repair import (ABLATIONS, CoGuardRepairPolicy, SIGMA, TEMPERATURE,
                                 admit, build_repair_graph, decode_teams, host_scores, likelihood,
                                 make_trace, rank_priorities)
from coguard.instances import Row, Timing, generate_instance, make_public, valid_plan
from coguard.lns_baseline import atc_resident_rec, greedy_rec, lns_rec
from coguard.planner import commit_blind_repair
from coguard.forecast import forecast
from coguard.runtime_limits import torch_threads
from coguard.simulator import simulate
from coguard.train_hgat_repair import training_case


def observation(size="small", topology="hub", roles=3):
    p, q = generate_instance(20002, size, topology, roles=roles)
    snaps = []
    def collect(public, snap, tm):
        snaps.append(snap)
        return snap.plan, "none", (), tm
    simulate(p, q, collect, collect_pairs=False)
    return p, q, snaps[0]


def relabel(p, snap):
    rng = np.random.default_rng(471)
    r, s = rng.permutation(len(p.robots)), rng.permutation(len(p.stations))
    # Pick another valid topological labeling, including unrelated ready tasks.
    candidates = set(range(len(p.tasks)))
    t = []
    while candidates:
        ready = sorted(i for i in candidates if not candidates.intersection(p.tasks[i].pred))
        selected = int(rng.choice(ready))
        t.append(selected)
        candidates.remove(selected)
    t = np.array(t)
    ti, ri, si = np.argsort(t), np.argsort(r), np.argsort(s)
    def perm(x, order):
        return tuple(x[j] for j in order)
    def rows(plan):
        return tuple(Row(plan[i].priority, tuple(int(ri[j]) for j in plan[i].team)) for i in t)
    tasks = [replace(p.tasks[i], station=int(si[p.tasks[i].station]),
                     pred=tuple(sorted(int(ti[j]) for j in p.tasks[i].pred))) for i in t]
    robots = [replace(p.robots[j], home=int(si[p.robots[j].home])) for j in r]
    renamed = make_public(perm(p.stations, s), robots, tasks, rows(p.initial_plan), p.alpha_min, p.alpha_max, p.tail)
    new_snap = replace(snap, plan=rows(snap.plan), starts=perm(snap.starts, t), finishes=perm(snap.finishes,t),
                       positions=tuple(int(si[snap.positions[j]]) for j in r),
                       legs=tuple(None if snap.legs[j] is None else (int(si[snap.legs[j][0]]),snap.legs[j][1])
                                  for j in r), reservations=tuple(sorted(int(ti[i]) for i in snap.reservations)),
                       unavailable_until=perm(snap.unavailable_until,r), weights=perm(snap.weights,t),
                       deadlines=perm(snap.deadlines,t))
    return renamed, new_snap, t, r, s, rows


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch_threads()
        torch.manual_seed(317)
        cls.ckpt = os.getenv("W7_CHECKPOINT")
        cls.ctrl = CoGuardRepairPolicy(cls.ckpt)
        cls.model = cls.ctrl.model

    @torch.inference_mode()
    def test_public_only(self):
        self.assertEqual(list(inspect.signature(build_repair_graph).parameters), ["public","snap","timing"])
        p, q, snap = observation()
        before = build_repair_graph(p,snap,Timing())
        a = self.ctrl(p,snap,Timing())
        q.actual_durations[:] = [99999. for _ in p.tasks]
        q.waves = ()
        after = build_repair_graph(p,snap,Timing())
        for name in before.__dataclass_fields__:
            x, y = getattr(before,name), getattr(after,name)
            if isinstance(x,np.ndarray):
                np.testing.assert_array_equal(x,y)
            else:
                self.assertEqual(x,y)
        self.assertEqual(a,self.ctrl(p,snap,Timing()))
        # Direct checks on physical fields catch target leakage and coordinate confusion.
        for i in after.pending:
            for r in range(len(p.robots)):
                self.assertAlmostEqual(float(after.pair[i,r,0]),
                                       p.travel(r,snap.positions[r],p.tasks[i].station)/p.median, places=5)
                self.assertEqual(after.pair[i,r,3], r in snap.plan[i].team)
                self.assertAlmostEqual(float(after.pair[i,r,2]),
                                       max(0.,snap.unavailable_until[r]-snap.now)/p.median, places=5)

    @torch.inference_mode()
    def test_permutation_of_public_task_robot_station_ids(self):
        p, _, snap = observation("medium","balanced")
        pp, ss, t, r, s, transform = relabel(p, snap)
        a, b = [build_repair_graph(pub, state, Timing()) for pub,state in ((p,snap),(pp,ss))]
        for name, order in (("task",t),("robot",r),("station",s)):
            np.testing.assert_allclose(getattr(a,name)[order],getattr(b,name),atol=1e-6)
        np.testing.assert_allclose(a.pair[t][:,r],b.pair,atol=1e-6)
        u, v = [host_scores(x) for x in self.model([a,b])]
        np.testing.assert_allclose(u[0][t],v[0],atol=8e-5)
        np.testing.assert_allclose(u[1][t][:,r],v[1],atol=8e-5)
        np.testing.assert_allclose(u[2],v[2],atol=8e-5)
        np.testing.assert_allclose(u[3][np.r_[r,len(r)+s]],v[3],atol=8e-5)
        self.assertEqual(transform(self.ctrl(p,snap,Timing())[0]), self.ctrl(pp,ss,Timing())[0])

    @torch.inference_mode()
    def test_mixed_size_batch_and_xxl_closed_loop(self):
        obs = [observation(size) for size in ("small","intermediate","medium","large","xxl")]
        gs = [build_repair_graph(p,s,Timing()) for p,_,s in obs]
        weights = sum(x.numel() for x in self.model.parameters())
        self.assertTrue(150000 <= weights <= 250000)
        batch = self.model(gs)
        for graph, out in zip(gs,batch):
            single = self.model([graph])[0]
            for a,b in zip(out,single):
                torch.testing.assert_close(a,b,atol=8e-5,rtol=2e-5)
        p, q, _ = obs[-1]
        self.assertEqual((len(p.robots),len(p.stations),len(p.tasks)),(100,16,400))
        for variant in ("coguard_g","coguard_s"):
            ctrl = CoGuardRepairPolicy(model=self.model, variant=variant,seed=573)
            result = simulate(p,q,ctrl)
            self.assertTrue(result.metrics["audit_pass"])
            self.assertEqual(result.metrics["completed"],400)
            self.assertGreater(len(result.metrics["decision_ms"]),0)

    def test_ablation_invariants_repeated_roles_and_prefix(self):
        p, q, _ = observation(roles=2)
        self.assertTrue(any(len(set(t.roles)) != len(t.roles) for t in p.tasks))
        for name in ABLATIONS:
            ctrl = CoGuardRepairPolicy(model=self.model,ablation=name)
            def hook(pub,snap,tm):
                action = ctrl(pub,snap,tm)
                plan, mode, guards, _ = action
                self.assertTrue(valid_plan(pub,plan))
                self.assertTrue(all(plan[i]==snap.plan[i] for i in snap.started))
                if name == "no_learned_team":
                    self.assertEqual([x.team for x in plan],[x.team for x in snap.plan])
                if name == "no_learned_prio":
                    graph = build_repair_graph(pub,snap,tm)
                    for i in graph.pending:
                        self.assertEqual(plan[i].priority,0 if graph.task[i,13] else 1 if graph.task[i,14]
                                         else snap.plan[i].priority)
                if mode != "none" and name in ("no_reconcile","no_imminence","always_guard"):
                    self.assertEqual(mode, "selective" if name=="always_guard" else "strict")
                    def race(k):
                        if name=="no_imminence":
                            return [i for i in range(len(plan)) if plan[i] != snap.plan[i]]
                        return compute_active_race_set(pub,snap,plan,tm.prep(pub,snap.now+tm.c*pub.median,k))[0]
                    self.assertTrue(all(set(pub.resources(i,snap.plan[i])).intersection(guards)
                                        for i in race(len(guards))))
                    for r in guards:
                        other = set(guards)-{r}
                        self.assertTrue(any(other.isdisjoint(pub.resources(i,snap.plan[i])) for i in race(len(other))))
                return action
            episode = simulate(p,q,hook,Timing(c=.85,w_wait=1.3))
            self.assertTrue(episode.metrics["audit_pass"])

    def test_observational_equivalence_under_unrevealed_durations(self):
        p, q = generate_instance(20008,"small","balanced")
        first = replace(q.waves[0], at=.1, overruns=())
        records = []
        for hidden in (replace(q, actual_durations=[t.nominal*p.alpha_min for t in p.tasks], waves=(first,)),
                       replace(q, actual_durations=[t.nominal*p.alpha_max for t in p.tasks], waves=(first,*q.waves[1:]))):
            seen = []
            def hook(pub,snap,tm):
                action = self.ctrl(pub,snap,tm)
                seen.append((snap,action))
                return action
            result = simulate(p,hidden,hook,collect_pairs=False)
            records.append((seen[0],result.metrics["makespan"]))
        self.assertEqual(records[0][0],records[1][0])
        self.assertNotEqual(records[0][1],records[1][1])

    def test_public_bounds_equal_w1_at_all_decisions(self):
        for tail in ("lognormal","bounded"):
            for roles in (2,3):
                p,q = generate_instance(20006,"medium","hub",roles=roles,tail=tail)
                seen = []
                def hook(public,snap,tm):
                    g = build_repair_graph(public,snap,tm)
                    _,reference = compute_active_race_set(public,snap,None,snap.now)
                    np.testing.assert_array_equal(g.lower[g.pending],
                                                  [reference[i] for i in g.pending])
                    seen.append(snap.epoch)
                    return self.ctrl(public,snap,tm)
                self.assertTrue(simulate(p,q,hook,collect_pairs=False).metrics["audit_pass"])
                self.assertGreaterEqual(len(seen),3)

    def test_theorem1_contains_realized_races_at_fixed_point(self):
        witnesses = 0
        ctrl = CoGuardRepairPolicy(model=self.model,ablation="no_reconcile")
        for seed in (20003,20004,20005):
            p,q = generate_instance(seed,"medium","hub")
            snapshots = []
            def hook(pub,snap,tm):
                action = ctrl(pub,snap,tm)
                if action[0] != snap.plan:
                    snapshots.append(snap)
                return action
            output = simulate(p,q,hook,Timing(c=.9,w_wait=1.4,g=.12))
            obs = [e for e in output.events if e["event"]=="OBSERVE"]
            self.assertEqual(len(snapshots),len(obs))
            for snap,receipt in zip(snapshots,obs):
                race,_ = compute_active_race_set(p,snap,receipt["candidate"],receipt["prep"])
                actual = {e["task"] for e in output.events if e["event"]=="START"
                          and snap.now <= e["t"] <= receipt["prep"] and e["task"] in receipt["changes"]
                          and snap.starts[e["task"]] is None and e["epoch"]==snap.epoch}
                self.assertLessEqual(actual,race)
                self.assertTrue(all(set(receipt["guards"]).intersection(p.resources(i,snap.plan[i])) for i in race))
                witnesses += len(actual)
        self.assertGreater(witnesses,0)

    def test_strict_measured_clock_at_observed_prepare(self):
        p, q, _ = observation()
        visits = []
        ctrl = CoGuardRepairPolicy(model=self.model,ablation="no_reconcile")
        def hook(pub,snap,tm):
            a = ctrl(pub,snap,tm)
            if a[0] != snap.plan:
                visits.append(snap)
            return a
        episode = simulate(p,q,hook,Timing(ms_per_unit=10))
        observed = [e for e in episode.events if e["event"]=="OBSERVE"]
        self.assertGreater(len(observed),0)
        self.assertEqual(len(observed),len(visits))
        for state, ob in zip(visits,observed):
            race = compute_active_race_set(p,state,ob["candidate"],ob["prep"])[0]
            self.assertFalse(ob["reconcile"])
            self.assertTrue(all(set(ob["guards"]).intersection(p.resources(i,state.plan[i])) for i in race))

    def test_shared_encoder_and_exact_conditional_likelihood(self):
        p,_,snap = observation(roles=2)
        g = build_repair_graph(p,snap,Timing())
        with patch.object(self.model,"forward", wraps=self.model.forward) as call:
            policy = CoGuardRepairPolicy(model=self.model,variant="coguard_s",seed=91)
            with patch("coguard.hgat_repair.forecast",wraps=forecast) as surrogate:
                self.assertTrue(valid_plan(p,policy(p,snap,Timing())[0]))
                self.assertEqual(surrogate.call_count,6)
            self.assertEqual(call.call_count,1)
        rng = np.random.default_rng(31)
        out = self.model([g])[0]
        host = host_scores(out)
        plans, values, path = decode_teams(g,host,rng,record=True)
        _, gate = admit(p,snap,Timing(),g,plans[0],host,rng,"full")
        d = make_trace(values[0],path,gate)
        lp, entropy = likelihood(g,out,d)
        def logcat(v, allowed, pick):
            return v[pick]-np.logaddexp.reduce(v[allowed])
        expected = np.sum(-.5*((values[0]-host[0][g.pending])/SIGMA)**2 - np.log(SIGMA*np.sqrt(2*np.pi)))
        for i,r,mask,bias in zip(d.slot_tasks,d.members,d.legal,d.calendar):
            expected += logcat((host[1][i]-bias@host[4])/TEMPERATURE,mask,r)
        expected += logcat(host[2]@d.gate_features,d.gates,d.gate)
        if d.guard >= 0:
            expected += logcat(host[3],d.resources,d.guard)
        self.assertAlmostEqual(float(lp.detach()), expected, delta=2e-4)
        gradient = torch.autograd.grad(-lp,(self.model.prio[-1].weight,self.model.key.weight,self.model.gate.weight))
        self.assertTrue(all(torch.isfinite(v).all() for v in gradient))
        self.assertGreater(sum(v.abs().sum().item() for v in gradient[:2]),0.)
        self.assertTrue(torch.isfinite(entropy))
        _, levels = rank_priorities(np.arange(60).reshape(1,-1))
        self.assertEqual(set(levels[0]),set(range(16)))
        self.assertTrue(np.all(np.diff(levels[0])<=0))

    def test_focused_inference_greedy_ties_reproducibility_and_private_boundary(self):
        p, hidden, snap = observation()
        tm = Timing()
        def policy_s():
            return CoGuardRepairPolicy(model=self.model, variant="coguard_s", seed=913)
        greedy = CoGuardRepairPolicy(model=self.model)(p, snap, tm)
        with patch("coguard.hgat_repair.forecast", wraps=forecast) as costs:
            expected = policy_s()(p, snap, tm)
        candidates = [call.args[2] for call in costs.call_args_list]
        self.assertEqual(len(candidates), 6)
        self.assertEqual(candidates[0], greedy[0])
        self.assertEqual(expected[0], min(candidates, key=lambda plan: forecast(p,snap,plan).wt))
        with patch("coguard.hgat_repair.forecast") as tied:
            tied.return_value.wt = 1.
            with patch("coguard.hgat_repair.admit", wraps=admit) as gate:
                self.assertEqual(policy_s()(p, snap, tm), greedy)
                self.assertIsNone(gate.call_args.args[6])
        hidden.actual_durations[:] = [99999.] * len(p.tasks)
        hidden.waves = ()
        with patch("coguard.hgat_repair.forecast", wraps=forecast) as repeated:
            self.assertEqual(policy_s()(p, snap, tm), expected)
        self.assertEqual([call.args[2] for call in repeated.call_args_list], candidates)

    def test_baselines_and_partitions(self):
        p,_,snap = observation()
        tm = Timing()
        self.assertEqual(atc_resident_rec(p,snap,tm),decide("ca_optimistic",p,snap,tm))
        self.assertEqual(greedy_rec(p,snap,tm)[0],commit_blind_repair(p,snap))
        result = lns_rec(p,snap,tm)
        self.assertTrue(valid_plan(p,result[0]))
        self.assertLessEqual(forecast(p,snap,result[0]).wt,forecast(p,snap,atc_resident_rec(p,snap,tm)[0]).wt+1e-8)
        for invalid in (9999,11880,20000):
            with self.assertRaises(ValueError):
                training_case(invalid)

    @unittest.skipUnless(torch.cuda.is_available(),"GPU parity requires CUDA")
    @torch.inference_mode()
    def test_cuda_transfer_and_decoder_parity(self):
        import copy
        gpu = CoGuardRepairPolicy(model=copy.deepcopy(self.model),device="cuda:0")
        for size in ("medium","large","xxl"):
            p,_,snap = observation(size)
            graph = build_repair_graph(p,snap,Timing())
            fast = gpu.model([graph])[0]
            reference = gpu.model([graph,graph])[0]
            for a,b,c in zip(fast,reference,self.model([graph])[0]):
                torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-4)
                torch.testing.assert_close(a.cpu(),c,rtol=3e-5,atol=3e-4)
            self.assertEqual(gpu(p,snap,Timing()),self.ctrl(p,snap,Timing()))

    def test_single_thread_runtime(self):
        for device in (("cpu","cuda:0") if torch.cuda.is_available() else ("cpu",)):
            ctrl = CoGuardRepairPolicy(self.ckpt,device=device)
            for size in ("medium","large","xxl"):
                p,_,snap = observation(size)
                ctrl(p,snap,Timing())
                start = perf_counter_ns()
                for _ in range(3):
                    ctrl(p,snap,Timing())
                if device.startswith("cuda"):
                    torch.cuda.synchronize(0)
                ms = (perf_counter_ns()-start)/3e6
                self.assertTrue(np.isfinite(ms) and ms > 0.)
                print("W7 decision ms", device,size,round(ms,3))


if __name__ == "__main__":
    unittest.main()

