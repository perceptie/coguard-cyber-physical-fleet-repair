import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from coguard.coguard_policy import ABLATIONS, CoGuardPolicy, HostActionScorer, neural_scores, structured_action
from coguard.formal import compute_active_race_set
from coguard.graph_features import prepare, build_graph
from coguard.hgat_model import batch_graphs, log_likelihood, batch_advantages, TEMPERATURE, packed_actions, score_candidates
from coguard.actions import action_portfolio, wire
from coguard.train_hgat import rollout_targets
import random
from time import perf_counter_ns
from coguard.baselines import decide
from coguard.instances import Timing, generate_instance, valid_plan
from coguard.planner import commit_aware_repair, commit_blind_repair
from coguard.simulator import initial_snapshot, simulate
from coguard.runtime_limits import torch_threads


def observation(seed=20000,size="medium",topology="balanced"):
    pub, private = generate_instance(seed,size,topology)
    snap = initial_snapshot(pub)
    urgent = private.waves[0].urgent
    return pub, private, replace(snap,weights=tuple(10. if i in urgent else w for i,w in enumerate(snap.weights)))


def permuted(g,rng,*,keep_tasks=False):
    t,r,s = (rng.permutation(len(a)) for a in (g.task,g.robot,g.station))
    if keep_tasks:
        t = np.arange(len(t))
    ti,ri,si = (np.argsort(a) for a in (t,r,s))
    def edge(e,source,target):
        return np.array([source[e[0]],target[e[1]]])[:,rng.permutation(e.shape[1])]
    resources = tuple(tuple(ri[j] if j < len(r) else len(r)+si[j-len(r)] for j in g.resources[i]) for i in t)
    return (replace(g,task=g.task[t],robot=g.robot[r],station=g.station[s],pred=edge(g.pred,ti,ti),
                    old=edge(g.old,ti,ri),new=edge(g.new,ti,ri),site=edge(g.site,ti,si),
                    earliest=g.earliest[t],changed=g.changed[t],trimmable=g.trimmable[t],
                    race=g.race[t],resources=resources,ancestors=g.ancestors[t],
                    surgical_pools=tuple(v[np.r_[r,len(r)+s]] for v in g.surgical_pools)), t,np.r_[r,len(r)+s])


class HGATTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch_threads()
        torch.manual_seed(41)
        cls.checkpoint = os.getenv("COGUARD_CHECKPOINT")
        cls.policy = CoGuardPolicy(cls.checkpoint)

    def test_public_only_bit_identical(self):
        p,q,snap = observation()
        self.assertFalse(hasattr(p,"actual_durations") or hasattr(snap,"actual_durations"))
        a = self.policy(p,snap,Timing())
        self.assertNotEqual(a[0],snap.plan)
        q.actual_durations[:] = [1.e9]*len(p.tasks)
        q.waves = ()
        self.assertEqual(a,self.policy(p,snap,Timing()))

    def test_same_spatial_planner_and_legacy_blind_repair(self):
        n = 0
        for seed in range(20000,20004):
            for topology in ("balanced","hub"):
                p,q = generate_instance(seed,"medium",topology)
                def hook(pub,snap,tm):
                    nonlocal n
                    b,frame = prepare(pub,snap,tm)
                    self.assertEqual(b,commit_aware_repair(pub,snap,tm.prep(pub,snap.now+tm.c*pub.median,1)))
                    self.assertEqual(prepare(pub,snap,tm,True)[0],commit_blind_repair(pub,snap))
                    if frame is not None:
                        self.assertEqual(frame.new.plan,b)
                    n += 1
                    return b,"optimistic",(),tm
                simulate(p,q,hook,collect_pairs=False)
        self.assertGreaterEqual(n,24)

    @torch.inference_mode()
    def test_network_permutation_and_all_scales(self):
        rng = np.random.default_rng(917)
        for size in ("small","medium","large","xxl"):
            p,_,snap = observation(size=size)
            b,frame = prepare(p,snap,Timing())
            self.assertNotEqual(b,snap.plan)
            g = build_graph(p,snap,b,Timing(),frame)
            perm,t,r = permuted(g,rng)
            a = neural_scores(self.policy.model,g,"cpu")
            z = neural_scores(self.policy.model,perm,"cpu")
            for x,y in zip((a[0],a[1][t],a[2],a[3][r],a[4][r],a[5][t],a[6]),z):
                np.testing.assert_allclose(x,y,atol=1e-5,rtol=1e-5)
            pf = action_portfolio(g,p,snap,b,Timing(),frame,a)
            ti,ri = np.argsort(t), np.argsort(r)
            remapped = tuple((m,tuple(ti[list(ts)]) if ts else (),
                               tuple(ri[list(gs)]) if gs else ()) for m,ts,gs in pf.choices)
            pf_perm = replace(pf,choices=remapped)
            out = self.policy.model(batch_graphs([g,perm]))
            q,q_perm = batch_advantages(self.policy.model,out,[pf,pf_perm])
            np.testing.assert_allclose(q.numpy(),q_perm.numpy(),atol=1e-5,rtol=1e-5)
            self.assertEqual(float(q[0]),0.)
            self.assertEqual(len(pf.choices),len({wire(snap,b,Timing(),*a) for a in pf.choices}))
            self.assertEqual(pf.summary.shape,(len(pf.choices),14))
            resource_perm,_,rs = permuted(g,rng,keep_tasks=True)
            scores_perm = neural_scores(self.policy.model,resource_perm,"cpu")
            for ab in ("full","no_imminence","no_reconcile","no_surgical"):
                base_pf = action_portfolio(g,p,snap,b,Timing(),frame,a,ab)
                other = action_portfolio(resource_perm,p,snap,b,Timing(),frame,scores_perm,ab)
                canonical = [(mode,ts,tuple(sorted(rs[list(gs)])) if gs else ())
                             for mode,ts,gs in other.choices]
                self.assertEqual(set(base_pf.choices),set(canonical))
                order = [canonical.index(x) for x in base_pf.choices]
                np.testing.assert_allclose(base_pf.summary,other.summary[order],atol=1e-5)
                np.testing.assert_allclose(base_pf.context,other.context[order],atol=1e-5)
                np.testing.assert_array_equal(base_pf.legal,other.legal[order])
            for ab in ("full","always_guard","always_optimistic"):
                m,i,l,*_ = structured_action(g,p,Timing(),a,ablation=ab)
                n,j,k,*_ = structured_action(perm,p,Timing(),z,ablation=ab)
                self.assertEqual((m,set(i),set(l)),(n,set(t[list(j)]),set(r[list(k)])))
            act = self.policy(p,snap,Timing())
            self.assertTrue(valid_plan(p,act[0]))
            if size=="xxl":
                self.assertEqual((len(g.robot),len(g.station),len(g.task)),(100,16,400))

    def test_cover_fixed_point_and_protocol_audit(self):
        checked = {"surgical_guard":0,"full_imminence_cover":0}
        policy = CoGuardPolicy(self.checkpoint,deterministic=False,record=True)
        for seed in range(20000,20006):
            for topo in ("balanced","hub"):
                for tm in (Timing(),Timing(c=.85,w_wait=1.3)):
                    p,q = generate_instance(seed,"medium",topo)
                    observations = []
                    policy.reset()
                    def hook(pub,snap,timing):
                        result = policy(pub,snap,timing)
                        if result[0]!=snap.plan:
                            observations.append((snap,policy.history[-1]["mode"]))
                        return result
                    # Explicitly exercise rare branches even when the selected network
                    # assigns them tiny probability. Resource scores remain learned.
                    def exercise_mode(*args):
                        portfolio = action_portfolio(*args)
                        requested = {20000:2,20001:3}.get(seed)
                        mask = np.asarray([a[0]==requested for a in portfolio.choices])
                        if mask.any():
                            portfolio.legal = mask
                        return portfolio
                    with patch("coguard.coguard_policy.action_portfolio",exercise_mode):
                        episode = simulate(p,q,hook,tm)
                    self.assertTrue(episode.metrics["audit_pass"])
                    self.assertEqual(sum(episode.metrics[k] for k in ("guard_bypasses","occupancy_overlaps",
                                                                     "precedence_violations","invalid_commits")),0)
                    observed = [e for e in episode.events if e["event"]=="OBSERVE"]
                    self.assertEqual(len(observations),len(observed))
                    for (snap,mode),event in zip(observations,observed):
                        if mode not in checked:
                            continue
                        checked[mode] += 1
                        race,_ = compute_active_race_set(p,snap,event["candidate"],event["prep"])
                        edges = [set(p.resources(i,snap.plan[i])) for i in race]
                        guards = set(event["guards"])
                        if mode == "surgical_guard":
                            plan, frame = prepare(p,snap,tm)
                            graph = build_graph(p,snap,plan,tm,frame)
                            self.assertIn(len(guards),(1,2))
                            self.assertTrue(all(graph.surgical_pools[len(guards)-1][r] for r in guards))
                            continue
                        self.assertTrue(all(guards & e for e in edges))
                        self.assertTrue(all(any(not ((guards-{r})&e) for e in edges) for r in guards))
        self.assertGreater(min(checked.values()),0,checked)
        print("Audited selective attempts",checked)

    @torch.inference_mode()
    def test_symmetric_resource_scores_choose_a_station_cover(self):
        p,_,snap = observation()
        tm = Timing(c=.9,w_wait=1.4)
        b,f = prepare(p,snap,tm)
        g = build_graph(p,snap,b,tm,f)
        scores = list(neural_scores(self.policy.model,g,"cpu"))
        for index in (3,4,5):
            scores[index] = np.zeros_like(scores[index])
        mode,_,guards,_,_ = structured_action(g,p,tm,scores,ablation="always_guard")
        self.assertEqual(mode,3)
        self.assertTrue(guards and all(r>=len(p.robots) for r in guards))
        horizon = tm.prep(p,snap.now+tm.c*p.median,len(guards))
        race,_ = compute_active_race_set(p,snap,b,horizon)
        self.assertEqual(set(guards),{len(p.robots)+p.tasks[i].station for i in race})

    @torch.inference_mode()
    def test_joint_ppo_likelihood_matches_behavior(self):
        rng = np.random.default_rng(1234)
        gs,paths,old = [],[],[]
        for seed in range(20000,20008):
            p,_,snap = observation(seed)
            b,f = prepare(p,snap,Timing())
            g = build_graph(p,snap,b,Timing(),f)
            scores = neural_scores(self.policy.model,g,"cpu")
            for _ in range(3):
                _,_,_,path,lp = structured_action(g,p,Timing(),scores,rng)
                gs.append(g)
                paths.append(path)
                old.append(lp)
        out = self.policy.model(batch_graphs(gs))
        likelihood,_ = log_likelihood(out,paths)
        np.testing.assert_allclose(likelihood.numpy(),np.array(old),atol=2e-5,rtol=1e-5)

    @torch.inference_mode()
    def test_portfolio_behavior_likelihood_and_zero_leakage(self):
        from coguard.simulator import rollout_costs
        p,private,snap = observation(10023,"small")
        tm = Timing(c=.85,w_wait=1.3)
        ctrl = CoGuardPolicy(self.checkpoint,deterministic=False,record=True,seed=7)
        # Online inference must not instantiate a single public or private fork.
        with patch("coguard.simulator.Floor",side_effect=AssertionError("online rollout")):
            ctrl(p,snap,tm)
        g,(portfolio,j),lp,_ = ctrl.trajectory[-1]
        out = ctrl.model(batch_graphs([g]))
        q, = batch_advantages(ctrl.model,out,[portfolio])
        self.assertAlmostEqual(float(torch.log_softmax(q/TEMPERATURE,dim=0)[j]),lp,places=4)
        b,frame = prepare(p,snap,tm)
        actions = [wire(snap,b,tm,*a) for a in portfolio.choices]
        costs = rollout_costs(p,snap,actions,random.Random(123),k=8)
        target,metrics = rollout_targets(p,snap,actions,random.Random(123))
        np.testing.assert_allclose(metrics[:,0],costs,atol=1e-10)
        self.assertEqual(target[0],0.)
        wt,urg,rt,cmax=metrics.T
        expected = (wt[0]-wt)/max(1.,wt[0])+.08*(urg-urg[0])-.02*(rt-rt[0])/max(1.,(len(p.robots)+len(p.stations))*cmax[0])
        np.testing.assert_allclose(target,expected)
        private.waves = ()
        private.actual_durations[:] = [1e8]*len(private.actual_durations)
        changed = rollout_targets(p,snap,actions,random.Random(123))
        for old,new in zip((target,metrics),changed):
            np.testing.assert_array_equal(old,new)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA device unavailable")
    @torch.inference_mode()
    def test_gpu_replay_matches_sparse_cpu_across_graphs(self):
        gpu = CoGuardPolicy(self.checkpoint,device="cuda:0")
        if not self.checkpoint:
            gpu.model.load_state_dict(self.policy.model.state_dict())
        for j,size in enumerate(("small","medium","medium","large","xxl")):
            seed = 20000+j
            p,_,snap = observation(seed,size)
            b,f = prepare(p,snap,Timing())
            g = build_graph(p,snap,b,Timing(),f)
            cpu = neural_scores(self.policy.model,g,"cpu")
            cuda = neural_scores(gpu.model,g,"cuda:0")
            for a,h in zip(cpu,cuda):
                np.testing.assert_allclose(a,h,atol=2e-5,rtol=2e-5)
            portfolio = action_portfolio(g,p,snap,b,Timing(),f,cpu)
            packing = packed_actions([portfolio],np.array([[0,0,0],[len(g.task),len(g.robot),len(g.station)]]),"cpu")
            _,cn = neural_scores(self.policy.model,g,"cpu",embeddings=True)
            _,gn = neural_scores(gpu.model,g,"cuda:0",embeddings=True)
            expected = score_candidates(self.policy.model,*cn[:2],cn[2][None],torch.from_numpy(g.context)[None],packing)
            scorer = HostActionScorer(gpu.model)
            for _ in range(2):
                actual = scorer(gn,g.context,portfolio)
                np.testing.assert_allclose(expected.numpy(),actual,atol=2e-5,rtol=2e-5)

    def test_ablation_wire_contract(self):
        p,q = generate_instance(20003,"small","hub")
        for ab in ABLATIONS:
            ctrl = CoGuardPolicy(self.checkpoint,ablation=ab)
            if not self.checkpoint:
                ctrl.model.load_state_dict(self.policy.model.state_dict())
            episode = simulate(p,q,ctrl)
            self.assertTrue(episode.metrics["audit_pass"])
            decisions = iter(ctrl.history)
            for e in episode.events:
                if e["event"] == "DECISION":
                    mode = next(decisions)["mode"]
                if e["event"] != "OBSERVE":
                    continue
                if ab == "no_reconcile":
                    self.assertFalse(e["reconcile"])
                    self.assertEqual(mode, "full_imminence_cover")
                if ab == "no_surgical":
                    self.assertNotEqual(mode, "surgical_guard")
                if ab == "always_optimistic":
                    self.assertFalse(e["guards"])
                if ab == "no_imminence" and mode == "full_imminence_cover":
                    for i in e["changes"]:
                        self.assertTrue(set(p.resources(i,e["old"][i])) & set(e["guards"]))
            if ab == "always_optimistic":
                baseline = simulate(p,q,"ca_optimistic")
                for key in ("WT","RT_total","urgent_on_time_rate","collateral_delay_A_plus","commits","aborts"):
                    self.assertEqual(episode.metrics[key],baseline.metrics[key])

    def test_common_proposal_and_surgical_actions(self):
        from coguard.actions import wire
        from coguard.baselines import LEGACY
        tm = Timing(c=.85, w_wait=1.3)
        checked = set()
        for seed in range(20000,20004):
            p, _, snap = observation(seed)
            candidate, frame = prepare(p,snap,tm)
            graph = build_graph(p,snap,candidate,tm,frame)
            for name in ("ca_optimistic","ca_always_guard","direct_atomic"):
                self.assertEqual(decide(name,p,snap,tm)[0], candidate)
            for name in LEGACY[1:]:
                self.assertEqual(decide(name,p,snap,tm)[0], commit_blind_repair(p,snap))
            for budget in (1,2):
                mode,trim,guards,_,_ = structured_action(graph,p,tm,teacher=(2,"mixed",budget))
                if mode != 2:
                    continue
                self.assertEqual(wire(snap,candidate,tm,mode,trim,guards)[0],candidate)
                self.assertTrue(all(graph.surgical_pools[len(guards)-1][r] for r in guards))
                checked.add(len(guards))
        self.assertEqual(checked,{1,2})

    def test_strict_keyword_and_public_surgical_features(self):
        p, _, snap = observation(20001)
        timing = Timing(c=.9,w_wait=1.3)
        b, frame = prepare(p,snap,timing)
        graph = build_graph(p,snap,b,timing,frame)
        features = np.vstack((graph.robot[:,-5:],graph.station[:,-5:]))
        horizon = timing.prep(p,snap.now+timing.c*p.median,1)
        _, bounds = compute_active_race_set(p,snap,None,snap.now)
        for r,row in enumerate(features):
            contenders = [i for i in bounds if bounds[i] <= horizon-snap.now+1e-9 and
                          snap.weights[i] < 10 and r in p.resources(i,snap.plan[i])]
            self.assertAlmostEqual(row[1], len(contenders)/len(bounds))
            self.assertAlmostEqual(row[2], max((p.tasks[i].nominal/p.median for i in contenders),default=0.), places=6)
            if graph.surgical_pools[0][r]:
                self.assertTrue(contenders)
        ctrl = CoGuardPolicy(self.checkpoint,strict_mode=True)
        self.assertEqual(ctrl(p,snap,timing)[1],"strict")
        self.assertEqual(ctrl.history[-1]["mode"],"full_imminence_cover")

    def test_measured_clock_covers_at_actual_prepare(self):
        policy = CoGuardPolicy(self.checkpoint,ablation="always_guard")
        p,q = generate_instance(20003,"medium","hub")
        snaps = []
        def hook(pub,snap,tm):
            action = policy(pub,snap,tm)
            if action[0]!=snap.plan:
                snaps.append(snap)
            return action
        episode = simulate(p,q,hook,Timing(ms_per_unit=4.))
        events = [e for e in episode.events if e["event"]=="OBSERVE"]
        self.assertEqual(len(snaps),len(events))
        self.assertTrue(any(e["guards"] for e in events))
        for snap,e in zip(snaps,events):
            if e["mode"]=="selective":
                race,_ = compute_active_race_set(p,snap,e["candidate"],e["prep"])
                self.assertTrue(all(set(p.resources(i,snap.plan[i]))&set(e["guards"]) for i in race))
        self.assertTrue(episode.metrics["audit_pass"])

    def test_cpu_gpu_runtime(self):
        benchmark = {}
        for device in (["cpu","cuda:0"] if torch.cuda.is_available() else ["cpu"]):
            ctrl = CoGuardPolicy(self.checkpoint,device=device)
            for size in ("medium","large","xxl"):
                warm_scoring = []
                for j in range(12):
                    p,_,snap = observation(20000+j,size)
                    for k in range(2):
                        ctrl(p,snap,Timing())
                    if j==0:
                        ctrl.history.clear()
                    # Separate a hot head microbenchmark from the complete
                    # decision timings above. Each case retains its actual
                    # embeddings, legal actions and membership sets.
                    tm = Timing()
                    plan,frame = prepare(p,snap,tm)
                    if plan!=snap.plan:
                        g = build_graph(p,snap,plan,tm,frame)
                        with torch.inference_mode():
                            scores,nodes = neural_scores(ctrl.model,g,device,embeddings=True)
                            pf = action_portfolio(g,p,snap,plan,tm,frame,scores)
                            for k in range(35):
                                start = perf_counter_ns()
                                ctrl.scorer(nodes,g.context,pf)
                                elapsed = (perf_counter_ns()-start)/1e6
                                if k>=5:
                                    warm_scoring.append(elapsed)
                rs = [r for r in ctrl.history if r["mode"]!="none"]
                benchmark[device+"/"+size] = {k: [round(float(np.mean([r[k] for r in rs])),4),
                                                   round(float(np.percentile([r[k] for r in rs],95)),4)]
                                              for k in ("feature_ms","neural_ms","scorer_ms","decode_ms","total_ms")}
                benchmark[device+"/"+size]["warm_pool_and_mlp_ms"] = [float(np.mean(warm_scoring)),float(np.percentile(warm_scoring,95))]
                self.assertTrue(all(v[0]>0 and v[1]>0 for v in benchmark[device+"/"+size].values()))
                ctrl.history.clear()
        print("Latency [mean,P95] ms",json.dumps(benchmark,sort_keys=True))
        if os.getenv("COGUARD_BENCHMARK_JSON"):
            Path(os.environ["COGUARD_BENCHMARK_JSON"]).write_text(json.dumps(benchmark,indent=2)+"\n")


if __name__ == "__main__":
    unittest.main()

