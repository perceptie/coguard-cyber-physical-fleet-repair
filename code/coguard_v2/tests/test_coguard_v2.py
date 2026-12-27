"""Public-data, calendar, protocol, motion and compositional invariants."""
import unittest
from dataclasses import replace
import numpy as np
import torch
from coguard.instances import generate_instance as frozen, Row
from coguard.simulator import initial_snapshot
from coguard.forecast import forecast
from coguard.formal import reconcile_suffix
from coguard.hgat_repair import decode_teams, host_scores, SIGMA, TEMPERATURE
from coguard_v2.instances_v2 import generate_instance, Timing, PRESETS, validate_seed, SPLITS
from coguard_v2.hgat_v2 import HGATRepairNetV2, CoGuard2Policy, build_repair_graph, safe_window, fixed_cover
from coguard_v2.batch_decoder import five_neighbors,focused_burst,greedy_plan
from coguard_v2.fast_forecast import fast_batch_forecast_wt
from coguard_v2.lease_channel import Channel, risk_lease, lease_horizon
from coguard_v2.sim_v2 import run
from coguard_v2.coupled_motion import (Traffic, Leg, make_floor, routed_public, certified_bounds)
from coguard_v2.arrays import View, fast_reconcile
from coguard_v2.zone_graph import ZoneTopology, build_zone_graphs, reference_features, public_features
from coguard_v2.zone_policy import ZonePolicy
from coguard_v2.curriculum import curriculum

class Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model=HGATRepairNetV2().eval()

    def test_generator_and_splits(self):
        for size in list(PRESETS)[:6]:
            for topo in ("balanced","hub","ring_corridor","multi_zone"):
                self.assertEqual(generate_instance(20000,size,topo),frozen(20000,size,topo))
        for size in ("deep_zone","mega250","mega500","mega1000"):
            p,_=generate_instance(25000,size,"hub","single_wave",tail="lognormal",speed_range=(10,12))
            self.assertEqual((len(p.robots),len(p.stations),len(p.tasks)),PRESETS[size])
            self.assertTrue(all(10<=r.speed<=12 for r in p.robots))
        for seed in (9999,11881,11919,25010):
            with self.assertRaises(ValueError):
                validate_seed(seed)
        self.assertEqual(len(SPLITS["select"]),20)
        for band in ("warm","rl"):
            self.assertEqual({curriculum(i,band).size for i in SPLITS[band]},
                             {"small","intermediate","medium","deep_zone"})

    def test_graph_uses_public_data(self):
        p,q=generate_instance(20001,"medium","hub")
        snap=initial_snapshot(p)
        other=replace(q,actual_durations=list(reversed(q.actual_durations)),waves=())
        def policy_view(public, private):
            # Both policies see the same initial public cut under different private futures.
            return build_repair_graph(public,initial_snapshot(public),Timing(),.12,1.4)
        g=policy_view(p,q)
        g2=policy_view(p,other)
        for name in ("task","robot","pair","context","lower","distance"):
            np.testing.assert_array_equal(getattr(g,name),getattr(g2,name))
        self.assertEqual((g.task.shape[1],g.pair.shape[2],len(g.context)),(19,9,13))
        self.assertTrue(np.all((-2<=g.task[:,5:7])&(g.task[:,5:7]<=4)))
        self.assertTrue(np.all((0<=g.task[:,18])&(g.task[:,18]<=1)))
        no_traffic=build_repair_graph(p,snap,Timing(),.12,1.)
        np.testing.assert_allclose(g.pair[:,:,0],1.4*no_traffic.pair[:,:,0],rtol=1e-6)
        np.testing.assert_array_equal(g.lower,no_traffic.lower)

    def test_batched_decoder_and_scorer(self):
        for seed,roles in ((20000,3),(20001,2)):
            p,q=generate_instance(seed,roles=roles)
            snap=initial_snapshot(p)
            g=build_repair_graph(p,snap,Timing())
            with torch.no_grad():
                out=host_scores(self.model([g])[0])
            self.assertEqual(greedy_plan(g,out),decode_teams(g,out,None)[0][0])
            neighbors=five_neighbors(g,out,np.random.default_rng(62))
            ref=decode_teams(g,out,np.random.default_rng(62),samples=5,
                             sigma=.30*SIGMA,temperature=.30*TEMPERATURE)[0]
            self.assertEqual(neighbors,ref)
            plans=[snap.plan,*neighbors]
            costs=fast_batch_forecast_wt(p,snap,plans)
            packed=focused_burst(p,snap,g,out,snap.plan,np.random.default_rng(62))
            self.assertEqual([packed.plan(j) for j in range(6)],plans)
            np.testing.assert_array_equal(packed.costs,costs)
            ref=[forecast(p,snap,plan).wt for plan in plans]
            self.assertLess(np.max(np.abs(costs-ref)),1e-9)
            a=ZoneTopology(p,"balanced")
            for plan in (snap.plan,*neighbors, (Row(16,(0,)),*snap.plan[1:])):
                for fixed in (set(),set(range(0,len(plan),3))):
                    self.assertEqual(fast_reconcile(a,snap,snap.plan,plan,fixed),
                                     reconcile_suffix(p,snap,snap.plan,plan,fixed))

    def test_1000_robot_reconcile(self):
        p,_=generate_instance(25009,"mega1000","hub")
        snap=initial_snapshot(p)
        proposal=tuple(Row(i%16,row.team) for i,row in enumerate(snap.plan))
        fixed=set(range(0,len(proposal),4))
        self.assertEqual(fast_reconcile(ZoneTopology(p,"hub"),snap,snap.plan,proposal,fixed),
                         reconcile_suffix(p,snap,snap.plan,proposal,fixed))

    def test_feedback_and_lease_horizon(self):
        a,b=Channel(),Channel()
        a.sends[1]=[1.,None]
        b.sends[1]=[1.,.75]
        for now in (.0,.5):
            self.assertEqual(a.observe(now),b.observe(now))
        self.assertLess(b.observe(.75),a.observe(.75))
        self.assertEqual(a.count,0)
        self.assertGreater(a.observe(1.),b.p)
        m,tm=5.,Timing()
        floor,lease=risk_lease(.2,3,tm,m)
        healthy=.8**6
        self.assertAlmostEqual(lease,floor+1.35*healthy/(healthy+tm.w_wait/.9*(1-healthy)))
        last_expiry=(tm.c+tm.g*(1+2/2)+lease)*m
        self.assertGreaterEqual(lease_horizon(tm,m,3,lease),last_expiry)
        p,_=generate_instance(20000,"small")
        snap=initial_snapshot(p)
        g=build_repair_graph(p,snap,tm)
        g.lower[:]=np.inf
        # A candidate can start after nominal prepare but during a live guard lease.
        g.lower[0]=tm.prep(p,tm.c*p.median,1)+.1
        changed=np.arange(len(p.tasks))==0
        guards=fixed_cover(p,snap,tm,g,changed,np.zeros(len(p.robots)+len(p.stations)),lease="adaptive",pd=.2)
        self.assertTrue(set(guards).intersection(p.resources(0,snap.plan[0])))
        for loss in (0.,.15,.25):
            p,q=generate_instance(25001,"small")
            h=CoGuard2Policy(model=self.model,variant="adaptive_lease_opt")
            mtr=run(p,q,h,tm,25001,drop=loss)
            self.assertTrue(mtr["audit_pass"])
            self.assertEqual((mtr["deadlock"],mtr["open_guards"]),(False,0))
            self.assertTrue(all(x["k"]==0 for x in mtr["admissions"]))

    def test_outage_concurrent_with_authorized_edge(self):
        p,q=generate_instance(25000,"small",speed_range=(10,10))
        f=make_floor(p,q,None,Timing(),("balanced","narrow",False))
        i=next(i for i,t in enumerate(p.tasks) if not t.pred and t.station!=p.robots[p.initial_plan[i].team[0]].home)
        r=f.plan[i].team[0]
        start=f.pos[r]
        dest=p.tasks[i].station
        tr=f.traffic
        f.legs[r]=(dest,99.)
        tr.legs[r]=Leg(0,[tr.berth(r,start),tr.docks[start]],i,dest,0,1,0.)
        f.outage[r]=100.
        self.assertEqual(certified_bounds(f)[i],100.)
        f.outage[r]=0.
        self.assertLess(certified_bounds(f)[i],100.)
        earlier=certified_bounds(f)
        tr.legs[r].cells.extend([tr.docks[start]]*3)
        self.assertEqual(earlier,certified_bounds(f))

    def test_deliberation_window(self):
        p,_=generate_instance(20004,"small")
        snap=initial_snapshot(p)
        g=build_repair_graph(p,snap,Timing())
        q=(Row(0,snap.plan[0].team),*snap.plan[1:])
        g.lower[0]=Timing().c*p.median+1.
        self.assertAlmostEqual(safe_window(g,q,Timing(),p.median)*4,4.)
        with torch.no_grad():
            ctrl=CoGuard2Policy(model=self.model,variant="coguard2_anytime")
            cold=replace(snap,unavailable_until=tuple(60. for _ in snap.positions))
            ctrl(p,cold,Timing())
            self.assertEqual(len(ctrl.bursts),1)
            self.assertGreater(ctrl.bursts[0][1]*4,5.5)
            ctrl(p,snap,Timing(ms_per_unit=4.))
            self.assertEqual(len(ctrl.bursts),1)

    def test_closed_loop_search_and_redirect_boundary(self):
        from coguard.simulator import Floor
        p,q=generate_instance(20005,"small")
        snap=initial_snapshot(p)
        snap=replace(snap,unavailable_until=tuple(60. for _ in p.robots))
        ctrl=CoGuard2Policy(model=self.model,variant="coguard2_anytime",seed=62)
        floor=Floor(p,snap,q.actual_durations,q.waves,ctrl,Timing())
        floor.run()
        self.assertTrue(ctrl.search_log)
        for window in ctrl.search_log:
            races=[e for e in floor.events if e["event"]=="START" and e["epoch"]==window["epoch"]
                   and e["task"] in window["scope"] and window["start"]<=e["t"]<=window["end"]]
            self.assertEqual(races,[])
        p,_=generate_instance(25004,"small",speed_range=(10,10))
        p=routed_public(p,"hub","narrow")
        traffic=Traffic(p,"hub","narrow")
        traffic.depart(0,0,1,0,0,0.)
        old=traffic.legs[0]
        before=list(old.cells)
        now=2.5*traffic.dt
        self.assertIsNotNone(traffic.redirect(0,2,1,1,now))
        self.assertEqual(old.cells,before[:4])
        self.assertEqual(traffic.legs[0].cells[0],before[3])
        self.assertEqual(traffic.audit(40.)["edge_swap"],0)

    def test_zone_partition_and_native_bounds(self):
        p,_=generate_instance(25002,"xxl","hub")
        snap=initial_snapshot(p)
        snap=replace(snap,weights=tuple(12 if i%5==0 else 1 for i in range(len(p.tasks))))
        a=ZoneTopology(p,"hub"); v=View(a,snap)
        for actual,ref in zip(public_features(a,v),reference_features(a,v)):
            np.testing.assert_array_equal(actual,ref)
        graphs,owners,*_=build_zone_graphs(a,v,snap,Timing(),True)
        self.assertEqual(sorted(i for g in graphs for i in g.ids),list(range(len(p.tasks))))
        self.assertEqual(sorted(i for g in graphs for i in g.robots),list(range(len(p.robots))))
        ctrl=ZonePolicy(p,"hub",self.model,"coguard2_zone_g","cpu",42)
        plan,_,_,_=ctrl(p,snap,Timing())
        for i,row in enumerate(plan):
            self.assertTrue(np.all(owners[list(row.team)]==a.task_zone[i]))
        row=ctrl.decisions[-1]
        self.assertEqual(row["urgent"],row["urgent_included"])

    def test_zonal_policy_entrypoints(self):
        from coguard.instances import valid_plan
        p,q=generate_instance(25000,"medium","balanced")
        for name in ("coguard2_zone_g","coguard2_zone_s"):
            policy=CoGuard2Policy(model=self.model,variant=name,layout="balanced")
            result=run(p,q,policy,Timing(),25000)
            self.assertEqual(result["completed"],len(p.tasks))
            self.assertTrue(result["audit_pass"])
            self.assertTrue(all(d["forwards"]==1 for d in result["decisions"]))
            self.assertTrue(any(d["fast_global_reconcile_ms"] for d in result["decisions"]))

    def test_zone_native_pair_and_rank_columns(self):
        from coguard_v2.hgat_v2 import local_scales
        from coguard_v2.zone_graph import allocate
        p,q=generate_instance(25004,"xxl","hub")
        seen=[]
        def observe(public,snap,tm):
            seen.append(snap)
            return snap.plan,"none",(),tm
        run(p,q,observe,Timing(),25004)
        a=ZoneTopology(p,"hub")
        for snap in seen:
            v=View(a,snap)
            args=reference_features(a,v)
            for x,y in zip(public_features(a,v),args):
                np.testing.assert_array_equal(x,y)
            lower,due,_,_=args
            graphs,_,_,_,_=build_zone_graphs(a,v,snap,Timing(),True,.17,1.3)
            compact,*_=build_zone_graphs(a,v,snap,Timing(),True,.17,1.3,compact=True)
            for dense,packed in zip(graphs,compact):
                np.testing.assert_array_equal(packed.pair[packed.pair_codes],dense.pair)
            with torch.no_grad():
                for dense,packed in zip(self.model(graphs),self.model(compact)):
                    for x,y in zip(dense,packed):
                        torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-6)
            for g in graphs:
                ids,r=g.ids,g.robots
                h,ranks=local_scales(g.site,a.nom[ids],v.pending[ids],due[ids],p.median,len(g.station))
                for col,ref in ((5,(v.deadlines[ids]-v.now-a.nom[ids])/h),
                                (6,(due[ids]-v.now-a.nom[ids])/h),(18,ranks)):
                    np.testing.assert_array_equal(g.task[:,col],np.clip(ref,-2,4).astype("f"))
                np.testing.assert_array_equal(g.pair[:,:,3],
                    (v.team[ids,:,None]==r[None,None,:]).any(axis=1))
                imminent=v.pending[ids]&(lower[ids]<=Timing().prep(p,v.now+Timing().c*p.median,1)-v.now+1e-9)
                np.testing.assert_array_equal(g.pair[:,:,5],np.broadcast_to(imminent[:,None],(len(ids),len(r))))
                np.testing.assert_array_equal(g.pair[:,:,4],a.site[ids,None]==a.home[r][None,:])
            changed=tuple(Row((r.priority+1)%16,r.team) for r in snap.plan)
            self.assertEqual(fast_reconcile(a,snap,snap.plan,changed,snap.started),
                             reconcile_suffix(p,snap,snap.plan,changed,snap.started))

    def test_current_policy_cut_with_distinct_private_futures(self):
        from coguard_v2.lease_channel import ChannelFloor
        p,q=generate_instance(20003,"small")
        snap=initial_snapshot(p)
        outputs=[]
        for durations,loss in ((q.actual_durations,0.),(q.actual_durations[::-1],.25)):
            ctrl=CoGuard2Policy(model=self.model)
            channel=Channel()
            ctrl.set_channel(channel,"adaptive")
            floor=ChannelFloor(p,snap,durations,q.waves,ctrl,Timing())
            floor.arm_channel(20003,loss,"adaptive",channel)
            floor.waiting.append((0,0))
            floor.observe()
            outputs.append((floor.tx["candidate"],floor.tx["guards"],floor.tx["mode"],channel.p))
        self.assertEqual(outputs[0],outputs[1])

    def test_grid_audit_negative_control_and_motion(self):
        p,q=generate_instance(25003,"small","balanced",speed_range=(10,10))
        public=routed_public(p,"balanced","narrow")
        traffic=Traffic(public,"balanced","narrow")
        for r in (0,3):
            traffic.depart(r,0,1,0,0,0.)
        self.assertEqual(traffic.audit(30.)["vertex"],0)
        # Remove temporal separation in an offline copy of the two paths.
        original=traffic.paths[0][0]
        other=traffic.paths[3][0]
        other.cells=[traffic.berth(3,0),*original.cells[1:-1],traffic.berth(3,1)]
        self.assertGreater(traffic.audit(30.)["vertex"],0)
        dock=traffic.docks[0]
        next_cell=traffic.adj[dock][0]
        other=Traffic(public,"balanced","narrow")
        berth0,berth3=other.berth(0,0),other.berth(3,0)
        other.paths[0]=[Leg(0,[berth0,dock,next_cell,dock,berth0],0,0,0,4,0.)]
        other.paths[3]=[Leg(0,[berth3,berth3,dock,next_cell,dock,berth3],0,0,0,4,0.)]
        self.assertGreater(other.audit(30.)["edge_swap"],0)
        wall=next(cell for cell in range(1600) if cell not in traffic.adj)
        other.paths[3]=[]
        other.paths[0][0].cells=[berth0,dock,wall,dock,berth0]
        self.assertGreater(other.audit(30.)["fixed_obstacle"],0)
        ctrl=CoGuard2Policy(model=self.model,variant="coguard2_full")
        result=run(p,q,ctrl,Timing(),25003,drop=.10,motion=("balanced","narrow",True),audit_bounds=True)
        self.assertTrue(result["audit_pass"])
        self.assertGreater(result["bound_audit"]["start_checks"],0)
        self.assertEqual(result["bound_audit"].get("lower_violations",0),0)
        self.assertEqual([result[k] for k in ("vertex","fixed_obstacle","edge_swap","traffic_deadlocks")],[0]*4)

if __name__=="__main__":
    unittest.main()
