"""Checks specific to the JSA design and its measured invariants."""
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coguard_v2.instances_v2 import generate_instance
from coguard_v2.jsa_design import extension_cases, live_cases, ZONE_COUNTS
from coguard_v2.jsa_wireless import GilbertElliott, hold_audit
from coguard_v2.jsa_zoning import matched_graph
from coguard_v2.zone_graph import ZoneTopology


class JSATest(unittest.TestCase):
    def test_grids_and_fail_closed_digests(self):
        # Publication helpers resolve an output path when imported.
        with TemporaryDirectory() as tmp:
            os.environ.setdefault("COGUARD_OUTPUT",tmp)
            from coguard_v2.jsa_suite import core_cases, heldout, verified, key
            cases = [*core_cases(), *extension_cases(), *live_cases()]
            self.assertEqual(len(cases),len({key(c) for c in cases}))
            for c in cases:
                heldout(c.seed)
            by_arm = Counter((c.exp,c.arm) for c in extension_cases())
            self.assertEqual(sorted(by_arm.values()),[180,360,720,1080])
            self.assertEqual(len(list(live_cases())),2400)
            self.assertEqual(len(list(core_cases())),24470)
            for seed in (42,10000,20000,25000,29999,40000,30000.0,True):
                with self.assertRaises(ValueError):
                    heldout(seed)
            f = Path(tmp)/"weights"
            f.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                verified(f,"0"*64)

    def test_ge_stationarity_and_reproducibility(self):
        for prob,length in ((.05,2.),(.15,3.),(.25,4.)):
            a,b = (GilbertElliott(prob,length,33100) for _ in range(2))
            self.assertAlmostEqual(a.g_to_b / (a.g_to_b+a.b_to_g),prob)
            self.assertAlmostEqual(1/a.b_to_g,length)
            seq = [a.packet() for _ in range(60000)]
            self.assertEqual(seq,[b.packet() for _ in seq])
            runs = sum(x and not y for x,y in zip(seq,seq[1:]))
            self.assertLess(abs(sum(seq)/len(seq)-prob),.012)
            self.assertLess(abs(sum(seq)/runs-length),.20)

    def test_duration_audit_distinguishes_skew_allowance(self):
        events = [dict(event="OBSERVE",id=3,lease=2.),dict(event="LOCK",id=3,r=1,acquired=1.,offset=.1),
                  dict(event="UNLOCK",id=3,r=1,t=5.1)]
        a = hold_audit(events,2.,.06)
        self.assertAlmostEqual(a["max_observed_hold_over_lease"],.05)
        self.assertEqual(a["lease_bound_violations"],0)
        self.assertEqual(hold_audit(events,2.,.04)["lease_bound_violations"],1)

    def test_dag_intervention_preserves_workload_and_child_slots(self):
        for topo in ("balanced","hub"):
            p,q = generate_instance(34300,"mega250",topo,held_out=True)
            for z in ZONE_COUNTS:
                partition = ZoneTopology(p,topo,z)
                self.assertEqual(set(partition.zone),set(range(z)))
            self.assertEqual(ZoneTopology(p,topo).sites[0].tolist(),ZoneTopology(p,topo,6).sites[0].tolist())
            g = ZoneTopology(p,topo,6).task_zone.tolist()
            baseline_degrees = sorted(len(t.pred) for t in p.tasks)
            degree = None
            for rho in (0.,.15,.35,.55):
                new = matched_graph(p,g,rho,34300)
                row_degrees = [len(t.pred) for t in new.tasks]
                self.assertEqual(sorted(row_degrees),baseline_degrees)
                if degree is not None:
                    self.assertEqual(row_degrees,degree)
                degree = row_degrees
                self.assertEqual(tuple(replace(t,pred=o.pred) for t,o in zip(new.tasks,p.tasks)),p.tasks)
                crossing = sum(g[i]!=g[j] for i,t in enumerate(new.tasks) for j in t.pred)
                self.assertEqual(crossing,round(rho*sum(degree)))
                self.assertTrue(all(len(set(t.pred))==len(t.pred) and all(j<i for j in t.pred)
                                    for i,t in enumerate(new.tasks)))

    def test_live_margin_and_race_window(self):
        os.environ.setdefault("COGUARD_OUTPUT",".")
        from coguard_v2.jsa_live import burst_record
        b = dict(start=3.,end=4.,deadline=4.5,burst_ms=2.,certified=True,scope=[7])
        rec = burst_record(b,[(3.2,7),(4.1,7),(3.5,8)],2.)
        self.assertEqual((rec["tau_safe_ms"],rec["slack_ms"],rec["races"]),(3.,1.,[7]))

    def test_tails_strict_deadlines_and_signed_rank_with_zeros(self):
        os.environ.setdefault("COGUARD_OUTPUT",".")
        from itertools import product
        import numpy as np
        from scipy.stats import rankdata
        from coguard_v2.jsa_statistics import distribution, profile_summary
        from coguard_v2.publication_statistics import pratt
        from coguard_v2.jsa_profile import STAGES
        times = [10.,25.,50.,100.,151.]
        stats = distribution(times)
        self.assertEqual((stats["p50"],stats["max"]),(50.,151.))
        raw = [dict(size="small",topology="hub",method="greedy_rec",device="cpu",zones=0,
                    peak_rss_mb=100.,peak_gpu_allocated_mb=0.,seed=34300,
                    **{s:t if s=="total_ms" else 0. for s in STAGES}) for t in times]
        summary,seeds = profile_summary(raw)
        self.assertEqual([summary[0][f"miss_{d}ms_pct"] for d in (25,50,100,150)],[60.,40.,20.,20.])
        self.assertEqual(seeds[0]["total_ms_p99"],stats["p99"])
        diff = np.array([0.,-1.,1.,-2.,-3.,-3.])
        ranks = rankdata(abs(diff))[diff!=0]
        obs = abs(np.dot(np.sign(diff[diff!=0]),ranks))
        outcomes = [abs(np.dot(signs,ranks)) for signs in product((-1,1),repeat=len(ranks))]
        self.assertAlmostEqual(pratt(diff),sum(x>=obs for x in outcomes)/len(outcomes))
