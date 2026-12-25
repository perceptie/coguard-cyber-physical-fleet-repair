import heapq
import math
import os
import time
import unittest
from dataclasses import fields, replace

from coguard.instances import Public, Snapshot, Timing, generate_instance
from coguard.kinematic_2d import astar, extract_2d_trajectories, make_kinematic_instance
from coguard.live_multiprocess import replay_recorded_arrivals, run_live_episode


def dijkstra(grid, origin):
    """Independent all-cell shortest-path oracle with corner-safe diagonals."""
    distances = {origin: 0.}
    queue = [(0., origin)]
    while queue:
        cost, (x, y) = heapq.heappop(queue)
        if cost > distances[x, y]:
            continue
        for u in range(max(0, x-1), min(len(grid[0]), x+2)):
            for v in range(max(0, y-1), min(len(grid), y+2)):
                if "#" in (grid[v][u], grid[v][x], grid[y][u]):
                    continue
                new = cost + 2.5*math.hypot(u-x, v-y)
                if new < distances.get((u, v), math.inf):
                    distances[u, v] = new
                    heapq.heappush(queue, (new, (u, v)))
    return distances


class KinematicTests(unittest.TestCase):
    def test_connectivity_optimality_and_lower_bound(self):
        for topology in ("balanced", "hub"):
            for preset in ("small", "medium"):
                with self.subTest(topology=topology, preset=preset):
                    pub, private, floor = make_kinematic_instance(20000, topology, preset)
                    base, hidden = generate_instance(20000, preset, topology)
                    self.assertEqual((pub.tasks, pub.robots, pub.initial_plan, private),
                                     (base.tasks, base.robots, base.initial_plan, hidden))
                    self.assertEqual([len(row) for row in floor.occupancy], [40]*40)
                    detours = []
                    for s, dock in enumerate(floor.docks):
                        optimal = dijkstra(floor.occupancy, dock)
                        for d, target in enumerate(floor.docks):
                            distance = pub.distances[s][d]
                            self.assertAlmostEqual(optimal[target], distance)
                            detours.append(distance-math.dist(pub.stations[s], pub.stations[d]))
                            for k in range(len(floor.docks)):
                                self.assertLessEqual(distance, pub.distances[s][k]+pub.distances[k][d]+1e-8)
                            for r, robot in enumerate(pub.robots):
                                self.assertAlmostEqual(pub.travel(r, s, d), optimal[target]/robot.speed)
                    self.assertGreater(max(detours), 2.5)

    def test_no_corner_cutting(self):
        with self.assertRaisesRegex(ValueError, "disconnected"):
            astar((".#", "#."), (0, 0), (1, 1))
        self.assertEqual(astar(("..", "#."), (0, 0), (1, 1)), ((0, 0), (1, 0), (1, 1)))

    def test_kinematic_interpolation_and_corrupt_arrival(self):
        pub, _, fmap = make_kinematic_instance(3, "balanced")
        route = fmap.routes[0][1]
        t1 = route.arc_m[-1]/pub.robots[0].speed
        events = [dict(event="DEPART", t=0., robot=0, origin=0, dest=1),
                  dict(event="ARRIVE", t=t1, robot=0, dest=1)]
        poses = extract_2d_trajectories(fmap, events, dt=t1/17)[0]
        self.assertEqual(poses[0][1:], (*pub.stations[0], "transiting"))
        self.assertEqual(poses[-1][1:], (*pub.stations[1], "idle"))
        for t, x, y, _ in poses:
            floor_cell = (int(x/2.5), int(y/2.5))
            self.assertEqual(fmap.occupancy[floor_cell[1]][floor_cell[0]], ".")
            self.assertEqual((x, y), route.position(pub.robots[0].speed*t))
        events[-1]["t"] += .05
        with self.assertRaisesRegex(ValueError, "arrival inconsistent"):
            extract_2d_trajectories(fmap, events)

    def test_all_live_policies_on_both_floors(self):
        for topology in ("balanced", "hub"):
            pub, priv, fmap = make_kinematic_instance(20001, topology)
            for name in ("no_update", "old_edge", "occ_retry", "imminence_heur", "rollout_mpc", "direct_atomic"):
                with self.subTest(topology=topology, policy=name):
                    res = run_live_episode(pub, priv, fmap, name, ms_per_unit=2.)
                    m = res.metrics
                    self.assertEqual(m["coordinator_pid"], os.getpid())
                    self.assertNotEqual(m["executor_pid"], os.getpid())
                    self.assertTrue(m["audit_pass"] and m["replay_pass"] and m["pose_replay_pass"])
                    self.assertEqual(m["completed"], len(pub.tasks))
                    self.assertEqual(len(res.gantt), len(pub.tasks))
                    for key in ("guard_bypasses", "occupancy_overlaps", "precedence_violations",
                                "invalid_commits", "obstacle_collisions"):
                        self.assertEqual(m[key], 0)
                    self.assertEqual(len(res.trajectories), len(pub.robots))
                    for rec in res.receipts:
                        self.assertLessEqual(rec["decision_ms"], rec["exposure_ms"]+1e-8)
                        if rec["kind"] == "INSTALL":
                            self.assertIn(rec["arrival_sim_time"],
                                          [e["t"] for e in res.events if e["event"] == "INSTALL"])
                    if name == "no_update":
                        self.assertEqual(m["obs_to_install_ms"], [])

    def test_public_hook_and_measured_arrival_during_old_plan_execution(self):
        pub, priv, fmap = make_kinematic_instance(20000, "balanced")
        seen = []

        def slow_plan(public, snapshot, timing):
            self.assertIs(public, pub)
            self.assertIs(type(public), Public)
            self.assertIs(type(snapshot), Snapshot)
            self.assertIs(type(timing), Timing)
            self.assertEqual({f.name for f in fields(snapshot)}, {
                "now", "epoch", "plan", "starts", "finishes", "positions", "legs", "reservations",
                "unavailable_until", "weights", "deadlines"})
            self.assertFalse(hasattr(public, "actual_durations") or hasattr(public, "waves"))
            self.assertTrue(all(f is None or f <= snapshot.now for f in snapshot.finishes))
            seen.append(snapshot.now)
            if len(seen) == 1:
                time.sleep(.045)
                return tuple(replace(row, priority=7) for row in snapshot.plan), "atomic", (), timing
            return snapshot.plan, "none", (), timing

        res = run_live_episode(pub, priv, fmap, slow_plan, ms_per_unit=2.)
        first, *others = res.receipts
        self.assertEqual(first["kind"], "INSTALL")
        self.assertGreater(first["decision_ms"], 40.)
        self.assertGreaterEqual(first["obs_to_install_sim"], first["decision_ms"]/2.)
        self.assertAlmostEqual(first["arrival_sim_time"],
                               (first["executor_receive_ns"]-res.clock_origin_ns)/2e6)
        self.assertAlmostEqual(first["obs_to_install_ms"], first["decision_ms"]+
                               first["ipc_overhead_ms"]+first["executor_lag_ms"])
        self.assertTrue(any(e["event"] in ("START", "FINISH", "ARRIVE") and
                            first["obs_sim_time"] < e["t"] < first["arrival_sim_time"] for e in res.events))
        self.assertTrue(others)
        with self.assertRaisesRegex(AssertionError, "differs"):
            replay_recorded_arrivals(pub, priv, res.receipts, res.events[:-1])

    def test_unrevealed_durations_and_future_waves_cannot_change_first_observation(self):
        pub, priv, fmap = make_kinematic_instance(20004, "hub")
        first_wave = replace(priv.waves[0], at=1.)
        # All nominal services exceed three units; neither world can reveal a
        # service completion by t=1. Later services and future waves do differ.
        lower = replace(priv, actual_durations=[t.nominal*pub.alpha_min for t in pub.tasks],
                        waves=(first_wave,))
        upper = replace(priv, actual_durations=[t.nominal*pub.alpha_max for t in pub.tasks],
                        waves=(first_wave, *priv.waves[1:]))
        first_snapshots, makespans = [], []
        for hidden in (lower, upper):
            seen = []
            def inspect(public, snapshot, timing):
                seen.append(snapshot)
                return snapshot.plan, "none", (), timing
            result = run_live_episode(pub, hidden, fmap, inspect, ms_per_unit=2.)
            first_snapshots.append(seen[0])
            makespans.append(result.metrics["makespan"])
        self.assertEqual(first_snapshots[0], first_snapshots[1])
        self.assertEqual(first_snapshots[0].now, 1.)
        self.assertNotEqual(makespans[0], makespans[1])


if __name__ == "__main__":
    unittest.main()
