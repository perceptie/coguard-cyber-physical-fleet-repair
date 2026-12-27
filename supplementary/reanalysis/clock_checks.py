"""Reconstruct recorded decisions, not Linux timings. No sleep, IPC or GPU."""
import csv
import json
import os
from tempfile import TemporaryDirectory

import replay_controls as rc
from coguard.simulator import Floor, initial_snapshot
from coguard.audit import audit_trace
from coguard.kinematic_2d import make_kinematic_instance
from coguard.formal import reconcile_suffix
from coguard.instances import Row
from coguard_v2.arrays import Static, fast_reconcile
import numpy as np
import torch

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def identity(r):
    return int(r["wave"]), int(r["retry"])


def cache_checks():
    """Replay only the inputs to the two validators. No performance claims."""
    from coguard_v2 import jsa_profile as profile
    data = []
    tm = profile.Timing()
    for seed in range(34300, 34306):
        layout = ("balanced", "hub")[seed % 2]
        p, q = profile.generate_instance(seed, "mega1000", layout, held_out=True)
        s = profile.first_observation(p, q, tm)
        started = {i for i, t in enumerate(s.starts) if t is not None}
        proposal = tuple(Row(i % 16, r.team) for i, r in enumerate(s.plan))
        expected = reconcile_suffix(p, s, s.plan, proposal, started)
        shared, fresh = Static(p), Static(p)
        hits = []
        for rep in range(-1, 5):
            copy = tuple(list(proposal))
            assert copy is not proposal and copy == proposal
            assert not any(k is copy for k, v in fresh.cache)
            if rep >= 0:
                hits.append(any(k is proposal for k, v in shared.cache))
            assert fast_reconcile(shared, s, s.plan, proposal, started) == expected
            assert fast_reconcile(fresh, s, s.plan, copy, started) == expected
        data.append(dict(seed=seed, topology=layout, packed_on_entry=hits))
    return data


@torch.inference_mode()
def clock_checks(scope_hook=None):
    from coguard_v2 import publication_live as live
    from coguard_v2.publication_core import network
    from coguard_v2.instances_v2 import Timing
    model = network("coguard_v2_best.pt", "cpu")
    searches = []
    n = responses = 0

    def decode(s, tr, b):
        """The eligibility of a candidate can only decrease over elapsed time."""
        graph = live.build_repair_graph(p, s, tm)
        scores = live.host_scores(model([graph])[0])
        greedy = live.greedy_plan(graph, scores)

        def edits(plan):
            return {i for i in graph.pending.tolist() if plan[i] != s.plan[i]}

        def bound(ids):
            return min((s.now + float(graph.lower[i]) for i in ids), default=-float("inf"))

        original = edits(greedy)
        if scope_hook is not None:
            pending_ids = set(graph.pending.tolist())
            assert pending_ids == {i for i,t in enumerate(s.starts) if t is None}
            assert original and original <= pending_ids
            scope_hook(seed, r["topology"], clock, identity(tr), b, len(pending_ids), len(original),
                       bound(pending_ids), bound(original), (tr["executor_receive_ns"]-origin)/unit)
        if b is None:
            # A recorded skip is consistent only if it could have occurred by decision end.
            assert (bound(original) - (tr["decision_end_ns"] - origin)/unit) * clock <= 5.5
            plan = greedy
        else:
            assert (bound(original) - b["start"]) * clock > 5.5
            assert tr["decision_start_ns"]-origin <= b["start"]*unit <= b["end"]*unit <= tr["decision_end_ns"]-origin
            burst = live.focused_burst(p, s, graph, scores, greedy, rng)
            rank = np.argsort(burst.costs, kind="stable")
            assert burst.plan(0) == greedy
            # Test each rank at both possible extremes. An earlier-ranked
            # plan that fails even at the start must fail at any later cut.
            def choose(at):
                for idx in rank:
                    if idx == 0:
                        return 0
                    changed = edits(burst.plan(idx))
                    if changed and (bound(changed) - at) * clock > 2.:
                        return int(idx)
                raise AssertionError("Missing greedy plan")
            k = choose(b["start"])
            assert choose(b["end"]) == k
            plan = burst.plan(k)
            union = original | edits(plan)
            assert sorted(union) == b["scope"] and bound(union) == b["deadline"]
            assert b["certified"] and not b["races"] and b["end"] < b["deadline"]
            assert (tr["executor_receive_ns"] - origin)/unit < b["deadline"]
            diff = [i for i in union if plan[i] != greedy[i]]
            teams = [i for i in diff if plan[i].team != greedy[i].team]
            searches.append(dict(seed=seed, topology=r["topology"], clock=clock, wave=b["wave"],
                                 retry=b["retry"], position=k, changed=sorted(diff), teams=sorted(teams)))
        return live.admit(p, s, tm, graph, plan, scores, None, "full")[0]

    class Recorded(Floor):
        """Use archived receive times in the simulator's ordinary event loop."""
        def observe(self):
            nonlocal responses
            wave, retry = self.waiting.popleft()
            tr = next(messages)
            assert identity(tr) == (wave, retry) and tr["kind"] == "INSTALL"
            at = (tr["executor_receive_ns"] - origin)/unit
            assert abs((at-self.now)*clock - tr["obs_to_install_ms"]) < 1e-8
            b = triggers.pop((wave, retry), None)
            action = decode(self.snapshot(), tr, b)
            plan, mode, guards, timing = action
            assert plan != self.plan and mode != "none"
            self.emit("DECISION", wave=wave, retry=retry, mode=mode, ms=tr["obs_to_install_ms"])
            self.begin(plan, mode, guards, timing, wave, retry, inst=at)
            responses += 1
            if b is not None:
                pending[self.tx["id"]] = (b, searches[-1])

        def prepare(self):
            if self.tx["id"] in pending:
                b, record = pending[self.tx["id"]]
                races = sorted(i for i in b["scope"] if self.starts[i] is not None and self.starts[i] <= self.tx["inst"])
                assert not races
                record["started_by_prepare"] = len(set(self.tx["changes"]) - self.pending)
            super().prepare()

        def commit(self):
            uid, epoch = self.tx["id"], self.epoch
            super().commit()
            if uid in pending:
                assert self.epoch == epoch + 1
                pending.pop(uid)

    with (rc.root/"data/exp6_live_clock_jsa_episodes.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] != "coguard2_anytime":
                continue
            n += 1
            seed, clock, origin = int(r["seed"]), float(r["clock"]), int(r["origin_ns"])
            unit = clock * 1e6
            tm = Timing(ms_per_unit=clock)
            p, q, _ = make_kinematic_instance(seed, r["topology"], r["size"])
            rng = np.random.default_rng(seed + 4321)
            pending = {}
            triggers = {identity(x): x for x in json.loads(r["bursts"])}
            assert len(triggers) == int(r["attempted_bursts"])
            messages = iter(json.loads(r["transactions"]))
            f0 = Recorded(p, initial_snapshot(p), q.actual_durations, q.waves, hook=True)
            f0.run()
            assert not triggers and not pending and next(messages, None) is None
            result = audit_trace(p, f0.events, require_pairs=False)
            for field in ("WT","commits","aborts","urgent_count","urgent_on_time_rate",
                          "RT_selected","RT_participant","RT_total","makespan"):
                assert result[field] == float(r[field]), (field, result[field], r[field])
    return dict(episodes=n, installs=responses, searches=searches)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        os.environ["COGUARD_OUTPUT"] = tmp
        from coguard_v2.jsa_suite import environment
        environment()
        result = clock_checks()
        result["cache"] = cache_checks()
    print(json.dumps(result, indent=2, allow_nan=False))
