"""Stationary packet-indexed Gilbert–Elliott channel and bounded clock-offset trials."""
import random
from unittest.mock import patch

from coguard.simulator import initial_snapshot
from . import lease_channel
from .instances_v2 import Timing, generate_instance
from .lease_channel import ChannelFloor, Channel, run_floor
from .publication_core import controller
from .publication_wireless import NaiveLogical


class GilbertElliott:
    def __init__(self, p, length, seed):
        self.b_to_g = 1 / length
        self.g_to_b = p * self.b_to_g / (1 - p)
        if not (0 < self.b_to_g <= 1 and 0 < self.g_to_b <= 1):
            raise ValueError("invalid two-state transition probabilities")
        self.rng = random.Random(seed)
        self.bad = self.rng.random() < p

    def packet(self):
        dropped = self.bad
        flip = self.rng.random() < (self.b_to_g if dropped else self.g_to_b)
        if flip:
            self.bad = not self.bad
        return dropped


class BurstTransport:
    def u(self, *key):
        if key[-1] == "drop" and self.burst is not None:
            # The frozen transport drops when u < drop. Jitter and oscillator
            # offsets keep their original, independent, counter-keyed draws.
            return 0. if self.burst.packet() else 1.
        return super().u(*key)


class BoundedFloor(BurstTransport, ChannelFloor):
    pass


class UnboundedFloor(BurstTransport, NaiveLogical):
    pass


def hold_audit(events, median, skew):
    leases, locks, excess = {}, {}, []
    checks = violations = 0
    max_offset = 0.
    for e in events:
        kind = e["event"]
        if kind == "OBSERVE":
            leases[e["id"]] = e["lease"]
        elif kind == "LOCK":
            key = e["id"], e["r"]
            locks.setdefault(key, e["acquired"])
            max_offset = max(max_offset, abs(e["offset"]) / median)
        elif kind == "UNLOCK":
            start = locks.pop((e["id"], e["r"]))
            length = leases[e["id"]]
            if length is not None:
                over = (e["t"] - start) / median - length
                excess.append(over)
                checks += 1
                violations += over > skew + 1e-8
    return dict(lease_hold_checks=checks, max_observed_hold_over_lease=max(excess, default=None),
                lease_bound_violations=violations, max_abs_clock_offset_m=max_offset)


def run(case):
    p, q = generate_instance(case.seed, case.size, case.topology, held_out=True)
    naive = case.method == "naive_unbounded"
    cls = UnboundedFloor if naive else BoundedFloor
    length = (None if naive else float(case.method.rsplit("_",1)[1][:-1])
              if case.method.startswith("fixed_lease") else "adaptive")
    # risk_lease and lease_horizon both read this declared bound. Each worker
    # executes one trial at a time and restores the frozen default at exit.
    with patch.object(lease_channel, "SKEW", case.skew):
        model = controller(case.method, case.seed)
        channel = Channel()
        if hasattr(model, "set_channel"):
            model.set_channel(channel, length)
        f = cls(p, initial_snapshot(p), q.actual_durations, q.waves, model, Timing())
        f.arm_channel(case.seed, case.drop, length, channel)
        f.burst = (GilbertElliott(case.drop, case.burst_length, case.seed ^ 0x47E)
                   if case.arm == "burst" else None)
        f.skew = case.skew * p.median
        f.audit_bounds = not naive
        metrics = run_floor(f, q)
    metrics.update(hold_audit(f.events, p.median, case.skew), bound_audit=dict(f.bound_counts),
                   deadlocks=int(metrics["deadlock"]), hangs=int(metrics["hang"]),
                   wave_commit_fraction=metrics["commit_waves"] / metrics["waves"],
                   recovery_fraction=(metrics["recovered_waves"] / metrics["failed_waves"]
                                      if metrics["failed_waves"] else None),
                   finite_WT=metrics["WT"], p_good_to_bad=f.burst.g_to_b if f.burst else None,
                   p_bad_to_good=f.burst.b_to_g if f.burst else None)
    return metrics
