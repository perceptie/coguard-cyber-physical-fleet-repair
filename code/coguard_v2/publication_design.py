"""Publication cohorts. The tuple key includes every instance and method dimension."""
from dataclasses import asdict, dataclass
from itertools import product
from coguard.baselines import LEGACY

TOPOS = ("balanced", "hub")
SCALES = ("small", "medium", "large", "xl", "xxl", "mega250", "mega500", "mega1000")
REC = ("greedy_rec", "atc_resident_rec", "lns_rec")
HG = ("coguard2_g", "coguard2_s")
ZONE = ("coguard2_zone_g", "coguard2_zone_s")
NINE = ("no_update", "occ_retry", "static_d", *REC, *HG, "direct_atomic")
ABL = ("always_guard", "no_learned_prio", "no_learned_team", "no_reconcile", "no_imminence")
WIRE = ("naive_unbounded", "fixed_lease_1.5m", "fixed_lease_2.5m", "fixed_lease_4.0m",
        "coguard2_lease_adapt", "coguard2_lease_opt")
AMR = ("no_update", "naive_v1_coguard", "atc_rec_lease", "lns_rec_lease", "coguard2_full", "coguard2_no_redirect")

@dataclass(frozen=True)
class Case:
    exp: str
    size: str
    topology: str
    seed: int
    method: str
    disturbance: str = "multi_wave"
    c: float = .55
    w_wait: float = .85
    drop: float = 0.
    clock: float = 0.
    tail: str = "bounded"

    def key(self):
        return tuple(asdict(self).values())

def grid(exp, first, count, sizes, methods, topos=TOPOS, **axes):
    for (size, topo, seed, *opts), method in product(
            product(sizes, topos, range(first, first + count), *axes.values()), methods):
        assert 30000 <= seed <= 39999
        yield Case(exp, size, topo, seed, method, **dict(zip(axes, opts)))

def design():
    medium = ("medium",)
    yield from grid("exp1_main", 30000, 50, SCALES[:3], (*LEGACY, *REC, *HG, "direct_atomic"),
                    disturbance=("single_wave", "multi_wave"))
    yield from grid("exp1_main", 30000, 50, medium, ("rollout_mpc",))
    yield from grid("exp1b_strict", 30000, 50, medium, (*LEGACY[1:], "coguard2_strict"))
    yield from grid("exp2_phase_map", 31000, 30, medium, ("occ_retry", "static_d", "atc_resident_rec", *HG, "always_guard"),
                    c=(0., .2, .4, .65, .9), w_wait=(0., .3, .6, .95, 1.3))
    yield from grid("exp3_ablation", 32000, 50, SCALES[1:3], (*HG, *ABL))
    yield from grid("exp3_multiseed", 32000, 50, SCALES[1:3],
                    ("coguard_v2_warm", *(f"rl_seed{s}_{v}" for s, v in product((42, 102, 202), ("g", "s")))))
    yield from grid("exp4_wireless_lease", 33000, 30, medium, WIRE, drop=(0., .05, .15, .25))
    for size, n, methods in (("xl", 20, NINE), ("xxl", 20, (*NINE, *ZONE)),
                             ("mega250", 15, ("no_update", *REC[:2], HG[0], *ZONE)),
                             ("mega500", 15, ("no_update", *REC[:2], *ZONE)),
                             ("mega1000", 10, ("no_update", *REC[:2], *ZONE))):
        yield from grid("exp5_mega_scaling", 34000, n, (size,), methods)
    yield from grid("exp5_unseen_topo", 34100, 30, SCALES[1:3], NINE, ("multi_zone", "ring_corridor"))
    yield from grid("exp5_lognormal", 34200, 30, medium, NINE, tail=("lognormal",))
    yield from grid("exp6_live_clock", 35000, 30, medium,
                    ("no_update", "old_edge", "occ_retry", *REC[1:], "rollout_mpc", *HG, "coguard2_anytime", "direct_atomic"),
                    clock=(4., 12.))
    yield from grid("exp7_coupled_narrow_aisle", 36000, 20, SCALES[1:3], AMR, drop=(.1,))
