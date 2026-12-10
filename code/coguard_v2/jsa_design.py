"""Extensions to the frozen held-out publication design."""
from dataclasses import dataclass
from itertools import product
from .publication_design import Case, TOPOS, WIRE

ZONE_COUNTS = (1, 2, 4, 8, 12, 16)
DENSITIES = (0., .15, .35, .55)
CLOCKS = (2., 4., 8., 12.)
LIVE_METHODS = ("no_update", "old_edge", "occ_retry", "atc_resident_rec", "lns_rec", "rollout_mpc",
                "coguard2_g", "coguard2_s", "coguard2_anytime", "direct_atomic")


@dataclass(frozen=True)
class ExtensionCase(Case):
    arm: str = ""
    burst_length: float = 0.
    skew: float = .04
    zones: int = 0
    target_rho: float | None = None


def extension_cases():
    for topo, seed, method in product(TOPOS, range(33100, 33130), WIRE):
        for p, length in ((.05, 2.), (.15, 3.), (.25, 4.)):
            yield ExtensionCase("exp4b_burst_skew", "medium", topo, seed, method,
                                arm="burst", drop=p, burst_length=length)
        if topo == "hub":
            for skew in (0., .04, .10, .20):
                yield ExtensionCase("exp4b_burst_skew", "medium", topo, seed, method,
                                    arm="skew", drop=.15, skew=skew)
    for topo, seed in product(TOPOS, range(34300, 34315)):
        for z in ZONE_COUNTS:
            yield ExtensionCase("exp5e_zone_dse", "mega250", topo, seed, "coguard2_zone_g",
                                arm="granularity", zones=z)
        for rho, method in product(DENSITIES, ("atc_resident_rec", "greedy_rec", "coguard2_zone_g")):
            yield ExtensionCase("exp5e_zone_dse", "mega250", topo, seed, method,
                                arm="density", zones=6, target_rho=rho)


def live_cases():
    for topo, seed, clock, method in product(TOPOS, range(35000, 35030), CLOCKS, LIVE_METHODS):
        yield Case("exp6_live_clock_jsa", "medium", topo, seed, method, clock=clock)
