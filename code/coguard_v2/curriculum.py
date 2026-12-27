"""Deterministic instance regimes shared by teachers, RL and selection."""
from dataclasses import dataclass
import random
from .instances_v2 import Timing, validate_seed, generate_instance

@dataclass(frozen=True)
class Regime:
    size: str
    topology: str
    disturbance: str
    speeds: tuple
    drop: float | None
    timing: Timing

    def instance(self, seed):
        return generate_instance(seed, self.size, self.topology, self.disturbance, speed_range=self.speeds)

def curriculum(seed, split):
    validate_seed(seed, split)
    if split not in ("warm", "rl"):
        raise ValueError(split)
    rng = random.Random(seed ^ 716931)
    size = rng.choices(("small","intermediate","medium","deep_zone"), (.2,.2,.4,.2))[0]
    topo = rng.choice(("balanced","hub"))
    wave = "single_wave" if rng.random() < .3 else "multi_wave"
    speeds = (10,14) if rng.random() < .30 else (24,34)
    drop = rng.uniform(.05,.25) if rng.random() < .25 else None
    timing = rng.choice((Timing(c=.05,w_wait=.1),Timing(),Timing(c=.85,w_wait=1.3),
                         Timing(c=rng.uniform(0,.9),w_wait=rng.uniform(0,1.3))))
    return Regime(size, topo, wave, speeds, drop, timing)
