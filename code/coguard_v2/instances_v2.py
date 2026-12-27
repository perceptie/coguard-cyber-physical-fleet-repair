"""Version-compatible generator with explicit experiment split enforcement."""
import math
import random
from coguard.instances import (PRESETS as V1_PRESETS, TOPOLOGIES, Robot, Task, Row, Wave,
                               Private, Timing, _stations, make_public)

PRESETS = {**V1_PRESETS, "deep_zone": (24, 5, 120), "mega250": (250, 32, 1000),
           "mega500": (500, 64, 2000), "mega1000": (1000, 100, 4000)}
SPLITS = {"warm": range(10000,10800), "rl": range(10800,11880),
          "select": range(11880,11919,2), "dev": range(20000,20020),
          "mega_dev": range(25000,25010)}

def validate_seed(seed, split=None):
    allowed = SPLITS.values() if split is None else (SPLITS[split],)
    if not any(seed in ids for ids in allowed):
        raise ValueError(f"instance seed outside authorized split: {seed}")

def generate_instance(seed, size="medium", topology="balanced", disturbance="multi_wave",
                      roles=3, tail="bounded", alpha_min=.75, alpha_max=1.9, speed_range=(24, 34),
                      *, held_out=False):
    if held_out:
        if not isinstance(seed, int) or not 30000 <= seed <= 39999:
            raise ValueError(f"invalid held-out instance seed: {seed}")
    else:
        validate_seed(seed)
    lo, hi = speed_range
    if not 0 < lo <= hi or not math.isfinite(hi):
        raise ValueError("invalid speed range")
    if topology not in TOPOLOGIES or disturbance not in ("single_wave", "multi_wave"):
        raise ValueError("unknown topology or disturbance")
    if roles not in (2, 3) or tail not in ("bounded", "lognormal") or not 0 < alpha_min <= 1 <= alpha_max:
        raise ValueError("invalid roles or duration distribution")
    n, m, count = PRESETS[size]
    rng = random.Random(seed)
    env = random.Random(seed ^ 0x9ED4A65B)
    stations = _stations(rng, m, topology)
    robots = [Robot(r % roles, rng.uniform(lo, hi), r % m) for r in range(n)]
    hub_count = round(.65 * count)
    assignment = ([0]*hub_count + [1+i % (m-1) for i in range(count-hub_count)]
                  if topology == "hub" else [i % m for i in range(count)])
    rng.shuffle(assignment)
    tasks, rows, durations = [], [], []
    pools = [[r for r, robot in enumerate(robots) if robot.role == k] for k in range(roles)]
    horizon = 7 * max(assignment.count(s) for s in range(m))
    for i, station in enumerate(assignment):
        q = sorted(rng.sample(range(roles), min(roles, 2 + (rng.random() < .34))))
        if roles == 2 and rng.random() < .23:
            q.append(rng.randrange(2))
            q.sort()
        team = []
        for k in q:
            team.append(rng.choice([r for r in pools[k] if r not in team]))
        pred = ()
        if i > m and rng.random() < .44:
            pred = tuple(sorted(rng.sample(range(max(0, i-3*m), i), 1 + (rng.random() < .17))))
        nominal = rng.uniform(3, 8)
        tasks.append(Task(station, tuple(q), nominal, pred, 1.,
                          horizon * (.42 + .72*i/count) + rng.uniform(6., 14.)))
        rows.append(Row(8, tuple(team)))
        ratio = (env.triangular(alpha_min, alpha_max, 1.) if tail == "bounded"
                 else env.lognormvariate(.02, .32))
        durations.append(nominal * ratio)
    waves = []
    for j, frac in enumerate((.11,) if disturbance == "single_wave" else (.11, .31, .53)):
        start = frac * horizon
        lo = int(count*(.36 + .18*j))
        eligible = list(range(lo, count))
        urgent = tuple(rng.sample(eligible, max(2, count//14)))
        outages = () if disturbance == "single_wave" else ((rng.randrange(n), 6. + 2*j),)
        overruns = tuple((i, env.uniform(1.12, 1.4)) for i in env.sample(range(count), max(2, count//9)))
        waves.append(Wave(start, urgent, (34. + 8*j if topology == "hub" else 24. + 6*j), outages, overruns))
    return make_public(stations, robots, tasks, rows, alpha_min, alpha_max, tail), Private(durations, tuple(waves))
