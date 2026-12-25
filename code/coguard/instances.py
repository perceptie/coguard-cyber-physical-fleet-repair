"""Public spatial task graph, immutable observations and evaluator-only draws.

Task IDs are in topological order. Robot IDs precede station IDs in the shared
resource namespace. A plan row contains a bounded dispatch priority and team.
Lower priority numbers dispatch first, with task ID as the stable tie-break.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import median

PRESETS = {"small": (8, 3, 24), "intermediate": (12, 4, 40), "medium": (16, 4, 60), "large": (32, 8, 120),
           "xl": (64, 12, 240), "xxl": (100, 16, 400)}
TOPOLOGIES = ("balanced", "hub", "multi_zone", "ring_corridor")
URGENT_WEIGHT = 12.0
EPS = 1.e-9


@dataclass(frozen=True, slots=True)
class Robot:
    role: int
    speed: float
    home: int


@dataclass(frozen=True, slots=True)
class Task:
    station: int
    roles: tuple[int, ...]
    nominal: float
    pred: tuple[int, ...]
    weight: float
    deadline: float


@dataclass(frozen=True, slots=True)
class Row:
    priority: int
    team: tuple[int, ...]


Plan = tuple[Row, ...]


@dataclass(frozen=True, slots=True)
class Public:
    stations: tuple
    robots: tuple[Robot, ...]
    tasks: tuple[Task, ...]
    initial_plan: Plan
    distances: tuple
    successors: tuple
    median: float
    alpha_min: float
    alpha_max: float
    tail: str

    def resources(self, i, row):
        return (*row.team, len(self.robots) + self.tasks[i].station)

    def travel(self, r, origin, target):
        return self.distances[origin][target] / self.robots[r].speed


@dataclass(frozen=True, slots=True)
class Wave:
    at: float
    urgent: tuple[int, ...]
    due_after: float
    outages: tuple[tuple[int, float], ...] = ()  # (robot, duration)
    overruns: tuple[tuple[int, float], ...] = ()  # evaluator only


@dataclass(slots=True)
class Private:
    actual_durations: list[float]
    waves: tuple[Wave, ...]


@dataclass(frozen=True, slots=True)
class Snapshot:
    now: float
    epoch: int
    plan: Plan
    starts: tuple
    finishes: tuple
    positions: tuple                 # last physically reached station
    legs: tuple                      # None or (destination, scheduled arrival)
    reservations: tuple              # tasks dispatched but not started
    unavailable_until: tuple
    weights: tuple
    deadlines: tuple

    @property
    def started(self):
        return frozenset(i for i, s in enumerate(self.starts) if s is not None)


@dataclass(frozen=True, slots=True)
class Timing:
    c: float = 0.55
    g: float = 0.075
    w_wait: float = 0.85
    delta_phase: float = 0.5          # execution time units
    max_retries: int = 4
    ms_per_unit: float | None = None

    def __post_init__(self):
        if min(self.c, self.g, self.w_wait, self.delta_phase, self.max_retries) < 0:
            raise ValueError("protocol latencies and retry budget must be nonnegative")
        if self.ms_per_unit is not None and self.ms_per_unit <= 0:
            raise ValueError("ms_per_unit must be positive")

    def prep(self, public, t_install, count):
        acquire = self.g * (1 + (count - 1) / 2) if count else 0
        return t_install + (acquire + self.w_wait) * public.median


def make_public(stations, robots, tasks, rows, alpha_min=.75, alpha_max=1.9, tail="bounded"):
    successors = [[] for _ in tasks]
    for i, task in enumerate(tasks):
        if any(p < 0 or p >= i for p in task.pred):
            raise ValueError("task IDs must follow precedence order")
        for p in task.pred:
            successors[p].append(i)
    distances = tuple(tuple(math.dist(a, b) for b in stations) for a in stations)
    public = Public(tuple(stations), tuple(robots), tuple(tasks), tuple(rows), distances,
                    tuple(map(tuple, successors)), median(t.nominal for t in tasks),
                    alpha_min, alpha_max, tail)
    if not valid_plan(public, public.initial_plan):
        raise ValueError("invalid initial coalition or priority")
    return public


def valid_plan(public, plan):
    if len(plan) != len(public.tasks):
        return False
    for t, row in zip(public.tasks, plan):
        if not isinstance(row.priority, int) or not 0 <= row.priority < 16:
            return False
        if (len(set(row.team)) != len(row.team)
                or any(r < 0 or r >= len(public.robots) for r in row.team)
                or sorted(public.robots[r].role for r in row.team) != sorted(t.roles)):
            return False
    return True


def _stations(rng, m, topology):
    if topology == "multi_zone":
        centers = ((22, 23), (75, 68), (24, 80))
        return [(centers[i % 3][0] + rng.uniform(-9, 9),
                 centers[i % 3][1] + rng.uniform(-9, 9)) for i in range(m)]
    if topology in ("hub", "ring_corridor"):
        n = m - (topology == "hub")
        ring = [(50 + 43 * math.cos(2 * math.pi * i/n),
                 50 + 43 * math.sin(2 * math.pi * i/n)) for i in range(n)]
        return [(50., 50.), *ring] if topology == "hub" else ring
    width = math.ceil(math.sqrt(m))
    height = math.ceil(m / width)
    return [(10 + 80*(i % width)/max(1, width-1), 10 + 80*(i//width)/max(1, height-1))
            for i in range(m)]


def generate_instance(seed, size="medium", topology="balanced", disturbance="multi_wave",
                      roles=3, tail="bounded", alpha_min=.75, alpha_max=1.9):
    if topology not in TOPOLOGIES or disturbance not in ("single_wave", "multi_wave"):
        raise ValueError("unknown topology or disturbance")
    if roles not in (2, 3) or tail not in ("bounded", "lognormal") or not 0 < alpha_min <= 1 <= alpha_max:
        raise ValueError("invalid roles or duration distribution")
    n, m, count = PRESETS[size]
    rng = random.Random(seed)
    env = random.Random(seed ^ 0x9ED4A65B)
    stations = _stations(rng, m, topology)
    robots = [Robot(r % roles, rng.uniform(24, 34), r % m) for r in range(n)]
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
