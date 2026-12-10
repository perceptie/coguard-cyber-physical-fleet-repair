"""Point robots on a metric factory grid. Coordinates are (x, y), in metres."""
from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import accumulate

from .instances import generate_instance


CELL_M = 2.5
SIZE = 40
MOVES = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


def _layout(topology):
    # Inclusive rack/wall rectangles; one empty cell is already 2.5 m wide.
    if topology == "balanced":
        docks = ((4, 4), (35, 4), (4, 35), (35, 35))
        racks = [(x, y, x+3, y+11) for x in (8, 15, 22, 29) for y in (5, 24)]
        racks += [(3, 18, 12, 19), (27, 20, 36, 21)]
    elif topology == "hub":
        docks = ((20, 20), (35, 20), (8, 34), (8, 5))
        # Three openings into the assembly cell; feeder aisles wrap around it.
        racks = [(14, 14, 25, 15), (14, 25, 25, 26), (14, 16, 15, 18),
                 (14, 22, 15, 24), (24, 16, 25, 18), (24, 22, 25, 24),
                 (5, 9, 10, 16), (5, 23, 10, 30), (17, 3, 20, 11),
                 (17, 29, 20, 36), (29, 6, 32, 16), (29, 24, 32, 34)]
    else:
        raise ValueError("2D factory topologies are balanced and hub")
    walls = {(x, y) for x in range(SIZE) for y in range(SIZE)
             if x in (0, SIZE-1) or y in (0, SIZE-1)}
    for x0, y0, x1, y1 in racks:
        walls.update((x, y) for x in range(x0, x1+1) for y in range(y0, y1+1))
    return tuple("".join("#" if (x, y) in walls else "." for x in range(SIZE))
                 for y in range(SIZE)), docks


def _free(grid, x, y):
    return 0 <= y < len(grid) and 0 <= x < len(grid[y]) and grid[y][x] == "."


def _legal(grid, a, b):
    x, y = a
    u, v = b
    return (max(abs(x-u), abs(y-v)) == 1 and _free(grid, u, v)
            and (x == u or y == v or (_free(grid, x, v) and _free(grid, u, y))))


def _octile(a, b):
    dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
    return max(dx, dy) + (math.sqrt(2)-1)*min(dx, dy)


def astar(grid, start, goal):
    """Shortest 8-neighbour path, with consistent octile heuristic and stable ties."""
    if not (_free(grid, *start) and _free(grid, *goal)):
        raise ValueError("dock on a wall or outside floor")
    costs, previous = {start: 0.}, {}
    queue = [(_octile(start, goal), 0., start)]
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost != costs[cell]:
            continue
        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return tuple(reversed(path))
        for dx, dy in MOVES:
            nxt = cell[0]+dx, cell[1]+dy
            if _legal(grid, cell, nxt):
                new = cost + math.hypot(dx, dy)
                if new < costs.get(nxt, math.inf):
                    costs[nxt], previous[nxt] = new, cell
                    heapq.heappush(queue, (new+_octile(nxt, goal), new, nxt))
    raise ValueError(f"disconnected docks {start} and {goal}")


def _center(cell):
    return (cell[0]+.5)*CELL_M, (cell[1]+.5)*CELL_M


@dataclass(frozen=True, slots=True)
class Route:
    cells: tuple
    xy: tuple
    arc_m: tuple

    @classmethod
    def from_cells(cls, cells):
        xy = tuple(map(_center, cells))
        arc = tuple(accumulate((math.dist(a, b) for a, b in zip(xy, xy[1:])), initial=0.))
        return cls(cells, xy, arc)

    def position(self, distance):
        i = bisect_right(self.arc_m, max(0., distance))-1
        if i == len(self.xy)-1:
            return self.xy[-1]
        f = (max(0., distance)-self.arc_m[i])/(self.arc_m[i+1]-self.arc_m[i])
        a, b = self.xy[i], self.xy[i+1]
        return a[0]+f*(b[0]-a[0]), a[1]+f*(b[1]-a[1])


@dataclass(frozen=True, slots=True)
class FloorMap2D:
    topology: str
    occupancy: tuple
    docks: tuple
    routes: tuple
    homes: tuple
    speeds: tuple
    cell_m: float = CELL_M

    def require_free(self, xy):
        if not _free(self.occupancy, math.floor(xy[0]/self.cell_m), math.floor(xy[1]/self.cell_m)):
            raise ValueError(f"obstacle collision at {xy}")

    def audit_routes(self):
        """Check every segment's swept grid cells, including both diagonal flanks."""
        for s, row in enumerate(self.routes):
            for d, path in enumerate(row):
                if (path.cells[0], path.cells[-1]) != (self.docks[s], self.docks[d]):
                    raise ValueError("route endpoint mismatch")
                if Route.from_cells(path.cells) != path:
                    raise ValueError("metric polyline disagrees with routed cells")
                for xy in path.xy:
                    self.require_free(xy)
                if not all(_legal(self.occupancy, a, b) for a, b in zip(path.cells, path.cells[1:])):
                    raise ValueError("illegal A* segment or diagonal corner cut")


def make_kinematic_instance(seed, topology, preset="small", disturbance="multi_wave"):
    """Return (W1 Public, evaluator-only Private, FloorMap2D) in metres and W1 time."""
    if preset not in ("small", "medium"):
        raise ValueError("2D factory presets are small and medium")
    public, private = generate_instance(seed, preset, topology, disturbance)
    grid, docks = _layout(topology)
    docks = docks[:len(public.stations)]
    paths = {}
    for i, start in enumerate(docks):
        for j in range(i, len(docks)):
            path = astar(grid, start, docks[j])
            paths[i, j], paths[j, i] = path, tuple(reversed(path))
    routes = tuple(tuple(Route.from_cells(paths[i, j]) for j in range(len(docks)))
                   for i in range(len(docks)))
    floor = FloorMap2D(topology, grid, docks, routes, tuple(r.home for r in public.robots),
                       tuple(r.speed for r in public.robots))
    floor.audit_routes()
    public = replace(public, stations=tuple(map(_center, docks)),
                     distances=tuple(tuple(p.arc_m[-1] for p in row) for row in routes))
    return public, private, floor


class TrajectorySampler:
    """Analytic constant-speed legs; samples are right-continuous at event times."""

    def __init__(self, floor_map, dt=.25):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.floor, self.dt, self.tick = floor_map, dt, 0
        self.stations = list(floor_map.homes)
        self.legs = [None]*len(self.stations)
        self.active = {}
        self.state = ["idle"]*len(self.stations)
        self.trajectories = {r: [] for r in range(len(self.stations))}

    def sample(self, t):
        for r, station in enumerate(self.stations):
            leg = self.legs[r]
            if leg is None:
                xy = _center(self.floor.docks[station])
            else:
                start, route = leg
                xy = route.position((t-start)*self.floor.speeds[r])
            self.floor.require_free(xy)
            self.trajectories[r].append((t, *xy, self.state[r]))

    def before(self, t):
        while self.tick*self.dt < t:
            self.sample(self.tick*self.dt)
            self.tick += 1

    def event(self, e):
        t, kind = e["t"], e["event"]
        self.before(t)
        if kind == "DEPART":
            r, s, d = e["robot"], e["origin"], e["dest"]
            if self.stations[r] != s or self.state[r] != "idle":
                raise ValueError("unexpected physical departure")
            self.legs[r] = t, self.floor.routes[s][d]
            self.state[r] = "transiting"
        elif kind == "ARRIVE":
            r, d = e["robot"], e["dest"]
            start, route = self.legs[r]
            if (route.cells[-1] != self.floor.docks[d] or
                    not math.isclose(t-start, route.arc_m[-1]/self.floor.speeds[r], abs_tol=1e-8)):
                raise ValueError("arrival inconsistent with A* leg and robot speed")
            self.stations[r], self.legs[r], self.state[r] = d, None, "idle"
        elif kind == "START":
            self.active[e["task"]] = e["team"]
            for r in e["team"]:
                if self.stations[r] != e["station"] or self.state[r] != "idle":
                    raise ValueError("task starts with a missing or occupied robot")
                self.state[r] = "executing"
        elif kind == "FINISH":
            for r in self.active.pop(e["task"]):
                self.state[r] = "idle"

    def finish(self, t):
        self.before(t)
        # A pending no-op response can keep a live clock open after the last event.
        for poses in self.trajectories.values():
            while poses and poses[-1][0] >= t:
                poses.pop()
        self.sample(t)
        return self.trajectories


def extract_2d_trajectories(floor_map, events, dt=.25):
    """Reconstruct all robots from W1 events; audit the map and every sampled pose."""
    floor_map.audit_routes()
    sampler = TrajectorySampler(floor_map, dt)
    for e in events:
        sampler.event(e)
    return sampler.finish(events[-1]["t"] if events else 0.)
