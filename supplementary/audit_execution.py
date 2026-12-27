"""CPU replay of the wireless unbounded controls and all narrow-aisle episodes.

Check every non-runtime CSV field and independently recompute tardiness from
service events. Rebuild shared-cell occupancy and directed traversals from
the final robot paths, including the fragments kept after redirection. No
network access or modifications to the archived CSVs or simulator sources.
"""

import csv
import json
import math
import os
import sys
from collections import Counter
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audit_adaptive import ROOT, case_key, validate_episode

MOTION = "exp7_coupled_narrow_aisle"
LOSS = ("exp4_wireless_lease", "exp4b_burst_skew")


def scores(floor, row, terminal):
    """Recover the final orders and the censoring bound from the event trace."""
    jobs = floor.p.tasks
    weights = [j.weight for j in jobs]
    due = [j.deadline for j in jobs]
    started, finished = {}, {}
    for event in floor.events:
        which, when = event["event"], event["t"]
        if which == "WAVE":
            for i in event["urgent"]:
                if i not in started:
                    weights[i] = 12.0
                    due[i] = min(due[i], when + event["due_after"])
        elif which == "START":
            i = event["task"]
            assert i not in started and all(p in finished for p in jobs[i].pred)
            started[i] = when
        elif which == "FINISH":
            i = event["task"]
            assert i not in finished and started[i] < when
            finished[i] = when
    complete = len(finished) == len(jobs)
    assert complete == (not row["hang"])
    assert len(finished) == row["completed"]
    horizon = 7 * max(Counter(j.station for j in jobs).values())
    # A wake or a superseded timer can advance simulation time without
    # adding a row to the service log. Take the last executor cut.
    assert terminal == row["terminal_time"] == floor.now
    assert max(event["t"] for event in floor.events) <= terminal
    assert not floor.queue and not floor.callbacks
    cut = terminal if complete else max(terminal, 8 * horizon)
    assert cut == row["censor_time"]
    lower = sum(w * max(0.0, finished.get(i, cut) - due[i]) for i, w in enumerate(weights))
    assert lower == row["WT_censored_lower"]
    assert (lower if complete else None) == row["WT"]
    return int(complete)


def walk(floor, row):
    """Check final movements without the reservation table or its collision counters."""
    traffic = floor.traffic
    num = len(floor.p.robots)
    assert not traffic.legs and len(traffic.paths) == num
    ticks = math.ceil((floor.now - 1.0e-9) / traffic.dt)
    assert row["robot_steps"] == ticks * num
    cells, moves = {}, set()
    waits = switches = 0
    for robot, path in enumerate(traffic.paths):
        vertex = -1 - num * floor.p.robots[robot].home - robot
        tick = 0
        for leg in path:
            assert tick <= leg.begin <= leg.end <= ticks and vertex == leg.cells[0]
            if vertex >= 0:
                assert tick == leg.begin  # shared boundary after an accepted update
                switches += 1
            tick = leg.begin
            for nxt in leg.cells[1:]:
                tick += 1
                if nxt >= 0:
                    assert nxt in traffic.adj and (tick, nxt) not in cells
                    cells[tick, nxt] = robot
                if vertex >= 0 and nxt >= 0:
                    x0, y0 = divmod(vertex, 40)
                    x1, y1 = divmod(nxt, 40)
                    assert abs(x0 - x1) + abs(y0 - y1) <= 1
                    assert (tick, nxt, vertex) not in moves
                    moves.add((tick, vertex, nxt))
                    waits += int(nxt == vertex)
                elif nxt == vertex:
                    # Waiting in one's private berth is legal but uses no grid cell.
                    assert vertex < 0 and (-vertex - 1) % num == robot
                    waits += 1
                else:
                    assert min(nxt, vertex) < 0 <= max(nxt, vertex)
                    station, owner = divmod(-min(nxt, vertex) - 1, num)
                    assert owner == robot and traffic.docks[station] == max(nxt, vertex)
                vertex = nxt
            assert tick == leg.end
        assert vertex < 0
    assert waits == row["wait_steps"] and switches == row["redirects"]
    assert len(cells) == row["grid_vertex_samples"]
    assert not any(row[k] for k in ("traffic_deadlocks", "edge_swap", "fixed_obstacle", "vertex"))
    return len(cells), len(moves), switches


def replay():
    from coguard_v2 import jsa_wireless, publication_wireless
    from coguard_v2.jsa_design import extension_cases
    from coguard_v2.jsa_suite import core_cases, environment, episode

    environment()
    refs = {}
    for exp in (*LOSS, MOTION):
        with (ROOT / "data" / f"{exp}_episodes.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if exp == MOTION or row["method"] == "naive_unbounded":
                    key = case_key(row)
                    assert key not in refs
                    refs[key] = row
    assert len(refs) == 1020
    totals, completed = Counter(), Counter()
    cells = moves = changes = 0
    evaluate = publication_wireless.run_floor
    assert jsa_wireless.run_floor is evaluate

    # Capture references only for the duration of one case. Leave all event
    # scheduling, candidate generation, route updates and metric code intact.
    def observe(floor, inputs):
        dispatch = floor.dispatch
        terminal = None

        def clocked_dispatch():
            nonlocal terminal
            terminal = floor.now
            return dispatch()

        with patch.object(floor, "dispatch", clocked_dispatch):
            result = evaluate(floor, inputs)
        trace.append((floor, terminal))
        return result

    with (
        patch.object(publication_wireless, "run_floor", observe),
        patch.object(jsa_wireless, "run_floor", observe),
    ):
        for cases in (core_cases(), extension_cases()):
            for case in cases:
                if case.exp != MOTION and (
                    case.exp not in LOSS or case.method != "naive_unbounded"
                ):
                    continue
                trace = []
                actual = json.loads(episode(case)[2])
                validate_episode(actual, refs.pop(case_key(actual)))
                ((floor, terminal),) = trace
                completed[case.exp] += scores(floor, actual, terminal)
                totals[case.exp] += 1
                if case.exp == MOTION:
                    c, m, r = walk(floor, actual)
                    cells += c
                    moves += m
                    changes += r
    assert not refs and (cells, moves, changes) == (1063945, 1033760, 62)
    for exp, expected, finite in zip((*LOSS, MOTION), (240, 300, 480), (97, 48, 417)):
        assert (totals[exp], completed[exp]) == (expected, finite)
        print(f"{exp}: {expected} rows reproduced, {finite} complete, {expected - finite} censored")
    print(f"{cells:,} shared cell-times, {moves:,} moves or waits, {changes} redirects verified.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable all checks.")
    with TemporaryDirectory() as scratch:
        os.environ.update(
            COGUARD_TRAINING=str(ROOT / "checkpoints"),
            COGUARD_OUTPUT=scratch,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES="0",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
        )
        replay()
