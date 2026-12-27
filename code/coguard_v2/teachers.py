"""Collect best-of-two expert trajectories with the actual curriculum executor."""
import argparse
import multiprocessing as mp
import os
import pickle
from pathlib import Path
from coguard.lns_baseline import atc_resident_rec, dynamic_rec
from .curriculum import curriculum
from .instances_v2 import SPLITS
from .sim_v2 import run

def worker_count(request):
    return min(request, 6 if os.getloadavg()[0] > 35 else 8)

def teacher(job):
    seed, directory = job
    path = directory / f"{seed}.pkl"
    if path.exists():
        return
    regime = curriculum(seed, "warm")
    public, private = regime.instance(seed)
    trials = []
    for ctrl in (atc_resident_rec, dynamic_rec):
        visits = []
        def trace(p, snap, tm):
            action = ctrl(p, snap, tm)
            pd = channel[0].observe(snap.now) if channel else 0.
            visits.append((snap, action[:3], pd))
            return action
        channel = []
        trace.set_channel = lambda estimator, lease: channel.append(estimator)
        result = run(public, private, trace, regime.timing, seed, drop=regime.drop)
        trials.append((result["WT"], visits))
    winner = min(range(2), key=lambda i: trials[i][0])
    data = seed,public,regime,trials[winner][1],winner,[cost for cost,_ in trials]
    with path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(data, f, protocol=5)
    path.with_suffix(".tmp").replace(path)

def collect(output, workers):
    folder = output / "teachers"
    folder.mkdir(parents=True,exist_ok=True)
    with mp.Pool(worker_count(workers)) as pool:
        for _ in pool.imap_unordered(teacher, ((s,folder) for s in SPLITS["warm"])):
            pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    collect(args.output, args.workers)
