"""Frozen W7 publication suite. Run on Linux with python -m coguard.run_publication_experiments."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, is_dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter_ns

from .baselines import LEGACY, policy
from .instances import PRESETS, Timing, generate_instance
from .runtime_limits import THREAD_ENV, configure_environment, torch_threads
from .simulator import simulate

TOPOS = ("balanced", "hub")
SCALES = ("small", "medium", "large", "xl", "xxl")
MODERN = ("greedy_rec", "atc_resident_rec", "lns_rec", "coguard_g", "coguard_s")
MAIN = (*LEGACY, *MODERN, "direct_atomic")
NINE = ("no_update", "occ_retry", "static_d", *MODERN, "direct_atomic")
ABLATIONS = ("always_guard", "no_learned_prio", "no_learned_team", "no_reconcile", "no_imminence")
MULTISEED = ("warm_start", *(f"rl_seed{s}_{v}" for v in ("g", "s") for s in (42, 102, 202)))
BASELIVE = ("no_update", "old_edge", "occ_retry", "atc_resident_rec", "lns_rec", "rollout_mpc",
            "coguard_g", "coguard_s", "direct_atomic")
ZERO = ("occupancy_overlaps", "precedence_violations", "guard_bypasses", "invalid_commits")
BANDS = {"exp1_main": (30000, 50), "exp1b_strict": (30000, 50), "exp2_phase_map": (31000, 30),
         "exp3_ablation": (32000, 50), "exp3_multiseed": (32000, 50), "exp4_scalability": (33000, 30),
         "exp4_unseen_topo": (33100, 30), "exp4_lognormal": (33200, 30), "exp5_live_2d": (34000, 30)}
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/pub_exp_20261201"
CKPTS = ROOT / "outputs/hgat_repair_v1"
FILES = ("warm.pt", "hgat_repair_best.pt", *(f"hgat_repair_seed{s}.pt" for s in (42, 102, 202)))


@dataclass(frozen=True)
class Case:
    exp: str
    size: str
    topology: str
    disturbance: str
    c: float
    w_wait: float
    tail: str
    clock: float
    seed: int
    method: str

    def check(self):
        lower, n = BANDS[self.exp]
        assert self.seed >= 30000 and self.seed <= 39999 and lower <= self.seed < lower + n

    def key(self):
        return json.dumps(list(asdict(self).values()), separators=(",", ":"))


def design():
    def panel(exp, sizes, topos, disturbances, methods, latency=((.55, .85),), tail="bounded", clocks=(0.,)):
        start, n = BANDS[exp]
        for size, topo, dist, (c, w), clock, seed, method in product(
                sizes, topos, disturbances, latency, clocks, range(start, start+n), methods):
            case = Case(exp, size, topo, dist, c, w, tail, clock, seed, method)
            case.check()
            yield case
    multi = ("multi_wave",)
    yield from panel("exp1_main", SCALES[:3], TOPOS, ("single_wave", *multi), MAIN)
    yield from panel("exp1_main", ("medium",), TOPOS, multi, ("rollout_mpc",))
    yield from panel("exp1b_strict", ("medium",), TOPOS, multi,
                     ("coguard_strict", "occ_retry", "old_edge", "unit_min", "static_d", "rescue_pause"))
    yield from panel("exp2_phase_map", ("medium",), TOPOS, multi,
                     ("occ_retry", "static_d", "atc_resident_rec", "coguard_g", "coguard_s", "always_guard"),
                     latency=tuple(product((0., .2, .4, .65, .9), (0., .3, .6, .95, 1.3))))
    yield from panel("exp3_ablation", SCALES[1:3], TOPOS, multi, ("coguard_s", "coguard_g", *ABLATIONS))
    yield from panel("exp3_multiseed", SCALES[1:3], TOPOS, multi, MULTISEED)
    yield from panel("exp4_scalability", SCALES[3:], TOPOS, multi, NINE)
    yield from panel("exp4_unseen_topo", SCALES[1:3], ("multi_zone", "ring_corridor"), multi, NINE)
    yield from panel("exp4_lognormal", ("medium",), TOPOS, multi, NINE, tail="lognormal")
    yield from panel("exp5_live_2d", ("medium",), TOPOS, multi, BASELIVE, clocks=(4., 12.))


def encode(obj):
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(type(obj).__name__)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False, allow_nan=False, default=encode)
        fp.write("\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_snapshot():
    threads = subprocess.check_output(["ps", "-u", str(os.getuid()), "-o", "nlwp="], text=True)
    return {"uptime": subprocess.check_output(["uptime"], text=True).strip(),
            "load_average": os.getloadavg(), "user_thread_count": sum(map(int, threads.split())),
            "gpu0": subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,pci.bus_id,"
                        "memory.total,memory.used,utilization.gpu", "--format=csv,noheader"], text=True).strip()}


def provenance():
    import numpy as np
    import torch
    expected = json.loads((CKPTS / "final_sha256.json").read_text())["checkpoints_and_evidence"]
    frozen = {f: digest(CKPTS / f) for f in (*FILES, "training_curve.csv")}
    assert all(frozen[k] == expected[k] for k in frozen), "W7 artifact digest differs"
    checkpoint = torch.load(CKPTS / "hgat_repair_best.pt", map_location="cpu", weights_only=True)
    assert (checkpoint["seed"], checkpoint["epoch"]) == (202, 12)
    package = Path(__file__).parent
    sources = {p.name: digest(p) for p in sorted(package.glob("*.py"))
               if p.name not in ("publication_analysis.py", "run_publication_experiments.py")}
    return dict(weights_and_curve=frozen, sources=sources, runner_sha256=digest(Path(__file__)),
                checkpoint_selection={"seed": 202, "epoch": 12, "seeds": list(range(11880,11920,2))},
                training_band=[10000,11999], validation_band=[20000,20999], test_band=[30000,39999],
                bands=BANDS, seeds_for_sampling="episode seed + 4321", python=platform.python_version(),
                numpy=np.__version__, torch=torch.__version__, host=platform.node(), kernel=platform.release(),
                nice=os.getpriority(os.PRIO_PROCESS,0), threads={k: os.environ[k] for k in THREAD_ENV},
                torch_threads=[torch.get_num_threads(),torch.get_num_interop_threads()],
                gpu_visibility=os.environ["CUDA_VISIBLE_DEVICES"], gpu_memory_fraction=.2)


def initialize():
    configure_environment()
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.getpriority(os.PRIO_PROCESS, 0) >= 10
    torch_threads()


@lru_cache(None)
def network(filename, device):
    from .hgat_repair import CoGuardRepairPolicy
    return CoGuardRepairPolicy(str(CKPTS / filename), device=device).model


def controller(method, seed, device="cpu"):
    from .hgat_repair import CoGuardRepairPolicy
    from .lns_baseline import greedy_rec, atc_resident_rec, lns_rec
    ordinary = {"greedy_rec": greedy_rec, "atc_resident_rec": atc_resident_rec, "lns_rec": lns_rec}
    if method in ordinary:
        return ordinary[method]
    if method in (*LEGACY, "direct_atomic", "rollout_mpc"):
        return policy(method)
    ablation, variant, filename = "full", "coguard_g", "hgat_repair_best.pt"
    if method in ("coguard_s", "coguard_g"):
        variant = method
    elif method == "coguard_strict" or method in ABLATIONS:
        ablation = "no_reconcile" if method == "coguard_strict" else method
    elif method == "warm_start":
        filename = "warm.pt"
    elif method in MULTISEED:
        _, seed_tag, mode = method.split("_")
        filename, variant = f"hgat_repair_{seed_tag}.pt", f"coguard_{mode}"
    else:
        raise ValueError(method)
    return CoGuardRepairPolicy(model=network(filename, device), device=device, seed=seed+4321,
                               variant=variant, ablation=ablation)


def audit(metrics, tasks):
    assert metrics["audit_pass"] is True and metrics["completed"] == tasks
    assert all(metrics[k] == 0 for k in ZERO), {k: metrics[k] for k in ZERO}


def logical(case):
    case.check()
    p, q = generate_instance(case.seed, case.size, case.topology, case.disturbance, tail=case.tail)
    try:
        m = simulate(p, q, controller(case.method, case.seed),
                     Timing(c=case.c, w_wait=case.w_wait), collect_pairs=True).metrics
    except Exception as error:
        error.add_note(case.key())
        raise
    audit(m, len(p.tasks))
    return case.key(), dict(**asdict(case), **m)


def db_open(out):
    db = sqlite3.connect(out / "episodes.sqlite3", timeout=90)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, row TEXT NOT NULL)")
    return db


def pending(db, live):
    done = {r[0] for r in db.execute("SELECT id FROM episodes")}
    return [c for c in design() if (c.exp == "exp5_live_2d") == live and c.key() not in done]


def logical_suite(out, workers):
    import multiprocessing as mp
    with db_open(out) as db:
        todo = pending(db, False)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=initialize) as pool:
            for n, (key, row) in enumerate(pool.map(logical, todo, chunksize=1), 1):
                db.execute("INSERT INTO episodes VALUES (?,?)", (key, json.dumps(row, allow_nan=False)))
                if n % 20 == 0:
                    db.commit()
                if n % 200 == 0 or n == len(todo):
                    print(f'{row["exp"]} {n}/{len(todo)}', flush=True)


def live_trace_path(out, case):
    return (out / "live_traces" / case.topology / str(int(case.clock)) / case.method /
            f"seed{case.seed}.json.gz")


def live_one(case, out):
    from .kinematic_2d import make_kinematic_instance
    from .live_multiprocess import run_live_episode
    import torch
    case.check()
    public, private, floor = make_kinematic_instance(case.seed, case.topology, case.size)
    ctrl = controller(case.method, case.seed)
    assert not torch.cuda.is_initialized() and len(os.listdir("/proc/self/task")) == 1
    # Single-thread CPU-only Linux coordinator. Fork avoids a fifth OS resource-tracker process.
    result = run_live_episode(public, private, floor, ctrl, case.clock, start_method="fork")
    m = result.metrics
    audit(m, len(public.tasks))
    assert m["coordinator_pid"] != m["executor_pid"] and m["obstacle_collisions"] == 0
    assert m["replay_pass"] and m["pose_replay_pass"] and m["pose_samples"] > 0
    m["executor_lag_ms"] = [r["executor_lag_ms"] for r in result.receipts]
    trace = dict(**asdict(case), floor_map=floor, public=public, evaluator_private=private,
                 clock_origin_ns=result.clock_origin_ns, events=result.events, receipts=result.receipts,
                 trajectories=result.trajectories, gantt=result.gantt, metrics=m)
    path = live_trace_path(out, case)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wt", compresslevel=1) as fp:
        json.dump(trace, fp, default=encode, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)
    return dict(**asdict(case), **m, trace_path=str(path.relative_to(out)),
                trace_sha256=digest(path), event_count=len(result.events), receipt_count=len(result.receipts))


def live_shard(out, shard, count):
    with db_open(out) as db:
        # Static assignment survives restarts, independent of which other shard finished first.
        todo = [c for c in pending(db, True) if (c.seed - 34000) % count == shard]
        for i, case in enumerate(todo, 1):
            row = live_one(case, out)
            db.execute("INSERT INTO episodes VALUES (?,?)", (case.key(), json.dumps(row, allow_nan=False)))
            db.commit()
            if i % 20 == 0 or i == len(todo):
                print(f"live shard {shard} {i}/{len(todo)}", flush=True)


def run_live(out, count):
    child = None
    if count == 2:
        child = subprocess.Popen([sys.executable, "-u", "-m", __spec__.name, "live-shard",
                                  "--output", str(out), "--max-live-concurrent", "2"],
                                 env={**os.environ, "COGUARD_LIVE_PARENT": str(os.getpid())})
    try:
        live_shard(out, 0, count)
        if child and child.wait():
            raise RuntimeError("second live coordinator failed; inspect the shared run log")
    finally:
        if child:
            child.wait()


def times(values):
    import numpy as np
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values,95))) if len(values) else dict(n=0,mean=None,median=None,p95=None)


def runtime(out):
    import torch
    from .hgat_repair import build_repair_graph, _CACHE
    before = resource_snapshot()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert "2080 Ti" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.20, 0)
    rows = []
    for size in SCALES:
        for seed in range(33000,33010):
            assert 30000 <= seed < 40000
            topo = TOPOS[seed % 2]
            p, q = generate_instance(seed, size, topo)
            visits = []
            def observe(pub, snap, tm):
                visits.append(snap)
                return snap.plan, "none", (), tm
            episode = simulate(p, q, observe)
            audit(episode.metrics, len(p.tasks))
            snap, tm = visits[0], Timing()
            for method, device in [*((m,"cpu") for m in MODERN), ("coguard_g","cuda:0"),
                                   ("coguard_s","cuda:0"), ("cold_graph","cpu"), ("warm_graph","cpu")]:
                graph = method.endswith("_graph")
                fn = build_repair_graph if graph else controller(method, seed, device)
                for rep in range(-1,3):
                    if method == "cold_graph":
                        _CACHE.clear()
                    if device == "cuda:0":
                        torch.cuda.synchronize(0)
                    start = perf_counter_ns()
                    fn(p,snap,tm)
                    if device == "cuda:0":
                        torch.cuda.synchronize(0)
                    ms = (perf_counter_ns()-start)/1e6
                    if rep >= 0:
                        rows.append(dict(size=size, seed=seed, topology=topo, method=method,
                                         device=device, rep=rep, ms=ms))
        print("runtime completed", size, flush=True)
    grouped = {}
    for r in rows:
        grouped.setdefault((r["size"],r["method"],r["device"]),[]).append(r["ms"])
    assert len(rows) == 1350
    save(out / "runtime_rows.json", rows)
    save(out / "exp4_runtime_summary.json", dict(before=before, after=resource_snapshot(), audited_instances=50,
         rows=[dict(size=k[0],method=k[1],device=k[2],**times(v)) for k,v in grouped.items()],
         unit="ms", warmups_per_instance=1, repeats=3, clock="perf_counter_ns",
         design="First disturbance observation of no-update trajectory; 5 balanced, 5 hub per scale."))


def curves(out):
    keys = ("low_WT", "selection_WT", "high_WT", "sample_WT", "reward", "entropy_per_action")
    with (CKPTS / "training_curve.csv").open() as fp:
        rows = [dict(seed=int(r["seed"]), epoch=int(r["epoch"]), **{k: float(r[k]) if r[k] else None for k in keys})
                for r in csv.DictReader(fp) if r["stage"] in ("PPO","warm_selection")]
    assert sorted((r["seed"],r["epoch"]) for r in rows) == sorted(product((42,102,202),range(21)))
    save(out / "exp2_rl_curves.json", dict(rows=rows,source_sha256=digest(CKPTS/"training_curve.csv"),
         epoch_zero="Warm selection only. No policy samples, reward or entropy were measured at epoch zero."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("logical","runtime","live","live-shard","analysis"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, choices=range(1,5), default=4)
    parser.add_argument("--max-live-concurrent", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    initialize()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "live-shard":
        assert os.getppid() == int(os.environ["COGUARD_LIVE_PARENT"])
        live_shard(out, 1, 2)
        return
    with (out / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = provenance()
        run = out / "run_provenance.json"
        if run.exists():
            assert json.loads(run.read_text()) == json.loads(json.dumps(current)), "benchmark inputs changed"
        else:
            save(run, current)
        before = resource_snapshot()
        before.update(workers=args.workers if args.stage=="logical" else 1,
                      max_live_concurrent=args.max_live_concurrent if args.stage=="live" else 0)
        save(out / f"{args.stage}_before.json", before)
        if args.stage == "logical":
            curves(out)
            logical_suite(out, args.workers)
        elif args.stage == "runtime":
            runtime(out)
        elif args.stage == "live":
            run_live(out, args.max_live_concurrent)
        else:
            from .publication_analysis import summarize
            summarize(out)
        save(out / f"{args.stage}_after.json", resource_snapshot())


if __name__ == "__main__":
    main()

