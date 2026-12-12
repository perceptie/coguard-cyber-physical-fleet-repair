"""JSA experiment entry points, checked inputs, and restartable held-out cohorts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sqlite3
import time

import networkx
import numpy as np
import scipy
import torch

from coguard.runtime_limits import THREAD_ENV, torch_threads
from .instances_v2 import PRESETS
from .publication_core import checkpoint_dir, logical
from .publication_design import design
from .publication_suite import OUT, dump, resource, db_open, store_row
from .publication_wireless import wireless

WEIGHTS = {
    "best": "d9060a7de24ddeee1307ed15fbad540434bd84261215dbc5d38f1634a3c39b37",
    "seed102": "d9060a7de24ddeee1307ed15fbad540434bd84261215dbc5d38f1634a3c39b37",
    "seed202": "2cc9d6c620fd3fd8b54b5477ce09247a2fc609e8d16a68e9e865c9dbef191303",
    "seed42": "e8d7835b9553f09c7d32a35e63b172e89dfce09bafa7d22a2428e9be7a411556",
    "warm": "c65e0578ed9e8f7ab32031cede2a2d6a07a85c33e168938f85efb3fec3b69389",
}
HISTORY = "c3520a8a79230e5cb151ba71fd63d79948a438f5e52d0dde8ddfe057e10b912a"
SUMMARY = "1af4d1957307c96febb9a15a9e36e96d9f1c5d97376a43f53a9416759db3d868"
CURVES = "be570b0519bceb83322baa00570e56457cf98ffcbad6012e176407f7e89d44dc"
BASELINE = "a67786360ef7f85f2125961e560b8f5343a7a3296e61ea35517acf45e9980eae"
HERE = Path(__file__).resolve().parent
PUBLIC_DATA = HERE.parents[1] / "data"


def heldout(seed):
    if type(seed) is not int or not 30000 <= seed <= 39999:
        raise ValueError(f"out-of-band evaluation seed {seed}")


def verified(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch in {path.name}: {actual}")
    return actual


def environment():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert all(os.environ[k] == "1" for k in THREAD_ENV)
    torch_threads()
    train = checkpoint_dir()
    expected = {f"coguard_v2_{k}.pt": v for k, v in WEIGHTS.items()}
    assert set(p.name for p in train.glob("*.pt")) == set(expected)
    for name, value in expected.items():
        verified(train / name, value)
    verified(train.parent / "hgat_repair_v1/hgat_repair_best.pt", BASELINE)


def training_bundle():
    """Validate the public export before rebuilding its derived rows at report time."""
    path = PUBLIC_DATA / "exp2_rl_curves.json"
    verified(path, CURVES)
    bundle = json.loads(path.read_text(encoding="utf-8"))
    # The two archived hashes identify the original inputs before anonymization.
    assert bundle["history_sha256"] == HISTORY
    assert bundle["training_summary_sha256"] == SUMMARY
    history = bundle["history"]
    assert set(history["runs"]) == {"42", "102", "202"}
    for tag, rows in history["runs"].items():
        assert [r["epoch"] for r in rows] == list(range(23))
        for r in rows[1:]:
            assert r["seed"] == int(tag)
            assert all(10000 <= s <= 11999 for s in r["cases"])
            assert all(10000 <= v["case"] <= 11999 for v in r["panel"])
    return {k: bundle[k] for k in ("history", "history_sha256", "training_summary", "training_summary_sha256")}


def preflight():
    train = checkpoint_dir()
    state = torch.load(train / "coguard_v2_best.pt", map_location="cpu", weights_only=True)
    assert (state["seed"], state["epoch"]) == (102, 22)
    bundle = training_bundle()
    assert torch.cuda.device_count() == 1 and "2080 Ti" in torch.cuda.get_device_name(0)
    dump(OUT / "exp2_rl_curves.json", bundle)
    cases = list(core_cases())
    dump(OUT / "run_provenance.json", dict(host=platform.node(), python=platform.python_version(),
         torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__, networkx=networkx.__version__,
         weights=WEIGHTS, baseline_sha256=BASELINE, selected_seed=102, selected_epoch=22,
         gpu0=torch.cuda.get_device_name(0), system=resource(), core_counts=Counter(c.exp for c in cases),
         settings={k:os.environ[k] for k in (*THREAD_ENV,"CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER")}))


def core_cases():
    return (c for c in design() if c.exp != "exp6_live_clock")


def key(case):
    return json.dumps(asdict(case), sort_keys=True)


def episode(case):
    heldout(case.seed)
    start = time.monotonic()
    if case.exp in ("exp4_wireless_lease", "exp7_coupled_narrow_aisle"):
        metrics = wireless(case)
    elif case.exp == "exp4b_burst_skew":
        from .jsa_wireless import run
        metrics = run(case)
    elif case.exp == "exp5e_zone_dse":
        from .jsa_zoning import run
        metrics = run(case)
    elif case.exp == "exp6_live_clock_jsa":
        from .jsa_live import live
        metrics = live(case)
    else:
        metrics = logical(case)
    assert metrics["audit_pass"] and (metrics.get("hang") or metrics["completed"] == PRESETS[case.size][2])
    row = dict(**asdict(case), **metrics, status="ok", seconds=time.monotonic()-start)
    return key(case), case.exp, json.dumps(row, allow_nan=False)


def pooled(cases, workers):
    assert 32 <= workers <= 48
    cases = list(cases)
    assert len({key(c) for c in cases}) == len(cases)
    for c in cases:
        heldout(c.seed)
    with db_open() as db:
        seen = {row[0] for row in db.execute("SELECT id FROM episodes")}
    cases = [c for c in cases if key(c) not in seen]
    # Spread high-cost mega instances over the run without scheduling all large
    # single-graph attention tensors concurrently.
    np.random.default_rng(20261210).shuffle(cases)
    from concurrent.futures import wait, FIRST_COMPLETED
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool, db_open() as db:
        pending = {}
        it = iter(cases)
        for c in it:
            pending[pool.submit(episode, c)] = c
            if len(pending) >= workers * 2:
                break
        count = 0
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                c = pending.pop(future)
                try:
                    store_row(db, future.result())
                except Exception as exc:
                    raise RuntimeError(f"failed case {key(c)}") from exc
                count += 1
                nxt = next(it, None)
                if nxt is not None:
                    pending[pool.submit(episode, nxt)] = nxt
            db.commit()
            if count % 500 < len(done):
                print(f"completed {count}/{len(cases)}", flush=True)


def main():
    import fcntl
    args = argparse.ArgumentParser()
    args.add_argument("stage", choices=("preflight","core","extension","profile","live","report"))
    args.add_argument("--workers", type=int, default=40)
    opts = args.parse_args()
    if OUT.resolve().is_relative_to(PUBLIC_DATA.resolve()):
        args.error("Use a separate COGUARD_OUTPUT directory outside the frozen data tree.")
    environment()
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opts.stage == "preflight":
            preflight()
        elif opts.stage == "core":
            pooled(core_cases(), opts.workers)
        elif opts.stage == "extension":
            from .jsa_design import extension_cases
            pooled(extension_cases(), opts.workers)
        elif opts.stage == "profile":
            from .jsa_profile import run
            run()
        elif opts.stage == "live":
            from .jsa_live import run
            run()
        else:
            from .jsa_evidence import run
            run()


if __name__ == "__main__":
    main()
