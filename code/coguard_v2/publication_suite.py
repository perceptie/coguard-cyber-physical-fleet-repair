"""Resumable held-out runner. All persisted rows have the full experimental identity."""
import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import traceback
from coguard.runtime_limits import THREAD_ENV, torch_threads
from coguard_v2.instances_v2 import PRESETS
from .publication_design import design
from .publication_core import checkpoint_dir, logical

OUT = Path(os.environ["COGUARD_OUTPUT"])
BEST = "d9060a7de24ddeee1307ed15fbad540434bd84261215dbc5d38f1634a3c39b37"

def dump(path, obj):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2)+"\n")
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def initialize():
    assert __debug__ and os.getpriority(os.PRIO_PROCESS, 0) == 5
    assert all(os.environ[k]=="1" for k in THREAD_ENV)
    assert os.environ["CUDA_DEVICE_ORDER"]=="PCI_BUS_ID" and os.environ["CUDA_VISIBLE_DEVICES"]=="0"
    torch_threads()

def resource():
    return dict(utc=time.time(), uptime=subprocess.check_output(["uptime"],text=True).strip(),
                gpu0=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,pci.bus_id,utilization.gpu,memory.used","--format=csv,noheader"],text=True).strip())

def preflight():
    import torch
    import numpy
    from .hgat_v2 import HGATRepairNetV2
    train = checkpoint_dir()
    frozen = {p.name:digest(p) for p in sorted(train.glob("coguard_v2_*.pt"))}
    assert frozen["coguard_v2_best.pt"] == frozen["coguard_v2_seed102.pt"] == BEST
    state = torch.load(train/"coguard_v2_best.pt",map_location="cpu",weights_only=True)
    model = HGATRepairNetV2()
    model.load_state_dict(state["model"])
    params = sum(p.numel() for p in model.parameters())
    assert (state["seed"], state["epoch"], params) == (102, 22, 69833)
    hist = json.loads((train/"history.json").read_text())
    assert set(hist["runs"]) == {"42","102","202"}
    for seed, rows in hist["runs"].items():
        assert [r["epoch"] for r in rows]==list(range(23)) and all(r["seed"]==int(seed) for r in rows)
        for r in rows[1:]:
            assert all(10000<=s<=11999 for s in r["cases"])
            assert all(10000<=v["case"]<=11999 for v in r["panel"])
    dump(OUT/"exp2_rl_curves.json", dict(history=hist,history_sha256=digest(train/"history.json"),
        training_curve_sha256=digest(train/"training_curve.csv"), epoch_zero="Warm start: selection only; no RL trajectory statistics."))
    cases=list(design())
    assert len(cases)==len({c.key() for c in cases}) and all(30000<=c.seed<=39999 for c in cases)
    import coguard
    packages = [Path(__file__).parent,Path(coguard.__file__).parent]
    sources={p.parent.name+"/"+p.name:digest(p) for folder in packages for p in sorted(folder.iterdir())
             if p.suffix in (".py",".cpp",".so")}
    dump(OUT/"run_provenance.json", dict(sha256=frozen,baseline_sha256=digest(train.parent/"hgat_repair_v1"/"hgat_repair_best.pt"),
        best_seed=102,best_epoch=22,parameters=params,design_counts=Counter(c.exp for c in cases),sources=sources,
        seed_bands=dict(training=[10000,11999],development=[20000,20999],probe=[25000,25999],held_out=[30000,39999]),
        python=sys.version,torch=torch.__version__,numpy=numpy.__version__,startup=resource(),
        torch_threads=[torch.get_num_threads(),torch.get_num_interop_threads()],nice=os.getpriority(os.PRIO_PROCESS,0),
        environment={k:os.environ[k] for k in (*THREAD_ENV,"CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER")},
        gpu_memory_fraction=.30))

def db_open():
    db=sqlite3.connect(OUT/"episodes.sqlite3",timeout=90)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, exp TEXT NOT NULL, row TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS runner_errors (id TEXT NOT NULL, logged REAL NOT NULL, row TEXT NOT NULL)")
    return db

def store_row(db, record):
    if json.loads(record[2])["status"]=="error":
        db.execute("INSERT INTO runner_errors VALUES (?,?,?)",(record[0],time.time(),record[2]))
    db.execute("""INSERT INTO episodes VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET row=excluded.row
                 WHERE json_extract(episodes.row,'$.status')='error'""", record)

def evaluate(case):
    assert 30000 <= case.seed <= 39999
    start=time.monotonic()
    try:
        if case.exp in ("exp4_wireless_lease","exp7_coupled_narrow_aisle"):
            from .publication_wireless import wireless
            m=wireless(case)
        elif case.exp=="exp6_live_clock":
            from .publication_live import live
            m=live(case)
        else:
            m=logical(case)
        assert m["audit_pass"] and (m.get("hang") or m["completed"]==PRESETS[case.size][2])
        row=dict(**asdict(case), **m, status="ok")
    except Exception:
        row=dict(**asdict(case),status="error",error=traceback.format_exc())
    row["seconds"]=time.monotonic()-start
    return json.dumps(case.key()),case.exp,json.dumps(row,allow_nan=False)

def pending(db, stage):
    complete={r[0] for r in db.execute("select id from episodes where json_extract(row,'$.status')='ok'")}
    allowed={"logical":lambda c:c.exp.startswith(("exp1","exp2","exp3","exp5")),
             "wireless":lambda c:c.exp.startswith(("exp4","exp7")), "live":lambda c:c.exp=="exp6_live_clock"}
    return [c for c in design() if allowed[stage](c) and json.dumps(c.key()) not in complete]

def save_rows(db, rows):
    for i,record in enumerate(rows,1):
        store_row(db,record)
        if i%25==0:
            db.commit()
        if i%500==0:
            print(record[1],i,flush=True)
    db.commit()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("preflight","logical","wireless","live","runtime","analysis"))
    parser.add_argument("--workers",type=int,choices=(6,8),default=8)
    args=parser.parse_args()
    initialize()
    if args.stage=="preflight":
        preflight()
        return
    if args.stage=="runtime":
        from .publication_runtime import run
        run()
        return
    if args.stage=="analysis":
        from .publication_analysis import analyze
        analyze()
        return
    lock=(OUT/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.stage=="live":
        from .publication_live import run_all
        run_all()
        return
    with db_open() as db:
        todo=pending(db,args.stage)
        # Recheck load at chunk boundaries. The first six workers are always available.
        for offset in range(0,len(todo),240):
            batch=todo[offset:offset+240]
            cap=min(args.workers,6 if os.getloadavg()[0]>35 else 8)
            print(args.stage,offset,len(todo),"workers",cap,"load",os.getloadavg(),flush=True)
            with mp.get_context("fork").Pool(cap,initializer=initialize) as pool:
                save_rows(db,pool.imap_unordered(evaluate,batch,chunksize=1))
    lock.close()

if __name__=="__main__":
    main()
