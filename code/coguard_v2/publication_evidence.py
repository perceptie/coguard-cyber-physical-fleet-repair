"""Validate held-out CSV keys and seal or verify a complete publication directory."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

EXPECTED={
    "exp1_main":7300,"exp1b_strict":600,"exp2_phase_map":9000,"exp3_ablation":1400,
    "exp3_multiseed":1400,"exp4_wireless_lease":1440,"exp5_mega_scaling":1230,
    "exp5_unseen_topo":1080,"exp5_lognormal":540,"exp5_runtime":1590,
    "exp6_live_clock":1200,"exp7_coupled_narrow_aisle":480,
}
FIRST={"exp1_main":30000,"exp1b_strict":30000,"exp2_phase_map":31000,"exp3_ablation":32000,
       "exp3_multiseed":32000,"exp4_wireless_lease":33000,"exp5_mega_scaling":34000,
       "exp5_unseen_topo":34100,"exp5_lognormal":34200,"exp5_runtime":34300,
       "exp6_live_clock":35000,"exp7_coupled_narrow_aisle":36000}
TASKS={"small":24,"medium":60,"large":120,"xl":240,"xxl":400,"mega250":1000,"mega500":2000,"mega1000":4000}

def digest(file):
    h=hashlib.sha256()
    with file.open("rb") as source:
        for chunk in iter(lambda:source.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def store(file, obj):
    tmp=file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(file)

def check_csvs(root):
    counts={}
    for exp,expected in EXPECTED.items():
        cases=defaultdict(list)
        records=0
        with (root/f"{exp}_episodes.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                seed=int(row["seed"])
                assert 30000<=seed<=39999
                if exp=="exp5_runtime":
                    assert row["status"] in ("ok","oom")
                    # Different seeds intentionally have alternating topologies in the runtime panel.
                    cell=(row["size"],row["method"],row["device"],row["rep"])
                    assert row["topology"]==("balanced","hub")[seed%2]
                else:
                    assert row["status"]=="ok"
                    cell=tuple(row[k] for k in ("size","topology","disturbance","tail","drop","clock","c","w_wait","method"))
                    assert int(row["completed"])==TASKS[row["size"]] or (row.get("hang")=="True" and row["method"].startswith("naive"))
                cases[cell].append(seed)
                records+=1
        assert records==expected, (exp,records,expected)
        for cell,ids in cases.items():
            size=cell[0]
            if exp=="exp5_mega_scaling":
                n={"xl":20,"xxl":20,"mega250":15,"mega500":15,"mega1000":10}[size]
            elif exp=="exp5_runtime":
                n=6 if size=="mega1000" else 10
            else:
                n=50 if exp.startswith(("exp1","exp3")) else 20 if exp.startswith("exp7") else 30
            assert sorted(ids)==list(range(FIRST[exp],FIRST[exp]+n)), (exp,cell)
        counts[exp]={"records":records,"method_cells":len(cases)}
    return counts

def inputs(root,train):
    prov=json.loads((root/"run_provenance.json").read_text())
    assert all(digest(train/name)==h for name,h in prov["sha256"].items())
    assert prov["baseline_sha256"]==digest(train.parent/"hgat_repair_v1"/"hgat_repair_best.pt")
    history=json.loads((train/"history.json").read_text())
    raw={c for rs in history["runs"].values() for r in rs for c in r.get("cases",[])}
    selected={v["case"] for rs in history["runs"].values() for r in rs for v in r.get("panel",[])}
    teachers={int(p.stem) for p in (train/"teachers").glob("*.pkl")}
    dev=set()
    for f in (train/"dev").glob("*.json"):
        data=json.loads(f.read_text())
        dev.add(int(data["seed"]))
    assert teachers and raw and selected and all(10000<=s<=11999 for s in teachers|raw|selected)
    assert dev and all(20000<=s<=20999 or 25000<=s<=25999 for s in dev)
    scopes={"warm_teacher":teachers,"rl_training":raw,"rl_selection":selected,"development_and_mega_dev":dev}
    probe_root=train.parent/"v2_probes"
    for panel in ("p1","p2","p3","p4"):
        panel_ids=set()
        for path in (probe_root/panel).rglob("*.json"):
            panel_ids.update(map(int,re.findall(r"(?<![0-9])[23][0-9]{4}(?![0-9])",path.stem)))
        assert panel_ids and all(25000<=s<=25999 for s in panel_ids), (panel,sorted(panel_ids))
        scopes[panel+"_saved_filename_ids"]=panel_ids
    return {k:dict(unique=len(v),minimum=min(v),maximum=max(v)) for k,v in scopes.items()}

def seal(root,train):
    counts=check_csvs(root)
    splits=inputs(root,train)
    original=json.loads((root/"run_provenance.json").read_text())["sources"]
    src=train.parent.parent/"src"
    for name,h in original.items():
        if name=="coguard_v2/publication_suite.py":
            f=root/"source_versions/publication_suite_logical.py"
        else:
            f=(src if name.startswith("coguard/") else root/"runner")/name
        assert digest(f)==h,(name,"input source differs from logical-stage preflight")
    stage_sources={f.relative_to(root).as_posix():digest(f) for f in sorted((root/"runner/coguard_v2").glob("publication_*.py"))}
    references=["coguard_v2/unbounded_baseline.py"]
    store(root/"benchmark_source_versions.json",dict(initial="run_provenance.json",
          logical_runner="source_versions/publication_suite_logical.py",
          wireless_episode_module="source_versions/publication_wireless_episodes.py",
          later_stages=stage_sources,external_protocol_source_sha256={name:digest(src/name) for name in references},
          change="Later suite runner preserves error attempts and can resume them. The logical controller, generator and grid match their preflight digests."))
    curve=json.loads((root/"exp2_rl_curves.json").read_text())
    assert {(r["seed"],r["epoch"]) for r in curve["rows"]}=={(s,e) for s in (42,102,202) for e in range(23)}
    assert all(r["sample_WT"] is None for r in curve["rows"] if not r["epoch"])
    tests=json.loads((root/"statistical_tests.json").read_text())
    assert tests["resamples"]==10000 and tests["seed"]==20261201
    assert {r["experiment"] for r in tests["comparisons"]}==set(EXPECTED)
    assert all(0.<=r["p_pratt"]<=r["holm_p"]<=1. for r in tests["comparisons"] if r["p_pratt"] is not None)
    assert all(sum(r["wins_ties_losses"])==r["seed_blocks"] for r in tests["comparisons"] if r["seed_blocks"])
    select=json.loads((root/"fig8_case_study/selection.json").read_text())
    traces=list((root/"fig8_case_study").glob("medium_*.json"))
    assert len(traces)==5*sum(v["selected"] is not None for v in select.values())
    for file in traces:
        d=json.loads(file.read_text())
        assert len(d["trajectories"])==16 and len(d["redirect_base_horizon"])==d["metrics"]["redirects"]
        assert all(len(tr["cells_by_tick"])==len(d["trajectories"][0]["cells_by_tick"]) for tr in d["trajectories"])
    store(root/"archive_validation.json",dict(csv=counts,verified_splits=splits,case_traces=len(traces),
         frozen_weights_match=True,paired_comparisons=len(tests["comparisons"]),rl_epochs=69))
    files=paths(root)
    (root/"manifest.sha256").write_text("".join(f"{digest(root/p)}  {p}\n" for p in files))

def paths(root):
    all_files=list(root.rglob("*"))
    assert not any(p.is_symlink() for p in all_files), "archive contains a symbolic link"
    return sorted(p.relative_to(root).as_posix() for p in all_files if p.is_file() and p!=root/"manifest.sha256")

def verify(root):
    expected={p:h for h,p in (line.split("  ",1) for line in (root/"manifest.sha256").read_text().splitlines())}
    observed=paths(root)
    assert set(expected)==set(observed), (sorted(set(expected)-set(observed)),sorted(set(observed)-set(expected)))
    for name in observed:
        assert digest(root/name)==expected[name],name
    print(f"Verified {len(expected)} files; manifest SHA-256 {digest(root/'manifest.sha256')}",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--seal",type=Path,metavar="FROZEN_TRAINING_DIRECTORY")
    args=ap.parse_args()
    if args.seal:
        seal(args.root,args.seal)
    verify(args.root)
