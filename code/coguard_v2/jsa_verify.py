"""Verify every sealed archive byte using only the Python standard library."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
        return digest.hexdigest()


def verify(root, exact=True):
    manifest = root/"manifest.sha256"
    names = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ",1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or name in names:
            raise ValueError(f"invalid manifest entry {name}")
        actual = sha256(root/rel)
        if digest != actual:
            raise ValueError(f"SHA-256 mismatch in {name}: {actual}")
        names.add(name)
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != manifest}
    if exact and names != present:
        raise ValueError(f"archive membership mismatch: {sorted(names ^ present)}")
    return len(names), sha256(manifest)


def historical(current, previous):
    axes = ("size","topology","seed","method","disturbance","c","w_wait","drop","clock","tail")
    metrics = ("WT","WT_censored_lower","urgent_on_time_rate","RT_total","completed","commits","deadlock",
               "hang","fixed_obstacle","vertex","edge_swap","traffic_deadlocks","outage_lower_violations")
    def records(path):
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        keyed = {tuple(r[k] for k in axes):r for r in rows}
        assert len(keyed)==len(rows)
        return keyed
    cohorts, discrepancies = {}, []
    for source in sorted(previous.glob("*_episodes.csv")):
        if source.name.startswith(("exp5_runtime","exp6_live_clock")):
            continue
        old,new = records(source),records(current/source.name)
        assert old.keys()==new.keys()
        cohorts[source.stem]=len(old)
        for identity,r in old.items():
            s = new[identity]
            changed = {k:{"previous":r.get(k),"current":s.get(k)} for k in metrics if r.get(k)!=s.get(k)}
            if changed:
                discrepancies.append(dict(zip(axes,identity)) | dict(experiment=source.stem,changed=changed,
                    previous_budget_timeouts=r.get("budget_timeouts"),current_budget_timeouts=s.get("budget_timeouts")))
    return dict(previous_archive=previous.name,previous_manifest_sha256=sha256(previous/"manifest.sha256"),
                compared_metrics=metrics,cohorts=cohorts,episodes=sum(cohorts.values()),discrepancies=discrepancies)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--compare-core",type=Path)
    args = parser.parse_args()
    n, digest = verify(args.archive)
    if args.compare_core:
        verify(args.compare_core,exact=False)
        print(json.dumps(historical(args.archive,args.compare_core),indent=2))
    else:
        print(f"{n} files verified; manifest SHA-256 {digest}")
