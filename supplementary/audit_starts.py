"""Post hoc trace audit of 3A. Inspect completed traces without changing execution.
Run from the release root with Python 3.12. All six checkpoint hashes are checked.
Only elapsed host timing fields are excluded from the archived episode comparison.
"""

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
METHODS = ("always_guard", "coguard2_g")
TIMES = {"seconds", "mean_decision_ms", "decision_ms"}


def classify(events):
    """Use event order even at a time tie. Group by the FIRST edited start."""
    started = set()
    tx = None
    for e in events:
        k = e["event"]
        if k == "START":
            assert e["task"] not in started
            started.add(e["task"])
        elif k == "OBSERVE":
            assert tx is None and e["reconcile"]
            tx = e
            changes = {
                i for i, pair in enumerate(zip(tx["old"], tx["candidate"])) if pair[0] != pair[1]
            }
            assert changes and changes == set(tx["changes"]) and not changes & started
            installed = prepared = None
        elif k == "INSTALL":
            assert e["id"] == tx["id"] and installed is None
            installed = changes & started
        elif k == "PREPARE":
            assert e["id"] == tx["id"] and installed is not None and prepared is None
            prepared = changes & started
            proposal = e["proposed"] if e["positive"] else None
        elif k in ("COMMIT", "ABORT"):
            assert tx["id"] == e["id"] and installed <= prepared
            outcome = "abort"
            retained = 0
            if k == "COMMIT":
                assert prepared == changes & started
                expected = tuple(
                    tx["old"][i] if i in started else row for i, row in enumerate(tx["candidate"])
                )
                assert e["plan"] == proposal == expected and expected != tx["old"]
                retained = len(changes - prepared)
                outcome = "pre_install" if installed else "pre_prepare" if prepared else "intact"
            team_changes = sum(tx["old"][i].team != tx["candidate"][i].team for i in prepared)
            yield {
                "wave": tx["wave"],
                "retry": tx["retry"],
                "edits": len(changes),
                "started_at_install": len(installed),
                "started_at_prepare": len(prepared),
                "team_changes": team_changes,
                "retained": retained,
                "outcome": outcome,
            }
            tx = None
    assert tx is None


def identity(row):
    return tuple(str(row[x]) for x in ("method", "size", "topology", "seed"))


def strict_at_cut(executor):
    """Evaluate the additional all-pending predicate on a read-only snapshot.

    Recompute the original gain check from scratch without the cached forecast.
    A positive result never changes the simulated controller or its retries.
    """
    from coguard.forecast import forecast
    from coguard.instances import EPS, valid_plan

    snap, tx = executor.snapshot(), executor.tx
    assert tx["reconcile"] and tx["timing"].ms_per_unit is None
    if snap.epoch != tx["epoch"] or snap.plan != tx["old"]:
        return False
    proposed = tx["candidate"]
    if proposed == snap.plan or not valid_plan(executor.p, proposed):
        return False
    if any(s is not None and a != b for s, a, b in zip(snap.starts, snap.plan, proposed)):
        return False
    old = forecast(executor.p, snap, snap.plan).wt
    new = forecast(executor.p, snap, proposed).wt
    return new - old <= EPS


def replay():
    from coguard.simulator import Floor
    from coguard_v2 import publication_core as core
    from coguard_v2.jsa_suite import core_cases, environment, episode

    environment()
    with (ROOT / "data/exp3_ablation_episodes.csv").open(newline="") as f:
        ref = {}
        for row in csv.DictReader(f):
            if row["method"] in METHODS:
                assert identity(row) not in ref
                ref[identity(row)] = row
    assert len(ref) == 400
    simulate = core.simulate
    original_check = Floor.validate
    strict_commits = Counter()
    validations = Counter()

    def checked(executor):
        tx = executor.tx
        key = (tx["wave"], tx["retry"])
        strict = strict_at_cut(executor)
        rows, accepted = original_check(executor)
        if strict:
            assert accepted and rows == tx["candidate"]
        checks[key].append((strict, accepted))
        return rows, accepted

    def capture(*args, **kwargs):
        result = simulate(*args, **kwargs)
        attempts.extend(classify(result.events))
        return result

    rows = []
    with patch.object(core, "simulate", capture), patch.object(Floor, "validate", checked):
        for case in core_cases():
            if case.exp != "exp3_ablation" or case.method not in METHODS:
                continue
            attempts = []
            checks = defaultdict(list)
            actual = json.loads(episode(case)[2])
            key = identity(actual)
            reference = ref.pop(key)
            assert actual.keys() == reference.keys()
            for field in actual.keys() - TIMES:
                value = actual[field]
                s = reference[field]
                same = (
                    json.loads(s) == value
                    if isinstance(value, (list, dict))
                    else s == ("" if value is None else str(value))
                )
                if not same:
                    raise ValueError((key, field, value, s))
            for attempt in attempts:
                cuts = checks.pop((attempt["wave"], attempt["retry"]))
                # A negative prepare terminates the attempt before the commit cut.
                assert len(cuts) == 1 + int(cuts[0][1])
                recon = len(cuts) == 2 and all(row[1] for row in cuts)
                strict = len(cuts) == 2 and all(row[0] for row in cuts)
                assert recon == (attempt["outcome"] != "abort")
                assert strict == (attempt["outcome"] == "intact")
                strict_commits[case.method] += int(strict)
                validations[case.method] += len(cuts)
            assert not checks
            assert len(attempts) == actual["commits"] + actual["aborts"]
            assert sum(a["outcome"] == "abort" for a in attempts) == actual["aborts"]
            rows.extend(
                dict(method=key[0], size=key[1], topology=key[2], seed=key[3], **a)
                for a in attempts
            )
    assert not ref
    assert strict_commits == {"always_guard": 191, "coguard2_g": 100}
    print("Validation cuts:", dict(validations))
    print("Strict admissions with the same gain test:", dict(strict_commits))
    rows.sort(key=lambda a: (*identity(a), a["wave"], a["retry"]))
    for method in METHODS:
        sample = [a for a in rows if a["method"] == method]
        print(method, len(sample), dict(Counter(a["outcome"] for a in sample)))
    return rows


def main():
    if not __debug__:
        sys.exit("Use an interpreter without -O.")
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
        data = replay()
        path = Path(scratch) / "start_audit.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        if len(sys.argv) == 2:
            with Path(sys.argv[1]).open("xb") as out:
                out.write(path.read_bytes())
        else:
            if path.read_bytes() != (ROOT / "supplementary/start_audit.csv").read_bytes():
                raise ValueError("Trace classification differs from the released table.")
            print("400 episodes match all non-timing fields. Attempt ledger reproduced.")


if __name__ == "__main__":
    main()
