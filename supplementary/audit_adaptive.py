"""CPU replay of the adaptive lease cohorts in experiments 4A, 4B and 7.

From the repository root, build the C++17 kernel, then run
python3 supplementary/audit_adaptive.py. Only the original admission actions
reach the simulator. The optional cover completion runs on the same inputs
to check for changes to the deterministic decision.
"""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
COHORTS = {
    "exp4_wireless_lease": {"coguard2_lease_adapt", "coguard2_lease_opt"},
    "exp4b_burst_skew": {"coguard2_lease_adapt", "coguard2_lease_opt"},
    "exp7_coupled_narrow_aisle": {"coguard2_full", "coguard2_no_redirect"},
}


def case_key(row):
    return (row["exp"], row["size"], row["topology"], int(row["seed"]),
            row["method"], float(row["drop"]), row.get("arm"), float(row["skew"]) if "skew" in row else None)


def reference_rows():
    refs = {}
    for exp, methods in COHORTS.items():
        with (ROOT / "data" / f"{exp}_episodes.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] in methods:
                    key = case_key(row)
                    assert key not in refs
                    refs[key] = row
    return refs


def validate_episode(actual, reference):
    """Check every CSV field except elapsed host runtime."""
    assert actual.keys() == reference.keys()
    for key, value in actual.items():
        if key == "seconds":
            continue
        expected = reference[key]
        if isinstance(value, (dict, list)):
            match = json.loads(expected) == value
        else:
            match = expected == ("" if value is None else str(value))
        if not match:
            raise ValueError(f"Replay differs at {case_key(actual)}, field {key}")


def replay():
    from checked_cover import checked_cover, uncovered
    from coguard_v2 import hgat_v2
    from coguard_v2.jsa_design import extension_cases
    from coguard_v2.jsa_suite import environment, core_cases, episode

    environment()
    refs = reference_rows()
    original_admit = hgat_v2.admit
    original_cover = hgat_v2.fixed_cover
    groups = defaultdict(Counter)
    failures = []

    def audit_admission(*args, **kwargs):
        assert kwargs["lease"] == "adaptive" and args[6] is None  # Deterministic policy.
        observations = []

        def observe(p, snap, tm, graph, changed, scores, all_changes=False, lease=None, pd=0.):
            assert lease == "adaptive" and not all_changes and tm.ms_per_unit is None
            inputs = p, snap, tm, graph, changed
            guards = original_cover(*inputs, scores, lease=lease, pd=pd)
            missing = uncovered(*inputs, guards, pd)
            fixed = checked_cover(*inputs, scores, guards, pd)
            assert set(guards) <= set(fixed) and not uncovered(*inputs, fixed, pd)
            observations.append((snap.now, pd, guards, missing, fixed))
            return guards

        with patch.object(hgat_v2, "fixed_cover", observe):
            action, gate = original_admit(*args, **kwargs)
        mode = int(gate[2])
        counts[f"mode_{mode}"] += 1
        counts["cover_calls"] += len(observations)
        if observations:
            assert len(observations) == 1
            at, pd, guards, missing, fixed = observations[0]
            if missing:
                counts["incomplete"] += 1
                counts["missed_rows"] += len(missing)
                counts["incomplete_selected"] += int(mode == 2)
                with patch.object(hgat_v2, "fixed_cover", return_value=fixed):
                    other_action, other_gate = original_admit(*args, **kwargs)
                changed = mode != int(other_gate[2]) or action != other_action
                counts["changed_actions"] += int(changed)
                failures.append(dict(case=key, at=at, estimate=pd, guards=list(map(int, guards)),
                                     missed=missing, completed=list(map(int, fixed)), mode=mode,
                                     action_changed=changed))
            else:
                assert set(fixed) == set(guards)
        return action, gate

    with patch.object(hgat_v2, "admit", audit_admission):
        for cases in (core_cases(), extension_cases()):
            for case in cases:
                if case.method not in COHORTS.get(case.exp, ()):
                    continue
                key = case_key(asdict(case))
                counts = groups[(case.exp, getattr(case, "arm", ""), case.method)]
                actual = json.loads(episode(case)[2])
                validate_episode(actual, refs.pop(key))
                counts["episodes"] += 1
                for admission in actual["admissions"]:
                    counts["admissions"] += 1
                    counts[f"issued_k{admission['k']}"] += 1

    assert not refs
    total = Counter(mode_0=0, mode_1=0, mode_2=0, incomplete=0, missed_rows=0,
                    incomplete_selected=0, changed_actions=0)
    for group, counts in sorted(groups.items()):
        total.update(counts)
        print(" ".join(filter(None, group)), json.dumps(counts, sort_keys=True))
    print("All cohorts", json.dumps(total, sort_keys=True))
    print("Incomplete candidates", json.dumps(failures, indent=2))
    assert total["episodes"] == 1240
    assert total["cover_calls"] == total["admissions"] == 5700
    assert sum(total[f"mode_{i}"] for i in range(3)) == total["admissions"]
    assert not total["incomplete_selected"] and not total["changed_actions"]


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable replay checks.")
    with TemporaryDirectory() as scratch:
        os.environ.update(COGUARD_TRAINING=str(ROOT / "checkpoints"), COGUARD_OUTPUT=scratch,
                          CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
                          OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          NUMEXPR_NUM_THREADS="1")
        replay()
