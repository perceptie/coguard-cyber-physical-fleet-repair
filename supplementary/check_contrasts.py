"""Rebuild all reported matched contrasts using CSVs and NumPy only.

Run python3 supplementary/check_contrasts.py in the release. No neural inference,
GPU access or writes to the dataset. The JSON supplies the list of endpoints
and their strata. The estimates, tests and intervals are recomputed here.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, groupby
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
LARGER = {
    "urgent_on_time_rate",
    "commit_rate",
    "wave_commit_fraction",
    "recovery_fraction",
    "pending_fraction",
    "urgent_fraction",
    "certified_bursts",
    "redirects",
    "slack_ms_p50",
    "slack_ms_p95",
    "slack_ms_p99",
    "slack_ms_max",
}
RATIO = {
    "urgent_fraction": ("urgent_included", "urgent"),
    "pending_fraction": ("included", "pending"),
    "wave_commit_fraction": ("commit_waves", "waves"),
    "recovery_fraction": ("recovered_waves", "failed_waves"),
}


def read(stem):
    with (DATA / (stem + ".csv")).open(newline="") as fh:
        return list(csv.DictReader(fh))


def number(s):
    if s in (None, ""):
        return None
    if s in ("True", "False"):
        return float(s == "True")
    n = float(s)
    assert math.isfinite(n)
    return n


def value(row, metric):
    if metric in RATIO:
        first, second = RATIO[metric]
        denom = number(row[second])
        v = number(row[first]) / denom if denom else None
        if metric in row:
            assert number(row[metric]) == v
        return v
    return number(row[metric])


def profiles(rows):
    fields = ["size", "method", "device", "seed", "topology", "zones"]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    for key, group in groups.items():
        assert len(group) == len({r["rep"] for r in group}) == 5
        result = dict(zip(fields, key))
        for k in (
            "feature_extract_ms",
            "h2d_transfer_ms",
            "hgat_encode_ms",
            "decode_ms",
            "reconcile_ms",
            "total_ms",
            "peak_rss_mb",
            "peak_gpu_allocated_mb",
        ):
            v = np.array([number(r[k]) for r in group])
            result[k + "_mean"] = v.mean()
            result[k + "_max"] = v.max()
            for p, q in zip((50, 95, 99), np.percentile(v, [50, 95, 99])):
                result[f"{k}_p{p}"] = q
            if k == "total_ms":
                for budget in (25, 50, 100, 150):
                    result[f"miss_{budget}ms_pct"] = 100 * int(sum(v > budget)) / len(v)
        yield result


def validate_dse(rows):
    lookup = {}
    for r in profiles(read("exp5e_zone_profile_repetitions")):
        key = r["seed"], r["topology"], r["zones"], r["device"]
        assert key not in lookup
        lookup[key] = r
    density = defaultdict(dict)
    for r in rows:
        if r["arm"] == "density":
            key = r["seed"], r["topology"], r["target_rho"]
            assert r["method"] not in density[key]
            density[key][r["method"]] = r
        else:
            assert r["arm"] == "granularity"
            for dev, prefix in [("cpu", "cpu_"), ("cuda:0", "gpu0_")]:
                p = lookup.pop((r["seed"], r["topology"], r["zones"], dev))
                for name in r:
                    if name.startswith(prefix):
                        assert number(r[name]) == p[name[len(prefix) :]]
    assert not lookup
    for pair in density.values():
        g, a = pair["coguard2_zone_g"], pair["atc_resident_rec"]
        assert set(pair) == {"atc_resident_rec", "coguard2_zone_g", "greedy_rec"}
        ratio = number(g["WT"]) / number(a["WT"])
        for row in pair.values():
            assert ratio == number(row["zone_atc_wt_ratio"])


def add_training_means(rows, axes, metrics):
    grouped = defaultdict(list)
    for r in rows:
        if r["method"].startswith("rl_seed"):
            grouped[tuple(r[k] for k in (*axes, "seed")) + (r["method"][-1],)].append(r)
    for key, sample in grouped.items():
        assert len(sample) == 3
        row = dict(sample[0], method="rl_mean3_" + key[-1])
        for m in metrics:
            vals = [value(r, m) for r in sample]
            row[m] = None if None in vals else float(np.mean(vals))
        rows.append(row)


def levels(rows, contrast):
    """Identify the two interventions on each fixed instance."""
    names = {
        "methods": "{method}",
        "methods at fixed density": "{method}",
        "methods at fixed clock": "{method}",
        "phase map c": "c={c}",
        "phase map w_wait": "w_wait={w_wait}",
        "i.i.d. loss probabilities": "p={drop}",
        "skew levels": "epsilon={skew}",
        "burst levels": "p={drop},L={burst_length}",
        "matched density levels": "rho={target_rho}",
        "zone counts": "Z={zones}",
        "algorithm and device": "{method}@{device}",
        "scale at fixed algorithm and device": "{size}",
        "clock periods": "{clock} ms/unit",
    }
    arms = {
        "skew levels": "skew",
        "burst levels": "burst",
        "matched density levels": "density",
        "methods at fixed density": "density",
        "zone counts": "granularity",
    }
    for r in rows:
        if contrast in arms and r["arm"] != arms[contrast]:
            continue
        if contrast == "matched density levels" and r["method"] != "coguard2_zone_g":
            continue
        r["policy"] = r["method"]
        if "device" in r:
            r["system"] = r["method"] + "@" + r["device"]
        yield names[contrast].format(**r), r


@lru_cache(maxsize=4096)
def tail(weights, cutoff):
    # Coefficient of z^i counts the sign choices with positive rank sum i.
    # Only the lower tail is needed. Ranks below are twice the midranks.
    coeff = np.zeros(cutoff + 1, dtype=np.int64)
    coeff[0] = 1
    for w in weights:
        if w <= cutoff:
            coeff[w:] += coeff[:-w]
    return min(1.0, 2 * int(coeff.sum()) / 2 ** len(weights))


def pratt(delta):
    ranks = {}
    start = 1
    for x, n in sorted(Counter(abs(v) for v in delta).items()):
        ranks[x] = 2 * start + n - 1
        start += n
    pos = [ranks[x] for x in delta if x > 0]
    neg = [ranks[-x] for x in delta if x < 0]
    assert len(pos) + len(neg) < 63
    return tail(tuple(sorted(pos + neg)), min(sum(pos), sum(neg)))


def close(x, y):
    # Allow only roundoff in reductions over the same finite double inputs.
    return math.isclose(x, y, rel_tol=3e-13, abs_tol=1e-11)


def estimate(test, pairs, pending):
    complete = [(key[0], a, b) for key, a, b in pairs if a is not None and b is not None]
    assert len(pairs) == test["matched_instances"]
    assert len(complete) == test["finite_instances"]
    blocks = []
    for _, block in groupby(complete, key=lambda t: t[0]):
        vals = [(a, b) for seed, a, b in block]
        blocks.append(vals[0] if len(vals) == 1 else np.mean(vals, axis=0))
    n = len(blocks)
    assert n == test["seed_blocks"]
    if not n:
        assert all(
            test[k] is None
            for k in (
                "paired_difference",
                "p_pratt",
                "holm_p",
                "holm_family_size",
                "wins_ties_losses",
                "cliffs_delta",
                "bootstrap95",
            )
        )
        return
    a, b = np.asarray(blocks).T
    diff = a - b
    assert close(a.mean(), test["lhs_mean"]) and close(b.mean(), test["rhs_mean"])
    assert close(diff.mean(), test["paired_difference"])
    assert close(np.sign(a[:, None] - b).mean(), test["cliffs_delta"])
    sign = diff if test["metric"] in LARGER else -diff
    assert [int((sign > 0).sum()), int((sign == 0).sum()), int((sign < 0).sum())] == test[
        "wins_ties_losses"
    ]
    p = pratt(diff.tolist())
    assert test["p_pratt"] == p, (p, test["p_pratt"])
    pending[n].append((diff, test))


def check_intervals(pending):
    for n, items in sorted(pending.items()):
        draws = np.random.default_rng(20261210).integers(0, n, (10000, n))
        weights = np.stack([np.bincount(ids, minlength=n) for ids in draws]) / n
        for start in range(0, len(items), 128):
            batch = items[start : start + 128]
            matrix = np.stack([delta for delta, _ in batch], axis=1)
            intervals = np.percentile(weights @ matrix, [2.5, 97.5], axis=0).T
            for (_, test), interval in zip(batch, intervals):
                a, b = test["bootstrap95"]
                assert close(a, interval[0]) and close(b, interval[1]), (test, interval)


def check_group(exp, contrast, group, pending):
    axes = tuple(next(t["scope"] for t in group if isinstance(t["scope"], dict)))
    metrics = sorted({t["metric"] for t in group})
    rows = read(exp + "_episodes")
    if exp == "exp5d_hw_profile":
        rows = list(profiles(rows))
    if exp == "exp5e_zone_dse":
        validate_dse(rows)
    if exp == "exp3_multiseed":
        add_training_means(rows, axes, metrics)

    # Restore typed numeric axes. Lexicographic clock order (12 before 2)
    # changes the order of floating additions inside pooled seed blocks.
    numeric_axes = {"c", "w_wait", "drop", "clock", "target_rho", "burst_length", "skew"}

    def cell_of(row):
        return tuple(float(row[k]) if k in numeric_axes else row[k] for k in axes)

    scopes = defaultdict(lambda: defaultdict(dict))
    for method, row in levels(rows, contrast):
        cell = cell_of(row)
        key = int(row["seed"]), cell
        for scope in (cell, "pooled"):
            panel = scopes[scope][method]
            assert key not in panel
            panel[key] = row

    remaining = {
        (scope, first, second, metric)
        for scope, panel in scopes.items()
        for first, second in combinations(sorted(panel), 2)
        if panel[first].keys() & panel[second].keys()
        for metric in metrics
    }
    for t in group:
        scope = t["scope"]
        if isinstance(scope, dict):
            assert set(scope) == set(axes)
            scope = cell_of(scope)
        first, second, m = t["lhs"], t["rhs"], t["metric"]
        remaining.remove((scope, first, second, m))
        a, b = scopes[scope][first], scopes[scope][second]
        pairs = [(k, value(a[k], m), value(b[k], m)) for k in sorted(a.keys() & b.keys())]
        try:
            estimate(t, pairs, pending)
        except AssertionError:
            print("Mismatch:", t)
            raise
    assert not remaining, next(iter(remaining), None)
    print(f"{exp} / {contrast}: {len(group)} records checked", flush=True)


def run():
    if not __debug__:
        raise RuntimeError("Assertions are required. Run Python without -O.")
    with gzip.open(DATA / "statistical_tests.json.gz") as f:
        report = json.load(f)
    assert (report["resamples"], report["seed"], report["confidence"]) == (10000, 20261210, 0.95)
    groups, families, pending = (defaultdict(list) for _ in range(3))
    for t in report["comparisons"]:
        groups[t["experiment"], t["contrast"]].append(t)
        if t["p_pratt"] is not None:
            families[t["experiment"], t["metric"]].append(t)
    assert (len(groups), len(report["comparisons"]), len(families)) == (23, 75536, 150)
    for (exp, contrast), group in groups.items():
        check_group(exp, contrast, group, pending)
    for tests in families.values():
        cap = 0.0
        for i, t in enumerate(sorted(tests, key=lambda t: t["p_pratt"])):
            cap = max(cap, min(1.0, (len(tests) - i) * t["p_pratt"]))
            assert t["holm_family_size"] == len(tests) and t["holm_p"] == cap
    n = sum(map(len, pending.values()))
    assert n == sum(map(len, families.values())) == 69972
    print(f"Holm adjustments verified for {n} tests in {len(families)} families.", flush=True)
    check_intervals(pending)
    print(f"Rebuilt {n} seed-block 95% intervals and verified 5,564 empty comparisons.")


if __name__ == "__main__":
    run()
