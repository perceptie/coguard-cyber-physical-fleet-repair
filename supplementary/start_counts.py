"""Cross-check the post hoc attempt ledger with the corresponding 3A episodes."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def identity(r):
    return r["method"], r["size"], r["topology"], int(r["seed"])


def start_counts(ledger=ROOT / "supplementary/start_audit.csv", data=ROOT / "data"):
    methods = ("always_guard", "coguard2_g")
    groups = defaultdict(Counter)
    totals = {m: Counter() for m in methods}
    seen = set()
    with ledger.open(newline="") as f:
        for row in csv.DictReader(f):
            key = identity(row)
            attempt = (*key, int(row["wave"]), int(row["retry"]))
            assert attempt not in seen
            seen.add(attempt)
            counts = totals[key[0]]
            counts["attempts"] += 1
            a, b, c, n, t = (
                int(row[k])
                for k in (
                    "started_at_install",
                    "started_at_prepare",
                    "retained",
                    "edits",
                    "team_changes",
                )
            )
            assert 0 <= a <= b <= n and 0 <= t <= b and n > 0
            if row["outcome"] == "abort":
                assert c == 0
                groups[key]["aborts"] += 1
                counts["aborts"] += 1
                continue
            assert 0 < c == n - b
            label = "pre_install" if a else ("pre_prepare" if b else "intact")
            assert row["outcome"] == label
            groups[key]["commits"] += 1
            counts.update([label, "commits"])
            if b:
                counts["restored"] += 1
                counts["with_team"] += int(t > 0)
                counts["started_rows"] += b
                counts["team_rows"] += t
                counts["survivors"] += c
    with (data / "exp3_ablation_episodes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] not in totals:
                continue
            key = identity(row)
            actual = groups.pop(key)
            assert all(int(row[k]) == actual[k] for k in ("commits", "aborts"))
            assert actual["commits"] / sum(actual.values()) == float(row["commit_rate"])
            totals[row["method"]]["episodes"] += 1
    assert not groups and all(q["episodes"] == 200 for q in totals.values())
    return {m: dict(q) for m, q in totals.items()}


def hub_example(data=ROOT / "data"):
    folder = data / "case_study"
    selection = json.loads((folder / "selection.json").read_text())
    seed = selection["hub"]["selected"]
    trace = json.loads((folder / f"medium_hub_{seed}_coguard2_full.json").read_text())
    events = trace["events"]

    def first(name, **key):
        return next(
            e for e in events if e["event"] == name and all(e[k] == v for k, v in key.items())
        )

    obs, received, lock, prep, commit = (
        first("OBSERVE"),
        first("INSTALL"),
        first("LOCK", category="selected"),
        first("PREPARED"),
        first("COMMIT"),
    )
    assert {e["id"] for e in (obs, received, lock, prep, commit)} == {1}
    assert obs["t"] < received["t"] < lock["t"] < prep["t"] < commit["t"]
    assert prep["rows"] == commit["plan"]
    assert lock["r"] == 16 and first("START", task=30)["station"] == 0
    prefix = events[events.index(obs) : events.index(prep)]
    hits = {e["task"] for e in prefix if e["event"] == "START" and e["task"] in obs["changes"]}
    assert hits == {30, 44, 57}
    old, proposed, final = obs["old"], obs["candidate"], commit["plan"]
    assert len(old) == len(proposed) == len(final)
    assert all(
        f == (a if i in hits else p) for i, (a, p, f) in enumerate(zip(old, proposed, final))
    )
    assert old[21]["team"] == [13, 8] and final[21]["team"] == [7, 14]
    assert (old[30]["priority"], proposed[30]["priority"], final[30]["priority"]) == (8, 9, 8)
    assert [a["robot"] for a in trace["redirect_base_horizon"] if a["new_task"] == 21] == [7, 14]
    return {
        "seed": seed,
        "observe": obs["t"],
        "receive": received["t"],
        "guard": lock["t"],
        "prepare": prep["t"],
        "commit": commit["t"],
        "start": first("START", task=30)["t"],
        "restored": len(hits),
        "edits": sum(a != b for a, b in zip(old, proposed)),
        "kept": sum(a != b for a, b in zip(old, final)),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    print(json.dumps(start_counts(), sort_keys=True))
    print(json.dumps(hub_example(), sort_keys=True))
