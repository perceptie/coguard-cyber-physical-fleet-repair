"""Independent replay of physical occupancy, itineraries and transaction receipts."""
import math
from collections import Counter
from itertools import chain

from .forecast import forecast
from .formal import changed_rows
from .instances import URGENT_WEIGHT, EPS, Snapshot, valid_plan


class TraceViolation(ValueError):
    pass


def check(ok, msg):
    if not ok:
        raise TraceViolation(msg)


def close(a, b):
    return abs(a-b) <= 1.e-7


def _replay(public, events, initial, fork=False):
    n = len(public.robots)
    starts, finishes = list(initial.starts), list(initial.finishes)
    pos, legs = list(initial.positions), list(initial.legs)
    reserved, outages = set(initial.reservations), list(initial.unavailable_until)
    weights, deadlines = list(initial.weights), list(initial.deadlines)
    plan, epoch, prev = initial.plan, initial.epoch, initial.now
    occupied = {}
    for i, start in enumerate(starts):
        if start is not None and finishes[i] is None:
            occupied.update((r, i) for r in public.resources(i, plan[i]))
    held, spans, stages, last_decision = {}, [], {}, {}
    selected_attempts, modes, timings = [], Counter(), []
    commits = aborts = retries = 0
    live = None
    def snapshot():
        return Snapshot(t, epoch, plan, tuple(starts), tuple(finishes), tuple(pos), tuple(legs),
                        tuple(sorted(reserved)), tuple(outages), tuple(weights), tuple(deadlines))
    def verify():
        ob = tx["obs"]
        if ob["epoch"] != epoch or ob["old"] != plan:
            return plan, False
        if ob["reconcile"]:
            rows = tuple(prior if s is not None else proposed for s, prior, proposed
                         in zip(starts, plan, ob["candidate"]))
            snap = snapshot()
            ok = (rows != plan and valid_plan(public, rows) and
                  forecast(public, snap, rows).wt <= forecast(public, snap, plan).wt + EPS)
            return (rows if ok else plan), ok
        return ob["candidate"], all(starts[i] is None for i in tx["changes"])
    for e in events:
        t, k = e["t"], e["event"]
        check(math.isfinite(t) and t >= prev-EPS, "nonmonotone clock")
        prev = t
        if k == "WAVE":
            for i in e["urgent"]:
                if starts[i] is None:
                    weights[i] = URGENT_WEIGHT
                    deadlines[i] = min(deadlines[i], t+e["due_after"])
            for r, duration in e["outages"]:
                outages[r] = max(outages[r], t+duration)
        elif k == "DECISION":
            j = e["wave"]
            check(e["retry"] == last_decision.get(j, -1)+1, "invalid retry sequence")
            if e["retry"]:
                prior = last_decision[j]
                check(any(v.get("aborted") and v["obs"]["wave"] == j and v["obs"]["retry"] == prior
                          for v in stages.values()), "retry without prior abort")
            last_decision[j] = e["retry"]
            retries += bool(e["retry"])
            modes[e["mode"]] += 1
            timings.append(e["ms"])
        elif k == "DISPATCH":
            i = e["task"]
            check(starts[i] is None and i not in reserved and e["team"] == plan[i].team
                  and e["epoch"] == epoch, "invalid dispatch")
            edge = set(public.resources(i, plan[i]))
            other = set(chain.from_iterable(public.resources(j, plan[j]) for j in reserved))
            check(edge.isdisjoint(other) and all(starts[p] is not None for p in public.tasks[i].pred),
                  "conflicting staging reservation or unstarted predecessor")
            reserved.add(i)
        elif k == "DEPART":
            r, i = e["robot"], e["task"]
            check(i in reserved and r in plan[i].team and e["dest"] == public.tasks[i].station
                  and legs[r] is None and r not in occupied and pos[r] == e["origin"]
                  and t+EPS >= outages[r], "invalid departure")
            legs[r] = (e["dest"], t+public.travel(r, pos[r], e["dest"]))
        elif k == "ARRIVE":
            r = e["robot"]
            check(legs[r] is not None and legs[r][0] == e["dest"] and close(legs[r][1], t),
                  "travel time or destination mismatch")
            pos[r], legs[r] = e["dest"], None
        elif k == "START":
            i, s = e["task"], public.tasks[e["task"]].station
            edge = public.resources(i, plan[i])
            check(starts[i] is None and i in reserved and e["epoch"] == epoch
                  and e["team"] == plan[i].team and e["station"] == s, "invalid start row")
            check(all(finishes[p] is not None for p in public.tasks[i].pred), "precedence violation")
            check(all(r not in occupied for r in edge), "occupancy overlap")
            check(all(r not in edge for _, r in held), "guard bypass")
            check(all(legs[r] is None and pos[r] == s and outages[r] <= t+EPS for r in e["team"]),
                  "robot absent or unavailable at start")
            starts[i] = t
            reserved.remove(i)
            occupied.update((r, i) for r in edge)
        elif k == "FINISH":
            i = e["task"]
            check(starts[i] is not None and finishes[i] is None and t+EPS >= starts[i],
                  "orphan or duplicate finish")
            if public.tail == "bounded":
                check(public.alpha_min*public.tasks[i].nominal-EPS <= t-starts[i]
                      <= public.alpha_max*public.tasks[i].nominal+EPS, "duration outside public bounds")
            for r in public.resources(i, plan[i]):
                check(occupied.pop(r, None) == i, "invalid occupancy release")
            finishes[i] = t
        elif k == "OBSERVE":
            aid = e["id"]
            check(aid not in stages and live is None and (not held) and e["old"] == plan
                  and e["epoch"] == epoch and valid_plan(public, e["candidate"]), "invalid observation")
            changes = changed_rows(plan, e["candidate"])
            check(changes == e["changes"] and changes, "invalid candidate change set")
            tm = e["timing"]
            if not fork:
                check(last_decision.get(e["wave"]) == e["retry"] <= tm.max_retries,
                      "attempt without a legal fresh decision")
                delay = tm.c*public.median if tm.ms_per_unit is None else timings[-1]/tm.ms_per_unit
                check(close(e["inst"], t+delay) and close(e["prep"], tm.prep(public, e["inst"], len(e["guards"]))),
                      "incorrect installation or prepare time")
            live = aid
            stages[aid] = dict(obs=e, changes=changes, sel=set(), part=set())
        else:
            aid = e.get("id")
            check(aid in stages, "orphan protocol event")
            tx, ob = stages[aid], stages[aid]["obs"]
            tm = ob["timing"]
            check(aid == live or k == "RELEASE", "transaction is no longer active")
            if k == "INSTALL":
                check(close(t, ob["inst"]) and "install" not in tx, "invalid INSTALL")
                tx["install"] = t
                if ob["guards"] or ob["mode"] == "pause":
                    selected_attempts.append((snapshot(), tx["changes"], ob))
            elif k == "GUARD":
                cat, r = e["category"], e["resource"]
                check("install" in tx and (cat, r) not in held, "invalid guard activation")
                if cat == "selected":
                    check(not ob["suppress"], "suppressed guard activated")
                    if ob["mode"] == "pause":
                        check(close(t, ob["inst"]) and 0 <= r < n+len(public.stations), "bad global pause")
                    else:
                        check(r in ob["guards"], "unsolicited admission guard")
                        rank = ob["guards"].index(r)
                        check(close(t, ob["inst"]+tm.g*public.median*(1+rank/2)), "wrong ACQUIRE time")
                    tx["sel"].add(r)
                else:
                    check(cat == "participant" and tx.get("positive") and r in tx["union"]
                          and close(t, ob["prep"]), "invalid participant guard")
                    tx["part"].add(r)
                held[cat, r] = (aid, t)
            elif k == "PREPARE":
                check("install" in tx and "positive" not in tx and ob["mode"] != "atomic"
                      and close(t, ob["prep"]), "invalid PREPARE")
                required = set(range(n+len(public.stations))) if ob["mode"] == "pause" else set(ob["guards"])
                check(tx["sel"] == (set() if ob["suppress"] else required), "incomplete guard acquisition")
                rows, ok = verify()
                check(ok == e["positive"] and rows == e["proposed"], "incorrect PREPARE validation")
                tx["positive"] = ok
                tx["union"] = {r for i in changed_rows(plan, rows)
                               for row in (plan[i], rows[i]) for r in public.resources(i, row)} if ok else set()
            elif k == "ACK":
                check(tx.get("positive") and tx["part"] == tx["union"] and not tx.get("ack")
                      and close(t, ob["prep"]+tm.delta_phase), "invalid ACK")
                tx["ack"] = True
            elif k == "NEGATIVE_ACK":
                check(tx.get("positive") is False and not tx.get("nack")
                      and close(t, ob["prep"]+tm.delta_phase), "invalid NEGATIVE_ACK")
                tx["nack"] = True
            elif k in ("COMMIT", "ABORT"):
                check("install" in tx, "missing installation")
                if ob["mode"] == "atomic":
                    check(not held and close(t, ob["inst"]), "invalid atomic receipt")
                elif k == "ABORT" and e["stage"] == "prepare":
                    check(tx.get("nack") and close(t, ob["prep"]+tm.delta_phase), "invalid negative release")
                else:
                    check(tx.get("ack") and close(t, ob["prep"]+2*tm.delta_phase), "invalid commit phase")
                rows, ok = verify()
                if k == "COMMIT":
                    check(ok and rows == e["plan"] and e["epoch"] == epoch+1, "invalid commit")
                    check(all(starts[i] is None or rows[i] == plan[i] for i in range(len(plan))),
                          "modified realized prefix")
                    plan, epoch = rows, epoch+1
                    reserved.clear()
                    commits += 1
                else:
                    check((e["stage"] == "prepare" and tx.get("positive") is False) or not ok,
                          "spurious abort")
                    aborts += 1
                    tx["aborted"] = True
                tx["closed"] = t
                live = None
            elif k == "RELEASE":
                key = (e["category"], e["resource"])
                check(key in held and held[key][0] == aid and close(t, tx["closed"]), "invalid release")
                _, begin = held.pop(key)
                spans.append((key[1], begin, t, key[0]))
            else:
                raise TraceViolation("unknown event "+str(k))
    check(not held and not occupied and live is None and all(v is not None for v in finishes)
          and all(leg is None for leg in legs), "incomplete trace")
    urgent = [i for i, w in enumerate(weights) if w >= 10]
    sums = Counter()
    last = {}
    rt = 0.
    for r, a, b, cat in sorted(spans):
        sums[cat] += b-a
        rt += max(0., b-max(a, last.get(r, a)))
        last[r] = max(b, last.get(r, a))
    metrics = dict(WT=sum(w*max(0., f-d) for w, f, d in zip(weights, finishes, deadlines)),
                   urgent_on_time_rate=(sum(finishes[i] <= deadlines[i]+EPS for i in urgent)/len(urgent)
                                        if urgent else None), urgent_count=len(urgent),
                   makespan=max(finishes), RT_selected=sums["selected"], RT_participant=sums["participant"],
                   RT_total=rt, commit_rate=commits/(commits+aborts) if commits+aborts else None,
                   commits=commits, aborts=aborts, retries=retries,
                   mean_decision_ms=sum(timings)/len(timings) if timings else None,
                   decision_ms=timings, modes=dict(modes), completed=len(finishes), audit_pass=True,
                   guard_bypasses=0, occupancy_overlaps=0, precedence_violations=0, invalid_commits=0)
    return metrics, starts, selected_attempts


def audit_trace(public, result, *, require_pairs=True):
    """Raise on the first invalid event, independently integrate resource interval unions.

    A+ is the sum over matched INSTALL forks of positive unchanged-pending task
    start shifts. Both finish the current attempt at the same staged clock and
    execute to completion without subsequent observations or exogenous waves.
    """
    from .simulator import initial_snapshot
    events = result.events if hasattr(result, "events") else result
    pairs = result.pairs if hasattr(result, "pairs") else []
    metrics, _, expected = _replay(public, events, initial_snapshot(public))
    if require_pairs:
        check(len(pairs) == len(expected), "missing matched collateral replay")
    shift = 0.
    for (snap, changed, on, off), (origin, edits, receipt) in zip(pairs, expected):
        check((snap, changed) == (origin, edits), "mismatched fork origin")
        for branch, suppressed in ((on, False), (off, True)):
            ob = branch[0] if branch else {}
            check(ob.get("event") == "OBSERVE" and ob["suppress"] == suppressed and
                  all(ob[key] == receipt[key] for key in (
                      "old", "candidate", "mode", "guards", "timing", "inst", "prep", "reconcile")),
                  "mismatched counterfactual contract")
        _, on_starts, _ = _replay(public, on, snap, fork=True)
        _, off_starts, _ = _replay(public, off, snap, fork=True)
        # A valid pair must use the same remaining service realization, even
        # when the candidate installs in just one branch.
        service = {e["task"]: e["t"]-on_starts[e["task"]] for e in on if e["event"]=="FINISH"}
        for e in off:
            if e["event"]=="FINISH":
                i = e["task"]
                check(close(service[i], e["t"]-off_starts[i]), "unequal paired service draw")
        rows = set(changed)
        shift += sum(max(0., a-b) for i, (a, b) in enumerate(zip(on_starts, off_starts))
                     if i not in rows and snap.starts[i] is None)
    metrics["collateral_delay_A_plus"] = shift if len(pairs) == len(expected) else None
    return metrics
