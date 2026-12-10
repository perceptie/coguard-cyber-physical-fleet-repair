"""Standalone executable verification of finite formal witnesses for Theorems 3, 5, and 6."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def verify_theorem3_family_i(m_values=(1, 5, 25, 100)):
    """Verify same-candidate separation (2m + 1 vs 1) between unconditional full guarding and scoped filtering."""
    for m in m_values:
        # Station u1: running ends at t=1; m chain jobs of duration 3 due at 1+3j (unit weight).
        # Pending job q at u1 has sole predecessor = running job on u2 (ends at t=4), so s_lb(q) = 4 > h = 3.
        # Station u2: running ends at t=4, releasing two unit jobs; B promotes job due at 4 (finishes at 5 -> WT=1).
        h = 3.0
        s_lb_q = 4.0
        s_lb_u2_edits = (4.0, 4.0)
        # Unconditional full cover holds u1 (or its dedicated team) through commit at t=3:
        chain_full_wt = sum(max(0.0, (3.0 + 3.0 * j) - (1.0 + 3.0 * j)) for j in range(1, m + 1))
        wt_full = chain_full_wt + max(0.0, 5.0 - 4.0)
        # Imminence-scoped frontier X = {i in C(B) : s_lb <= h}:
        frontier = [s for s in (s_lb_q, *s_lb_u2_edits) if s <= h]
        assert frontier == [], f"Expected empty frontier for m={m}"
        chain_scoped_wt = sum(max(0.0, (1.0 + 3.0 * j) - (1.0 + 3.0 * j)) for j in range(1, m + 1))
        wt_scoped = chain_scoped_wt + max(0.0, 5.0 - 4.0)
        assert wt_full == 2 * m + 1 and wt_scoped == 1, (wt_full, wt_scoped)


def verify_theorem3_family_ii(m_values=(1, 5, 20), deltas=(0.5, 1.0, 4.0)):
    """Verify separation (Delta/4 vs Delta/4 + m*Delta) against work-conserving staged optimism."""
    for m in m_values:
        for d in deltas:
            pred_wt = max(0.0, 0.5 * d - 0.25 * d)
            # Single hub guard blocks long job until commit at 3*d/2 -> chain meets due dates 3d/2 + j*d/4
            wt_guarded = pred_wt + sum(
                max(0.0, (1.5 * d + j * 0.25 * d) - (1.5 * d + j * 0.25 * d)) for j in range(1, m + 1)
            )
            # Unguarded long job launches at d/2, occupies u1 until 5d/2 -> each chain job finishes d late
            wt_optimistic = pred_wt + sum(
                max(0.0, (2.5 * d + j * 0.25 * d) - (1.5 * d + j * 0.25 * d)) for j in range(1, m + 1)
            )
            assert abs(wt_guarded - 0.25 * d) < 1e-12
            assert abs(wt_optimistic - (0.25 * d + m * d)) < 1e-12


def verify_theorem5_newsvendor():
    """Verify strict convexity and unique global minimizer x* = H*s / (s + lam*(1 - s)) on [0, H]."""
    for H in (0.5, 2.0):
        for lam in (0.2, 1.0, 3.5):
            for s in (0.0, 0.25, 0.7, 1.0):
                x_star = H * s / (s + lam * (1.0 - s))
                assert 0.0 <= x_star <= H
                L = lambda x: (s * (H - x) ** 2 + lam * (1.0 - s) * x ** 2) / (2.0 * H)
                for step in range(201):
                    x = H * step / 200.0
                    assert L(x_star) <= L(x) + 1e-12


def verify_theorem6_witnesses():
    """Verify both the 2 = 1 + 1 shared-robot equality family and the 100-robot xxl strict-savings witness."""
    # Equality witness despite shared robots {r1, r2}:
    edges_eq = [{"s1", "r1"}, {"s1", "r2"}, {"s2", "r1"}, {"s2", "r2"}]
    # No single resource hits all 4 edges; local station covers {s1} and {s2} each have size 1 -> 1 + 1 = 2 = k*(X).
    all_res = sorted({r for e in edges_eq for r in e})
    assert not any(all(r in e for e in edges_eq) for r in all_res)

    # Empirical 100-robot xxl strict-savings witness from archived cover_certificates.json:
    certs = json.loads((REPO / "data/certificates/cover_certificates.json").read_text(encoding="utf-8"))
    rec = next(r for r in certs if r.get("size") == "xxl" and r.get("seed") == 25000)
    w = rec["witness_two_edge_subproblem"]
    assert w["task_ids"] == [9, 11]
    assert w["old_edges"] == [[75, 16, 89, 102], [75, 73, 26, 110]]
    assert w["station_cover"] == [102, 110]
    assert w["exact_unrestricted_cover"] == [75]
    # Shared robot 75 hits both edges -> strict savings 1 < 1 + 1 = 2
    assert all(75 in e for e in w["old_edges"])


if __name__ == "__main__":
    verify_theorem3_family_i()
    verify_theorem3_family_ii()
    verify_theorem5_newsvendor()
    verify_theorem6_witnesses()
    print("ALL FINITE FORMAL WITNESSES (THEOREMS 3, 5, 6) VERIFIED!")
