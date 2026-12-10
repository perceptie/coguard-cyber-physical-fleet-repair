# CoGuard 2.0 — Technical Reproducibility & Artifact Guide

This companion guide documents the complete software, frozen neural weights, held-out experimental archive, statistical protocol, and figure reproduction scripts accompanying:

> **CoGuard 2.0: A Fault-Tolerant, Hardware-Accelerated Cyber-Physical Runtime for Real-Time Multi-Zone Robot Fleet Repair**  
> Zixi Wang and Weimin Wu (Zhejiang University)

## 1. Experimental Suite Inventory

All held-out experiments use seed band `30000–36019`, strictly disjoint from training (`10000–11999`), development (`20000–20999`), and exploratory tuning (`25000–25999`). The archived dataset in `data/` comprises **29,210 held-out episodes**, **5,210 isolated hardware/zoning profiling repetitions**, and **75,536 paired statistical contrasts**:

| Suite | Manuscript Mapping | Data File(s) in `data/` | Episodes / Reps | Seed Band |
|---|---|---|---:|---|
| Exp 1A | Table 2, Fig. 4(a), §5.1 | `exp1_main_episodes.csv`, `exp1_main_summary.json` | 7,300 | 30000–30049 |
| Exp 1B | Table 2 (bottom), Fig. 4(a), §5.1 | `exp1b_strict_episodes.csv`, `exp1b_strict_summary.json` | 600 | 30000–30049 |
| Exp 2 | Fig. 4(b), §5.2 | `exp2_phase_map_episodes.csv`, `exp2_phase_map_summary.json` | 9,000 | 31000–31029 |
| Exp 3A | Table 3 (top), Fig. 4(a), §5.2 | `exp3_ablation_episodes.csv`, `exp3_ablation_summary.json` | 1,400 | 32000–32049 |
| Exp 3B | Table 3 (bottom), Fig. 4(c), §5.2 | `exp3_multiseed_episodes.csv`, `exp2_rl_curves.json` | 1,400 | 32000–32049 |
| Exp 4A | Table 4, Fig. 5(a–b), §5.3 | `exp4_wireless_lease_episodes.csv`, `exp4_wireless_lease_summary.json` | 1,440 | 33000–33029 |
| Exp 4B | Table 4, Fig. 5(a–c), §5.3 | `exp4b_burst_skew_episodes.csv`, `exp4b_burst_skew_summary.json` | 1,800 | 33100–33129 |
| Exp 5A | Table 6 (Part B), Fig. 7(c), §5.5 | `exp5_mega_scaling_episodes.csv`, `exp5_mega_scaling_summary.json` | 1,230 | 34000–34019 |
| Exp 5B | Table 6 (Part C), Fig. 7(c), §5.5 | `exp5_unseen_topo_episodes.csv`, `exp5_unseen_topo_summary.json` | 1,080 | 34100–34129 |
| Exp 5C | Table 6 (Part C), Fig. 7(c), §5.5 | `exp5_lognormal_episodes.csv`, `exp5_lognormal_summary.json` | 540 | 34200–34229 |
| Exp 5D+ | Table 5, Fig. 6, §5.4 | `exp5d_hw_profile_episodes.csv`, `exp5d_hw_profile_summary.json`, `profile_cells.tar.gz` | 3,410 reps | 34300–34309 |
| Exp 5E | Table 6 (Part A), Fig. 7(a–b), §5.5 | `exp5e_zone_dse_episodes.csv`, `exp5e_zone_profile_repetitions.csv` | 540 ep + 1,800 reps | 34300–34314 |
| Exp 6+ | Table 7 (Part A), Fig. 8, §5.6 | `exp6_live_clock_jsa_episodes.csv`, `exp6_live_clock_jsa_summary.json` | 2,400 | 35000–35029 |
| Exp 7 | Table 7 (Part B), Fig. 9, §5.7 | `exp7_coupled_narrow_aisle_episodes.csv`, `case_study/` | 480 | 36000–36019 |

## 2. Reference Execution Environment

- **CPU**: Dual Intel Xeon Platinum 8280L (112 logical cores @ 2.60 GHz)
- **GPU**: NVIDIA GeForce RTX 2080 Ti (`cuda:0`)
- **Software**: Python 3.12.3, PyTorch 2.6.0+cu124, NumPy 1.26.4, SciPy 1.14.1, NetworkX 3.2.1, GCC C++17 (`-O3`)
- **Thread & Timing Controls**: Single-threaded BLAS/OMP/Torch (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) for deterministic profiling with explicit CUDA synchronization events, 1 warm-up plus 5 timed repetitions per snapshot.

## 3. Statistical Inference Protocol

Paired contrasts aggregate matched `(scenario, seed)` cells within each seed block before computing:
- Percentile 95% bootstrap confidence intervals with `10,000` resamples (`numpy.random.default_rng(20261210)` on sorted paired seeds),
- Exact two-sided Pratt–Wilcoxon signed-rank `p`-values with Holm step-down multiplicity correction within each `(experiment, metric)` family,
- Cliff's `delta` effect sizes across paired seed-block means.

The complete `75,536`-contrast table is stored in compressed form at `data/statistical_tests.json.gz`.

## 4. Formal Theorem Witnesses

All self-contained proofs appear in Appendix A of the manuscript. Executable finite-graph and numerical witnesses for Theorems 3, 5, and 6 (including the 100-robot `xxl` strict-savings empirical witness in `data/certificates/cover_certificates.json`) can be verified directly via:

```bash
python3 supplementary/finite_witnesses.py
```

## 5. Building the C++17 Kernel & Running Tests

```bash
bash code/coguard_v2/build.sh
PYTHONPATH=code pytest code/coguard/tests code/coguard_v2/tests
```

## 6. Regenerating Figures

- **Data Figures (Figs. 4–9)**:
  ```bash
  python3 figures/build_figs_4_6_mpl.py
  python3 figures/build_figs_7_9_mpl.py
  ```
- **3D Scene & Architecture/Protocol Diagrams (Figs. 1–3)**:
  - Blender 5.2+ orthographic 3D floor render: `blender --background --python figures/build_fig1_scene_blender.py`
  - Editable PowerPoint & PDF export (requires `python-pptx` and LibreOffice): `python3 figures/build_figs_1_3_pptx.py`
