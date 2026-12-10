# CoGuard 2.0: Cyber-Physical Runtime for Real-Time Multi-Zone Robot Fleet Repair

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, frozen neural checkpoints, held-out experimental archive, formal witness scripts, and reproducible figure sources for:

> **CoGuard 2.0: A Fault-Tolerant, Hardware-Accelerated Cyber-Physical Runtime for Real-Time Multi-Zone Robot Fleet Repair**  
> Zixi Wang and Weimin Wu*  
> *State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, College of Control Science and Engineering, Zhejiang University, Hangzhou 310027, China*

---

## Overview

**CoGuard 2.0** is a three-plane cyber-physical runtime architecture for concurrent, online multi-robot task repair under physical execution, packet loss, clock skew, and real-time control deadlines:

1. **Candidate-Induced Freeze Frontier & Linear-Time Suffix Reconciliation**: Computes the minimal imminent task-launch race set directly from candidate edits and outage-concurrent physical arrival lower bounds, paired with an `O(|V| + |E| + |A| + |S|)` native C++17 global suffix validator (`code/coguard_v2/native_core.cpp`).
2. **Skew-Aware Non-Renewable Bounded Leases**: Eliminates indefinite wireless lock deadlocks under both i.i.d. and Gilbert–Elliott correlated burst loss with bounded clock skew (`0/2,700` bounded-lease deadlocks in Exp 4A–4B; `0/102,452` audited Exp 4B hold violations; `0/320` bounded-lease deadlocks in Exp 7).
3. **Clock-Certified Anytime Search & Disjoint GPU Spatial Batching**: Combines a 69,833-parameter heterogeneous graph attention policy (`HGATRepairNetV2`) batched across disjoint zones with a fused C++17 5-neighbor search burst gated on `CLOCK_MONOTONIC`, achieving **30.05 ms P50** (`0.0%` deadline misses at 100 ms, `110.1x` GPU speedup over CPU `ATC-Rec`, `26.6 MiB` peak VRAM) at **1,000 robots / 4,000 tasks**, and **55/55** certified live multi-process search bursts with zero in-burst races.
4. **Coupled VDA 5050 Narrow-Aisle Execution**: Enforces collision-free space–time navigation across `15.48M` heavy-AMR robot-steps with `62` wireless Base/Horizon mid-transit redirections (`Delta WT = -283.8`, Holm `p = 0.0155`).

---

## Repository Structure

```text
coguard-cyber-physical-fleet-repair/
├── code/
│   ├── coguard/               # Core simulator, formal bounds, baselines, and tests
│   └── coguard_v2/            # CoGuard 2.0 HGAT, C++17 native_core.cpp, leases, zoning, live IPC, and tests
├── checkpoints/               # 5 SHA-256 frozen PyTorch checkpoints (warm, seeds 42/102/202, best)
├── data/                      # Complete held-out archive (29,210 episodes, 5,210 profiling reps, 75,536 contrasts)
│   ├── case_study/            # Exp 7 deterministic representative trajectories (seed 36005)
│   ├── certificates/          # Theorem 6 100-robot xxl strict-savings witness certificate
│   ├── statistical_tests.json.gz
│   └── profile_cells.tar.gz   # Raw per-cell hardware and zoning profiling JSONL streams
├── figures/                   # All 9 vector PDFs, editable PPTX sources (Figs. 1-3), Blender & Matplotlib scripts
├── supplementary/
│   ├── REPRODUCIBILITY.md     # Full artifact map, environment, and statistical protocol
│   └── finite_witnesses.py    # Executable formal witnesses for Theorems 3, 5, and 6
├── verify_artifact.py         # One-command integrity, checkpoint, metric, and witness verification
├── SHA256SUMS                 # Cryptographic checksums for all tracked repository files
└── LICENSE                    # MIT License
```

---

## Quick-Start Verification

### 1. Verify Checksums, Frozen Weights, Headline Metrics & Formal Witnesses

```bash
python3 verify_artifact.py
```

This standalone script checks:
- 100% SHA-256 integrity against `SHA256SUMS`,
- Exact `69,833` float32 parameter count directly from `checkpoints/coguard_v2_best.pt`,
- All headline results across Exp 1A–7 directly from `data/` (29,210 episodes, 5,210 profiling reps, 75,536 contrasts),
- Executable formal witnesses in `supplementary/finite_witnesses.py`.

### 2. Compile the Native C++17 Kernel & Run Unit Tests

```bash
bash code/coguard_v2/build.sh
PYTHONPATH=code pytest code/coguard/tests code/coguard_v2/tests
```

### 3. Regenerate Publication Figures

```bash
python3 figures/build_figs_4_6_mpl.py
python3 figures/build_figs_7_9_mpl.py
```

See [supplementary/REPRODUCIBILITY.md](supplementary/REPRODUCIBILITY.md) for Blender 3D and PPTX figure regeneration details and the complete experiment-to-table index.

---

## Citation

If you use CoGuard 2.0, its formal runtime mechanisms, or this benchmark archive in your research, please cite:

```bibtex
@article{wang2026coguard2,
  title   = {CoGuard 2.0: A Fault-Tolerant, Hardware-Accelerated Cyber-Physical Runtime for Real-Time Multi-Zone Robot Fleet Repair},
  author  = {Wang, Zixi and Wu, Weimin},
  journal = {Journal of Systems Architecture},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

Released under the [MIT License](LICENSE).
