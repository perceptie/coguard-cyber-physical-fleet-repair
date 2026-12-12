# Reproducing the CoGuard 2.0 results

**CoGuard 2.0: Repairing robot fleet schedules while execution continues**

Zixi Wang and Weimin Wu, Zhejiang University

Run the commands below from the repository root. Start with a clean checkout and a Python environment with assertions enabled. To inspect the archived measurements, install NumPy and run `python3 verify_artifact.py`. This checks the release manifest, selected checkpoint size, principal results and finite witnesses. The CPU replay and full Linux campaign below generate new observations.

## 1. Finding a result

Table 1 outlines the experimental design. The archive contains **29,210 held-out episodes** and **5,210 isolated timing repetitions**. A row in a timing file is one repetition on a snapshot. A row in an episode file is one run of one policy. The last column lists instance seeds, distinct from the three training runs identified by 42, 102 and 202.

| Experiment | Manuscript | Files under `data/` | Episodes or repetitions | Seeds |
|---|---|---|---:|---|
| 3A · admission and learned components | Table 2 | `exp3_ablation_episodes.csv` | 1,400 | 32000–32049 |
| 3B · training runs | Table 2 | `exp3_multiseed_episodes.csv`, `exp2_rl_curves.json` | 1,400 | 32000–32049 |
| 1A · scheduling | Table 3, Fig. 4 | `exp1_main_episodes.csv` | 7,300 | 30000–30049 |
| 1B · strict validation | Table 3 | `exp1b_strict_episodes.csv` | 600 | 30000–30049 |
| 2 · timing grid | Fig. 4 | `exp2_phase_map_episodes.csv` | 9,000 | 31000–31029 |
| 4A · independent loss | Table 4, Fig. 5 | `exp4_wireless_lease_episodes.csv` | 1,440 | 33000–33029 |
| 4B · bursts and skew | Table 4, Fig. 5 | `exp4b_burst_skew_episodes.csv` | 1,800 | 33100–33129 |
| 6+ · live processes | Table 5, Fig. 6 | `exp6_live_clock_jsa_episodes.csv` | 2,400 | 35000–35029 |
| 5D+ · hardware | Table 6, Fig. 7 | `exp5d_hw_profile_episodes.csv`, `profile_cells.tar.gz` | 3,410 repetitions | 34300–34309 |
| 5E · partitioning | Table 7, Fig. 8 | `exp5e_zone_dse_episodes.csv`, `exp5e_zone_profile_repetitions.csv` | 540 episodes + 1,800 repetitions | 34300–34314 |
| 5A · fleet size | Table 7, Fig. 8 | `exp5_mega_scaling_episodes.csv` | 1,230 | 34000–34019 |
| 5B · unseen layouts | Table 7 | `exp5_unseen_topo_episodes.csv` | 1,080 | 34100–34129 |
| 5C · lognormal service | Table 7 | `exp5_lognormal_episodes.csv` | 540 | 34200–34229 |
| 7 · narrow aisles | Table 8, Fig. 9 | `exp7_coupled_narrow_aisle_episodes.csv`, `case_study/` | 480 | 36000–36019 |

Each experiment also has a corresponding `*_summary.json`. The file `profile_observations.jsonl` combines the hardware and zoning repetitions. The raw cell archive contains both groups. At 1,000 robots each method and device pair uses six snapshots with five timed repetitions each. The hardware interval covers one proposal and one immediate reconciliation at the same snapshot. The live traces stop at software receipt of `INSTALL`. The narrow-aisle runs couple service and simulated motion with packet loss.

The `case_study/selection.json` file records the rule for choosing a representative seed on each layout. For Balanced, the comparison is against disabling redirection among cases with a redirect. For Hub, the comparator is ATC with leases. Both select seed 36005. The `redirect_base_horizon` records in the Full traces identify the trajectories before and after each accepted change.

## 2. Reconstructing a contrast

The archive `data/statistical_tests.json.gz` contains 75,536 contrast records. Select a record by `experiment`, `contrast`, `scope`, `metric`, `lhs` and `rhs`. The stored difference is left minus right. When reversing an estimate, negate and swap its interval endpoints. Lower weighted tardiness (WT) is better.

The analysis pairs identical scenario cells within each seed, keeps finite pairs for the selected metric, then averages within each seed. Check `matched_instances`, `finite_instances` and `seed_blocks` before comparing results. For stalled runs, use the deadlock flag and censored WT lower bound alongside finite WT. Hardware and live timing comparisons first summarize the repetitions of each snapshot or the transactions of each episode.

The code in `code/coguard_v2/jsa_statistics.py` and `publication_statistics.py` computes percentile 95% intervals with 10,000 paired seed-block draws using `numpy.random.default_rng(20261210)`. Two-sided exact conditional Pratt signed-rank tests keep zeros when ranking. Holm correction covers valid pooled and cell-level p values within each experiment and metric. The archive retains 5,564 records without a test result. Cliff’s delta compares the two distributions of seed means. Wins, ties and losses use the paired seed differences.

On each wave, only pending targets receive a tighter due date and weight 12. Later urgent sets can therefore differ across policies on a matched workload. In the 300 single-wave pairs the set is fixed before decisions diverge. Filter Exp 1A to single_wave, subtract ATC-Rec WT from G within size, layout and seed, and average within seed. The mean difference is -1,084.5 WT, with 45 of 50 seed blocks favoring G.

The comparisons below use different units.

- In Exp 3A, `no_reconcile` and `always_guard` both force scoped coverage. First divide commits by commits plus aborts within an episode, then average the ratios. Strict validation checks that the edited rows remain pending. Reconciliation also checks the nominal gain of the surviving edits. The contrast therefore measures a change of validator. Compare `no_imminence` with `no_reconcile` for the scope change under strict validation.
- In Exp 4, `coguard2_lease_opt` uses adaptive lease length with no selected guards. Commit rate here divides total committed waves by total waves. A successful prepare still fences participants. `coguard2_lease_adapt` allows the learned admission choice. A comparison between Lease-Opt and a fixed lease can change both admission and duration.
- In Exp 6+, match each gated burst to the `INSTALL` transaction in the same episode by `(wave, retry)`. The receipt margin in milliseconds is `deadline * clock - (executor_receive_ns - origin_ns) / 1e6`. This includes the time from burst completion to receipt.

- In Exp 7, compare all 80 Full and No-Redirect pairs. Full accepted 62 redirects in 32 episodes. A request can affect later channel feedback even when it does not change a route.

## 3. Frozen inputs and finite witnesses

The V2 training pipeline uses instance seeds 10000–10799 for imitation, 10800–11879 for reinforcement learning and even seeds 11880–11918 for validation. The selection criterion chose training seed 102, epoch 22. Its checkpoint and `coguard_v2_best.pt` have identical bytes. All five V2 files are in `checkpoints/`. The two V1 controls `naive_unbounded` and `naive_v1_coguard` load `hgat_repair_v1/hgat_repair_best.pt` from the directory beside `checkpoints/`. The baseline digest appears in `data/run_provenance.json` and the JSA runner verifies it before execution.

The public preflight verifies the SHA-256 digest of the exported `data/exp2_rl_curves.json` bundle. Its two provenance fields identify the original training history and summary before anonymization. The report regenerates derived rows from the history and checks the selected epochs against the actual weights. The released zone implementation accepts an explicit zone count for Exp 5E. Without that argument it uses the original core default.

Appendix A gives the proofs. To check the finite constructions for Theorems 3, 5 and 6, including the shared-robot cover in `data/certificates/cover_certificates.json`, run the following command.

```sh
python3 supplementary/finite_witnesses.py
```

## 4. CPU tests and example replay

The reference environment used Python 3.12.3, PyTorch 2.6.0, NumPy 1.26.4, SciPy 1.14.1, NetworkX 3.2.1 and a C++17 compiler. Install pytest for the test command. A CPU build of PyTorch suffices for the examples. The two GPU parity tests require CUDA. Build the native kernel on the machine where the code will run.

```sh
bash code/coguard_v2/build.sh
PYTHONPATH=code python3 -m pytest -q code/coguard/tests code/coguard_v2/tests
```

The following example verifies the six checkpoint files and the exported training bundle, then runs a scheduling case, two wireless controls and the paired redirection case. It does not launch the full campaign or allocate a GPU.

```sh
export PYTHONPATH="$PWD/code" COGUARD_TRAINING="$PWD/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export COGUARD_OUTPUT="$(mktemp -d)"
python3 -c '
import json
from coguard_v2.jsa_suite import environment, training_bundle, episode
from coguard_v2.publication_design import Case
environment()
training_bundle()
cases = [
    Case("exp1_main", "small", "balanced", 30000, "coguard2_s"),
    Case("exp4_wireless_lease", "medium", "hub", 33000, "naive_unbounded", drop=.25),
    Case("exp4_wireless_lease", "medium", "hub", 33000, "coguard2_lease_opt", drop=.25),
    Case("exp7_coupled_narrow_aisle", "medium", "balanced", 36005, "coguard2_full", drop=.1),
    Case("exp7_coupled_narrow_aisle", "medium", "balanced", 36005, "coguard2_no_redirect", drop=.1),
]
for case in cases:
    row = json.loads(episode(case)[2])
    print(case.method, row["WT"], row.get("deadlock"), row.get("redirects"))
'
```

The archived unbounded control stalls in this example, leaving WT undefined. The Balanced Full and No-Redirect runs have WT 4,083.8 and 4,653.8 respectively. These are individual runs. The pooled comparison uses all 80 matched cases and 20 seed blocks.

## 5. Full reference campaign

The reference machine ran Linux on two Xeon Platinum 8280L CPUs and one visible GeForce RTX 2080 Ti with PyTorch 2.6.0+cu124. The runner checks the device model. It also needs Linux process accounting, `nvidia-smi`, process forking and the ability to reset its own high-water RSS via `/proc/self/clear_refs`. Run on an idle host with the native kernel already built, from a shell with default niceness. Timing and deadline measurements depend on the hardware and operating-system schedule.

Use a fresh run directory. The report stage reads the test and stage logs from that directory. The commands below keep the released inputs intact. Each phase must finish before the next starts.

```sh
set -eu
export PYTHONPATH="$PWD/code" COGUARD_TRAINING="$PWD/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
run_root=$(mktemp -d)
export COGUARD_OUTPUT="$run_root/outputs/jsa"
mkdir -p "$COGUARD_OUTPUT"
echo "$run_root"
python3 -m unittest discover -s code/coguard/tests >"$run_root/regression_v1.log" 2>&1
python3 -m unittest discover -s code/coguard_v2/tests -p test_coguard_v2.py >"$run_root/regression_v2.log" 2>&1
python3 -m unittest discover -s code/coguard_v2/tests -p test_jsa.py -v >"$run_root/jsa_tests.log" 2>&1
for stage in preflight core extension profile live report
do
    nice -n 5 python3 -u -m coguard_v2.jsa_suite "$stage" --workers 40 >"$run_root/$stage.log" 2>&1
done
python3 code/coguard_v2/jsa_verify.py "$COGUARD_OUTPUT"
```

The core and extension stages use 40 single-threaded CPU workers. Profiling runs one configuration at a time with a warm-up and five timed repetitions per snapshot. Two coordinators run the live stage, each with one active executor. Check the new `verification_summary.json` for invariant results and `manifest.sha256` for the files that belong to this run. The public archive contains the measurements and selected traces used in the paper. A fresh run also produces a database, local logs and machine-specific provenance.

## 6. Redrawing the figures

Use a working copy for regeneration because exporters can rewrite PDF metadata. The data plots require NumPy, pandas and Matplotlib. The scene uses Blender. The editable diagrams use python-pptx and LibreOffice. The PowerPoint exporter uses `soffice` and `pdftoppm` on the system path. The released panels use Times New Roman. The archived scene render lets you rebuild the PowerPoint figures without rerunning Blender.

```sh
python3 figures/build_results.py
blender --background --python figures/build_fig1_scene_blender.py
python3 figures/build_figs_1_3_pptx.py
```

## Auditing adaptive covers

After building the C++17 extension, run these commands from the repository root with the CPU dependencies above.

```sh
python3 -B supplementary/checked_cover.py
python3 -B supplementary/audit_adaptive.py
```

The screening horizon can increase as a guard is removed. The first script builds a two-row counterexample and implements optional completion by adding a guard from an uncovered edge until the final set passes. The frozen solver is preserved. The second script replays the adaptive branches of 4A, 4B and 7 and checks every archived field except elapsed runtime. It evaluates the alternative decision on the same inputs whenever completion changes the set.

The original replay contains 1,240 episodes and 5,700 calls. Five candidate sets miss six rows in total. All five lose to the no-guard mode, and completing them changes zero decisions. No multi-resource cover mode wins in this cohort. Single-resource admission remains active. Lease-Opt also clears any selected guard before issuance. This audit checks proposed sets at the screening horizon. It cannot certify how long a resource was held on a particular execution.
