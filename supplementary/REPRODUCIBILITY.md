# CoGuard 2.0: Selective protection and reconciliation for robot fleet schedule repair

Zixi Wang and Weimin Wu · The State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University, Hangzhou 310027, China

These [replication materials](../README.md) accompany our *Journal of Systems Architecture* manuscript. Run commands from the repository root in a POSIX shell with Python assertions enabled. Start with the archived data, then choose a CPU replay or a new Linux experiment. Redraw figures in a separate copy so the original file hashes stay valid.

## 1. Verify a clean checkout

Use Python 3.12. The first two scripts below use only the standard library. The next three also require NumPy. No model inference, C++ build or GPU is needed for these checks.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
unset PYTHONOPTIMIZE
python3 -B supplementary/finite_witnesses.py
python3 -B supplementary/executor_examples.py
python3 -m pip install numpy==1.26.4
python3 -B verify_artifact.py
python3 -B supplementary/check_contrasts.py
python3 -B supplementary/reanalysis/verify_extra.py --rerank
```

- [Finite witnesses](finite_witnesses.py) check examples for Theorems 3, 5 and 6, including the [cover certificates](../data/certificates/cover_certificates.json). [Executor examples](executor_examples.py) run 80 simulations for Theorem 3, check the guard and deadline conditions and compare local with global covers. The default command uses a synthetic all-edited mask for the second zoning example. Section 3 shows how to generate the actual proposal.
- [The release verifier](../verify_artifact.py) checks each entry in [SHA256SUMS](../SHA256SUMS), the storage for 69,833 float32 parameters, experiment counts, selected results, the 2026-12-24 figure inventory and the two example scripts. It checks all 5,210 profiling records across [83 raw cells](../data/profile_cells.tar.gz), [combined JSONL](../data/profile_observations.jsonl) and the two CSVs. It also checks the saved attempt ledger against episode counts and traces the first Hub repair. These checks use the stored observations.
- [The statistical check](check_contrasts.py) reads the comparison definitions and reference results from [statistical_tests.json.gz](../data/statistical_tests.json.gz). It reconstructs all 75,536 comparisons from CSVs, including the training-seed means and snapshot summaries, verifies 69,972 tests and intervals across 150 Holm families, and checks that 5,564 comparisons have no finite pairs. It does not regenerate the episodes.
- [The post-hoc reanalysis check](reanalysis/verify_extra.py) verifies all additional controls, replay audits and exact rate rankings in [supplementary/reanalysis/](reanalysis/README.md) against the archived records.

## 2. Find a figure or table

Table 1 compares the scope of prior approaches. Table 2 inventories **29,210 held-out episodes** and **5,210 timing repetitions**. An episode runs one policy on one workload. A repetition times one computation on a saved input. The replays below revisit existing episodes. The seed ranges in the table refer to instances.

| Experiment | Manuscript | Released inputs | Episodes / repetitions | Seeds |
|---|---|---|---:|---|
| 3A · admission | [Fig. 5](../figures/fig05_admission.pdf), Table 3 | [Ablations](../data/exp3_ablation_episodes.csv), [attempt ledger](start_audit.csv) | 1,400 / 0 | 32000–32049 |
| 3B · training runs | Table 3 ([validation curve](../figures/fig_training_curves.pdf)) | [Validation history](../data/exp2_rl_curves.json), [held-out evaluation](../data/exp3_multiseed_episodes.csv) | 1,400 / 0 | 32000–32049 |
| 1A · scheduling | [Fig. 6a](../figures/fig06_schedule.pdf), Table 4 | [Main benchmark](../data/exp1_main_episodes.csv) | 7,300 / 0 | 30000–30049 |
| 1B · strict controls | Table 4 | [Strict benchmark](../data/exp1b_strict_episodes.csv) | 600 / 0 | 30000–30049 |
| 2 · delay sweep | [Fig. 6b](../figures/fig06_schedule.pdf) | [Phase map](../data/exp2_phase_map_episodes.csv) | 9,000 / 0 | 31000–31029 |
| 4A · independent loss | [Supplementary Fig. S1](../figures/figS1_wireless.pdf), Table 5 | [Lease experiments](../data/exp4_wireless_lease_episodes.csv) | 1,440 / 0 | 33000–33029 |
| 4B · bursts and skew | [Supplementary Fig. S1](../figures/figS1_wireless.pdf), Table 5 | [Burst and skew arms](../data/exp4b_burst_skew_episodes.csv) | 1,800 / 0 | 33100–33129 |
| 6+ · two processes | [Fig. 7](../figures/fig07_margins.pdf), Table 6 | [Linux timing and transactions](../data/exp6_live_clock_jsa_episodes.csv) | 2,400 / 0 | 35000–35029 |
| 5D+ · isolated computation | [Fig. 8](../figures/fig08_compute.pdf), Table 7 | [Decision and validator timings](../data/exp5d_hw_profile_episodes.csv) | 0 / 3,410 | 34300–34309 |
| 5E · partitioning | [Supplementary Fig. S2a–b](../figures/figS2_partition.pdf), Table 8 | [Zone design](../data/exp5e_zone_dse_episodes.csv), [timings](../data/exp5e_zone_profile_repetitions.csv) | 540 / 1,800 | 34300–34314 |
| 5A · scale | [Supplementary Fig. S2c](../figures/figS2_partition.pdf), Table 8 | [Default partitions](../data/exp5_mega_scaling_episodes.csv) | 1,230 / 0 | 34000–34019 |
| 5B · unseen layouts | Table 8 | [Transfer](../data/exp5_unseen_topo_episodes.csv) | 1,080 / 0 | 34100–34129 |
| 5C · service tails | Table 8 | [Lognormal durations](../data/exp5_lognormal_episodes.csv) | 540 / 0 | 34200–34229 |
| 7 · narrow aisles | [Fig. 1](../figures/fig01_repair.pdf), [Fig. 9](../figures/fig09_routes.pdf), Table 9 | [Motion episodes](../data/exp7_coupled_narrow_aisle_episodes.csv), [traces](../data/case_study/) | 480 / 0 | 36000–36019 |

The publication plates in [figures/](../figures/) include all nine main manuscript figures (`fig01_repair.pdf` through `fig09_routes.pdf`), both supplementary figures (`figS1_wireless.pdf` and `figS2_partition.pdf`) and the standalone validation curve (`fig_training_curves.pdf`). Figures 2–4 are schematics (`fig02_runtime.pdf`, `fig03_frontier.pdf`, `fig04_clocks.pdf`). Section 7 describes the publication plates and the preserved legacy 2026-12-13 figure builders.

### Paired estimates

Use `experiment`, `contrast`, `scope`, `metric`, `lhs` and `rhs` to identify a record in `comparisons`. The stored `paired_difference` is left minus right. To reverse the comparison, negate the estimate and swap and negate the endpoints of `bootstrap95`. Lower weighted tardiness (`WT`) and higher urgent on-time fraction (`urgent_on_time_rate`, OT) are preferable.

Match the same scenario cells within each seed and average finite pairs within seed. Check `matched_instances`, `finite_instances` and `seed_blocks`. The pointwise 95% percentile interval uses 10,000 draws of seed blocks with `numpy.random.default_rng(20261210)`. The two-sided exact Pratt signed-rank test keeps zeros in the ranks. Holm correction groups valid pooled and cell tests by experiment and metric. The adjusted `holm_p` and a pointwise interval can lead to different conclusions. `cliffs_delta` compares the two distributions of seed means. `wins_ties_losses` counts paired seed outcomes. See the [experiment analysis](../code/coguard_v2/jsa_statistics.py) and [paired tests](../code/coguard_v2/publication_statistics.py).

### Scheduling trade-off in 1A

For `coguard2_g` (G), `atc_resident_rec` (ATC) and `direct_atomic` (Direct-Atomic), match `size`, `topology`, `seed` and `disturbance`. The three panels share 600 workloads in 50 seed blocks. G decodes a schedule greedily. The search variant S (`coguard2_s`) also evaluates five neighbors. Direct-Atomic uses the ATC proposal and residual check, committing on receipt without holds.

| Contrast | Mean WT difference | Pointwise 95% interval | Interpretation |
|---|---:|---:|---|
| ATC − Direct-Atomic | +99.4 | [−12.4, +197.5] | Staging alone shows no clear WT benefit. |
| G − Direct-Atomic | −826.1 | [−1,048.9, −618.7] | The proposal policy also changes. Mean OT falls from 56.5% to 48.2%, a difference of −8.31 percentage points before rounding. |

For Large `multi_wave` workloads the G minus Direct-Atomic difference is +619.6 WT on Balanced and −3,325.5 on Hub, with 50 pairs per layout. Each wave tightens due dates and sets weight 12 only for targeted jobs still pending. Later urgent sets can differ by policy. OT averages episode fractions over distinct urgent jobs. On the 300 `single_wave` pairs the urgent set is fixed before decisions diverge. Here G minus ATC averages −1,084.5 WT, favoring G in 45 of 50 blocks. The Rollout-MPC comparison in Fig. 6a uses only the 100 Medium three-wave pairs.

## 3. Build the CPU replay and run five cases

Continue in the environment from Section 1. Use a C++17 compiler (`g++` by default, or set `CXX`). The [build script](../code/coguard_v2/build.sh) produces `code/coguard_v2/lib_coguard_v2.so`. The commands below use the Linux CPU wheel. On macOS, install PyTorch with `python3 -m pip install torch==2.6.0` instead. The runner checks the thread and CUDA environment variables even on CPU. Two parity tests require CUDA.

```sh
python3 -m pip install scipy==1.14.1 networkx==3.2.1 pytest
python3 -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH="$PWD/code" COGUARD_TRAINING="$PWD/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export COGUARD_OUTPUT="$(mktemp -d)"
bash code/coguard_v2/build.sh
python3 -B -m pytest -q -rs -p no:cacheprovider code/coguard/tests code/coguard_v2/tests
python3 -B supplementary/executor_examples.py --zone-policy
```

With `--zone-policy` the script loads the frozen Zone-G network on CPU for development seed 25000. It verifies the proposal changed all 400 rows and requested **no guards**. The illustrative horizon `h = 0.91` exposes six jobs. The three local cover sizes sum to five and a global cover needs four resources. Those numbers describe an example of guard sharing. They do not count guards issued in the run.

The following example checks [five v2 checkpoints](../checkpoints/), the [v1 control](../hgat_repair_v1/hgat_repair_best.pt) and the exported training history, then runs one scheduling case, two wireless controls and a route-update pair.

```sh
python3 -B -c '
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

In order, WT rounded to one decimal is 442.9, undefined (protocol deadlock), 818.5, 4,083.8 and 4,653.8. The Balanced Full run accepts two redirects. The figure uses a separate Hub trace with the same seed.

## 4. Replay and inspect the evidence

After Section 3, run any of the following. The audit scripts use temporary output directories. The replay cohorts overlap.

```sh
python3 -B supplementary/start_counts.py
python3 -B supplementary/audit_starts.py
python3 -B supplementary/audit_execution.py
python3 -B supplementary/checked_cover.py
python3 -B supplementary/audit_adaptive.py
bash supplementary/reanalysis/run.sh
```

The last command reproduces all 18 post-hoc reanalysis controls, replay outputs and exact rate tables documented in [supplementary/reanalysis/README.md](reanalysis/README.md) inside a disposable copy of this repository.

### Which repairs survived a start? (3A)

[Start counts](start_counts.py) reads the saved ledger. [Start replay](audit_starts.py) regenerates it from **400 episodes on 200 workloads**, with two policies and **1,216 attempts** including retries. It compares all episode fields except `seconds`, `mean_decision_ms` and `decision_ms`, then checks the ledger byte for byte. Each key is `method`, `size`, `topology`, `seed`, `wave` and `retry`. Only the workloads are paired between policies.

| Policy | Attempts | Aborts | Commits | Intact | First edited start by receipt | First edited start after receipt through prepare |
|---|---:|---:|---:|---:|---:|---:|
| Always-Guard (`always_guard`) | 607 | 7 | 600 | 191 | 373 | 36 |
| G (`coguard2_g`) | 609 | 10 | 599 | 100 | 384 | 115 |

The last three columns partition successful commits by `outcome` (`intact`, `pre_install`, `pre_prepare`). The cumulative counts `started_at_install` and `started_at_prepare` distinguish those groups. Event order resolves time ties. **409 of 600** Always-Guard commits and **499 of 599** G commits were partial.

The 409 partial Always-Guard commits contained 21,518 proposed edits (`edits`). Summing `started_at_prepare` gives 859 restored rows and summing `retained` gives 20,659 surviving edits. The restored rows included 247 team assignments across the 147 commits with positive `team_changes`.

At each actual prepare and, when reached, commit check, the replay also evaluates strict admission on the same executor snapshot. It preserves the proposal, guards and predicted WT test, additionally requiring every edited job to remain pending. For eligible proposals it recomputes the incumbent and candidate forecasts without using cached costs. Both checks must pass for admission. This gives **191 of 607** and **100 of 609** strict admissions. The extra verdict never changes the execution or its retries.

Table 3 asks a different question. Running `no_reconcile` and `always_guard` separately with forced frontier coverage lets later proposals and retries diverge. The strict implementation omits the predicted cost check. Replacing the validator raises mean episode `commit_rate` from 17.1% to 99.4% and lowers mean WT by 7,995. Each episode contributes `commits / (commits + aborts)`. Comparing `always_guard` with G keeps reconciliation and changes guard selection. Mean `RT_total` falls from 147.0 to 79.7 resource-time units at 99.1% mean commit rate for G. Compare `no_imminence` with `no_reconcile` to isolate the change from all edits to the frontier under strict validation.

### Which runs completed? (4A, 4B and 7)

[Execution replay](audit_execution.py) covers **540 unbounded wireless controls** (240 in 4A and 300 in 4B) and **all 480 narrow-aisle episodes**. It checks all CSV fields except `seconds` and reconstructs WT from waves, starts and finishes. Of these groups, 97, 48 and 417 episodes completed, respectively. In stalled episodes `WT` is missing. Inspect `hang`, `deadlock` and `WT_censored_lower`. The lower bound charges unfinished jobs at `censor_time` and keeps actual completion times for finished jobs.

For the 480 simulations it also reconstructs occupancy and directed traversals from the final paths, including retained route segments. The 15,477,568 robot-ticks (`robot_steps`) include stationary time. The path check covers 1,063,945 shared cell-times and 1,033,760 moves or waits. These are discrete grid checks. The experiment models no swept vehicle footprint.

The separate bounded-policy result in 4A and 4B comes from the episode tables. Five bounded policies recorded zero protocol deadlocks in 2,700 episodes, 2,400 with positive loss. In 4B, `lease_hold_checks` sums to 102,452 with zero `lease_bound_violations` for those policies. For Supplementary Fig. S1, divide total `commit_waves` by total `waves` and total `recovered_waves` by total `failed_waves` in each group. These ratios use waves as the denominator.

### Did the proposed guards cover the frontier? (4A, 4B and 7)

[The two-row example](checked_cover.py) shows how removing a guard can lengthen an adaptive lease and expose another edit. [Adaptive replay](audit_adaptive.py) runs Lease-Adapt and Lease-Opt in 4A and 4B, plus Full and No-Redirect in 7. It checks every CSV field except `seconds` across 1,240 episodes. Only the original actions reach the simulator.

Of 5,700 candidate sets, five missed six rows in total at the screening horizon for their final guard counts. All five lost to the no-guard choice. Completing the sets and rescoring the same inputs changed zero decisions. This checks proposed sets. Certifying a particular start also requires the time at which the relevant hold took effect and the interval it remained in force. `coguard2_lease_opt` clears selected guards before issuance, while participant holds still apply after prepare. A comparison with a fixed lease can change both admission and duration.

## 5. Keep the three timing experiments separate

### Software receipt (6+)

A coordinator and executor ran as separate Linux processes on a shared monotonic clock. Ten policies, two layouts, 30 seeds and four `clock` values (2, 4, 8 and 12 ms per model unit) give 2,400 episodes. The verifier checks the recorded process identities, replay flags and pose counts. It does not rerun the live processes.

Filter to `method == "coguard2_anytime"`. Of 240 episodes, 50 have a nonempty `bursts` list. For each of the **55 gated searches**, join the burst to an `INSTALL` entry in `transactions` by `(wave, retry)` within the same episode. The deadline covers the union of greedy and returned edits. Compute both margins in milliseconds.

```text
deadline_ms = burst.deadline * clock
end_ms      = burst.end * clock
receipt_ms  = (transaction.executor_receive_ns - origin_ns) / 1e6
end_margin  = deadline_ms - end_ms
recv_margin = deadline_ms - receipt_ms
```

The smallest search-end margin (`slack_ms`) was +2.95 ms on Hub. The smallest receipt margin was +1.20 ms on Balanced. The additional time from search end to receipt had median 1.60 ms and 95th percentile 1.79 ms. The last timestamp is software receipt. Transport to a physical robot would consume additional time.

In Table 6, `ipc_overhead_ms` and `executor_lag_ms` cover all replies. The observation-to-receipt interval (`obs_to_install_ms`) covers proposals only. The duration distribution (`burst_ms`) also includes 724 unconditional S searches. They are excluded from the 55 margin pairs.

### Isolated computation (5D+ and 5E)

In 5D+, group by `size`, `method`, `device`, `zones`, `seed` and `topology`. The five timed `rep` values follow warm-up. At `mega1000` each method and device has six snapshots and 30 observations. For a full decision, `total_ms` includes a proposal and one immediate global check on the same snapshot. It excludes topology construction, waiting and revalidation. The `validator_python` and `validator_cpp17` controls time the check separately.

For `coguard2_zone_g`, median `total_ms` was 52.22 on `cpu` and 30.05 on `cuda:0`. One GPU-path sample exceeded 50 ms and none exceeded 100 ms. ATC on CPU took a median 3,309.28 ms. Comparing ATC with GPU Zone-G changes the policy and validation path along with the device.

In 5E the `granularity` arm varies `zones` at 250 robots. The `density` arm fixes six zones and varies `target_rho`. Supplementary Fig. S2b averages the instance-level `zone_atc_wt_ratio`. Supplementary Fig. S2c uses the ratio of group mean WT from 5A. On Hub at 1,000 robots that ratio is 1.086. The 60 Zone-G decisions in `zone_decisions` across both layouts included all 142,953 pending job occurrences. Teams proposed by each zone used only local robots.

### Logical time in narrow aisles (7)

Full and No-Redirect use the same Anytime policy with adaptive leases and 10% packet loss. The [policy](../code/coguard_v2/hgat_v2.py) uses **4 ms per model unit** in this simulation. An optional search needs more than 5.5 ms of slack at nominal receipt, adds 3.5 ms to the modeled delay and tests the replacement against the same threshold. `certified_bursts` totals 40 for Full and 42 for No-Redirect. These are simulated searches. The motion grid advances by 0.25 model units per tick.

Match `coguard2_full` and `coguard2_no_redirect` by `size`, `topology` and `seed`. Full sent 71 requests (`redirect_packets`) and accepted 62 (`redirects`) in 32 episodes. Retain all 80 pairs because requests can affect later channel estimates even without a route change. Full minus No-Redirect averages −283.8 WT over 20 seed blocks, with a pointwise 95% interval of [−423.2, −157.5] and Holm-adjusted p = 0.0155. Both Hub intervals include zero.

[Trace selection](../data/case_study/selection.json) uses seed 36005 for both Medium layouts. The Hub comparator is ATC with leases. Balanced uses No-Redirect among cases with a redirect. In the [Hub trace](../data/case_study/medium_hub_36005_coguard2_full.json), jobs 44 and 30 started before receipt and job 57 started before prepare. Of 53 edits, 50 survived, including job 21’s reassignment to robots 7 and 14. The `redirect_base_horizon` records show robot 7 keeping its route through tick 163. Full saved 117.0 WT against ATC with leases in this case but cost 6.4 more than No-Redirect.

## 6. Run a new Linux experiment

The [reference environment](../data/run_provenance.json) used two Intel Xeon Platinum 8280L CPUs, Python 3.12.3 and PyTorch 2.6.0+cu124. The runner checks for one visible RTX 2080 Ti at device 0. Use Linux with a compatible NVIDIA driver, `nvidia-smi`, `uptime`, `g++` with C++17, process forking and access to `/proc/self/status`, `/proc/self/task` and `/proc/cpuinfo`. Profiling resets peak RSS by writing `5` to `/proc/self/clear_refs`. Start on an idle host with default niceness.

Use a fresh shell at the repository root. Keep the [five frozen v2 files](../checkpoints/) and the [v1 directory](../hgat_repair_v1/) side by side. The [runner](../code/coguard_v2/jsa_suite.py) verifies the exact checkpoint set and SHA-256 digests. Keep the output two levels below the run root. The [report stage](../code/coguard_v2/jsa_evidence.py) reads the three regression logs and the core, extension, profile and live logs from that root.

```sh
set -eu
unset PYTHONOPTIMIZE
run_root=$(mktemp -d)
echo "$run_root"
python3.12 -m venv "$run_root/venv"
. "$run_root/venv/bin/activate"
python3 -m pip install numpy==1.26.4 scipy==1.14.1 networkx==3.2.1
python3 -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
export PYTHONPATH="$PWD/code" COGUARD_TRAINING="$PWD/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export COGUARD_OUTPUT="$run_root/outputs/jsa"
mkdir -p "$COGUARD_OUTPUT"
python3 -B verify_artifact.py
bash code/coguard_v2/build.sh
python3 -B -m unittest discover -s code/coguard/tests >"$run_root/regression_v1.log" 2>&1
python3 -B -m unittest discover -s code/coguard_v2/tests -p test_coguard_v2.py >"$run_root/regression_v2.log" 2>&1
python3 -B -m unittest discover -s code/coguard_v2/tests -p test_jsa.py -v >"$run_root/jsa_tests.log" 2>&1
for stage in preflight core extension profile live report
do
    nice -n 5 python3 -B -u -m coguard_v2.jsa_suite "$stage" --workers 40 >"$run_root/$stage.log" 2>&1
done
python3 -B code/coguard_v2/jsa_verify.py "$COGUARD_OUTPUT"
python3 -B -c '
import json, os
from pathlib import Path
checks = json.loads((Path(os.environ["COGUARD_OUTPUT"]) / "verification_summary.json").read_text())
print(checks["acceptance"])
assert checks["all_invariants_pass"]
'
```

Core and extension use 40 single-threaded CPU workers. Profiling runs one configuration at a time. Two coordinators handle the live stage, each with at most one active executor. [Archive verification](../code/coguard_v2/jsa_verify.py) checks the new `manifest.sha256`. Inspect `verification_summary.json` for the experiment checks. Machine load, process scheduling and device timing affect fresh measurements. The run also produces a database, logs, source hashes and machine-specific provenance. The public [data directory](../data/) contains exported measurements and selected traces.

### Training and model selection

The held-out run above uses the supplied weights. The [training splits](../code/coguard_v2/instances_v2.py) use 10000–10799 for imitation, 10800–11879 for reinforcement learning and the even seeds 11880–11918 for selection. Three optimization runs (42, 102, 202) start from the same imitation checkpoint. The 80-case validation panel selected seed 102 at epoch 22. [Checkpoint records](../data/checkpoint_validation.json) show identical hashes for `coguard_v2_seed102.pt` and `coguard_v2_best.pt`. The v1 controls `naive_unbounded` and `naive_v1_coguard` read `hgat_repair_v1/hgat_repair_best.pt`.

The preflight checks the exported [training bundle](../data/exp2_rl_curves.json). Its `history_sha256` and `training_summary_sha256` identify the original inputs. The report rebuilds the derived rows from the bundled history and checks selected epochs against the weights.

To train separately on the same Linux GPU setup, use the [training launcher](../code/coguard_v2/launch.sh) after installing the Linux dependencies and building the kernel. The subshell keeps new weights and development checks apart from the frozen inputs. Retraining can produce different hashes. The held-out runner requires the released digests.

```sh
(
    set -eu
    export COGUARD_PYTHON="$(command -v python3)"
    export COGUARD_OUTPUT="$(mktemp -d)"
    echo "$COGUARD_OUTPUT"
    sh code/coguard_v2/launch.sh train
    sh code/coguard_v2/launch.sh validate
)
```

## 7. Publication figures and legacy builders

The final 2026-12-24 manuscript plates in [figures/](../figures/) correspond one-to-one with the submitted *Journal of Systems Architecture* article and supplement:

- Main article (9 figures): `fig01_repair.pdf` (Fig. 1), `fig02_runtime.pdf` (Fig. 2), `fig03_frontier.pdf` (Fig. 3), `fig04_clocks.pdf` (Fig. 4), `fig05_admission.pdf` (Fig. 5), `fig06_schedule.pdf` (Fig. 6), `fig07_margins.pdf` (Fig. 7), `fig08_compute.pdf` (Fig. 8), `fig09_routes.pdf` (Fig. 9).
- Supplementary material (2 figures): `figS1_wireless.pdf` (Supplementary Fig. S1, moved from earlier draft Fig. 7), `figS2_partition.pdf` (Supplementary Fig. S2, moved from earlier draft Fig. 10).
- Standalone training validation curve: `fig_training_curves.pdf` (Exp 3B validation history summarized in Table 3).

Figures 1 and 2 combine Blender 5.2.2 LTS Cycles renders with TikZ overlays; Figures 3–9, S1 and S2 are vector TikZ/PGFPlots plates generated from the frozen data tables in [data/](../data/) and [start_audit.csv](start_audit.csv).

The earlier 2026-12-13 editable PowerPoint, Blender and Matplotlib builders (using the earlier 11-figure numbering `fig01`–`fig11`) are preserved in [figures/legacy_20261213/](../figures/legacy_20261213/). To run those legacy builders in a separate working copy, install `python-pptx`, `lxml`, `pandas`, `matplotlib`, LibreOffice (`soffice`), Poppler (`pdftoppm`) and Liberation Serif, and optionally Blender 5.2.2:

```sh
unset COGUARD_DATA
python3 -m pip install numpy==1.26.4 python-pptx lxml pandas matplotlib
blender -b --python-exit-code 1 -P figures/legacy_20261213/build_scene.py
python3 -B figures/legacy_20261213/build_diagrams.py
python3 -B figures/legacy_20261213/build_results.py
```
