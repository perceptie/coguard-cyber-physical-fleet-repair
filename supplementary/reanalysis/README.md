# Supplementary reanalysis for CoGuard 2.0

The article *CoGuard 2.0: Reconciliation and partial commitment for robot fleet schedule repair* uses the original simulation and timing records plus the checks here. These analyses reuse evaluation inputs. They do not enlarge the experimental sample. The additional comparisons were designed after inspecting outcomes. No parameters were fitted or selected with them.

## What this file accompanies

The companion archive `CoGuard-JSA-reanalysis.zip` contains the replay diagnostics and post hoc comparisons for Sections 4–8. The two supplementary figures are separate. The repository includes the same files in `supplementary/reanalysis/` alongside the simulator, weights and original experimental records.

## Reproduce the calculations

Use a disposable copy of [the replication release](https://github.com/perceptie/coguard-cyber-physical-fleet-repair/tree/paper-20261227) at that tag. Run from the **release root**. Set `CHECKS` to this unpacked directory. Keep the input files read-only. Output paths must be new. The checks require Python with assertions enabled. The light check uses NumPy and does not import the learned model. See the replication release for CPU dependencies, compiler requirements and model files.

With a matching environment, use `bash "$CHECKS/run.sh"` for a full CPU check. Set `PYTHON` to select an interpreter other than `python`. The script checks the companion file hashes, compiles the C++17 library inside the working copy, compares 18 reconstructed files byte for byte with the supplied results and removes its own scratch directory. It does not write to the companion directory.

For manual reproduction, the following commands keep the outputs for inspection. The controller module reads an environment variable at import time. Each Python replay now also prepares a private directory before importing that module.

```sh
out=$(mktemp -d)
export COGUARD_OUTPUT="$out"
python -B verify_artifact.py
python -B "$CHECKS/verify_extra.py" --rerank

bash code/coguard_v2/build.sh
python -B "$CHECKS/numerical_checks.py" > "$out/numerical.json"
python -B "$CHECKS/check_boundaries.py" small > "$out/small.log"
python -B "$CHECKS/check_boundaries.py" starts > "$out/starts.log"
python -B "$CHECKS/check_boundaries.py" adaptive "$out/adaptive.jsonl" > "$out/adaptive.log"
python -B "$CHECKS/replay_controls.py" "$out/paired.csv" > "$out/controls.json"
python -B "$CHECKS/publication_effects.py" "$out/branches.csv" > "$out/effects.json"
python -B "$CHECKS/calendar_replay.py" "$out/calendar.csv" > "$out/calendar.json"
python -B "$CHECKS/clock_checks.py" > "$out/clocks.json"
python -B "$CHECKS/rejected.py" > "$out/rejected.json"
python -B "$CHECKS/ordering.py" > "$out/ordering.json"
python -B "$CHECKS/scope_checks.py" > "$out/scope.json"
python -B "$CHECKS/event_cuts.py" > "$out/event-cuts.log"
python -B "$CHECKS/exact_rates.py" "$out/rates.csv" > "$out/rates.json"
for name in adaptive.jsonl paired.csv controls.json rates.csv rates.json adaptive.log starts.log small.log numerical.json branches.csv effects.json clocks.json calendar.csv calendar.json rejected.json ordering.json scope.json event-cuts.log
do
    cmp "$out/$name" "$CHECKS/$name" || exit 1
done
```

The CPU replay used Python 3.12.3, NumPy 1.26.4, PyTorch 2.6.0, SciPy 1.14.1, NetworkX 3.2.1 and the release's C++17 library. The replay checks the archive apart from host timing fields. Do not use elapsed time here to reproduce the Linux measurements. Byte comparison is meaningful with a matching numerical environment and serialization. Check any discrepancy at the row level before comparing aggregate outcomes.

## Fixed histories and separate policy runs

* `starts.log` checks two sets of 200 runs against `supplementary/start_audit.csv` in the replication release. All three rules use the recorded validation cuts, the nonempty edit requirement and the same forecast test. Strict admission rejects any obsolete edit. Priority-only restoration accepts a stale priority but rejects the entire proposal if a started job's team would change. Full reconciliation restores both fields. The additional rules never affect later attempts. Team comparisons use tuples. A separate membership check distinguishes changed robots from a permutation. The final line lists the failed checks by method, size, layout, seed, wave and retry. The wave and retry indices start at zero. Each entry gives the check, the number of remaining edits and both forecast costs. These are predictions at the original cut. They give no realized cost for a rejected proposal.
* `paired.csv` has one row per branch, seed, size and layout. All three branches use the same greedy proposal rule, frozen weights and reconciliation. Each reruns the simulator from the beginning. The first snapshot and proposal must match. Later histories and urgent sets may differ. G is the original policy. The staged control skips selected holds and their acquisition delay but keeps the prepare and commit stages and participant holds. The immediate control reconciles at proposal receipt without holds. All branches retain the initial delivery delay. The script also checks the original strict arm separately, without feeding any additional cost test back into it.
* `controls.json` reports G minus each control. The four size-by-layout pairs within each seed contribute equally. Mean differences and descriptive pointwise intervals use 50 seed blocks and 10,000 bootstrap draws with seed 20261210. Negative, zero and positive counts refer to block differences. Each cell value averages 50 paired differences. For G minus immediate WT the verifier also reports the four cell means, counts of positive differences and pointwise percentile intervals from the same seed resamples. These additional controls are outside the original multiplicity families. Columns for rates use fractions. A resource-time unit counts one resource held for one unit of model time. The union of selected and participant holds counts overlap once.
* `adaptive.jsonl` gives one record per decision. The key has experiment, size, layout, seed, method, loss, arm and clock offset bound. The zero-based index identifies the position in the episode's admissions list. The two loss estimates give the screening durations at the final candidate count. The missing arrays list unprotected edited jobs at that count. Guards and completed are candidate resource lists. Modes 0, 1 and 2 denote no guard, one guard and a cover. A requested action can be overridden by the participant-only policy. The issued list gives the final selected guards. If any rows are missed, the script completes the candidate cover at issuance precision and rescores the alternatives without changing the actual policy action. A proposed set alone cannot certify continuous coverage. Across the 5,700 decisions, mode 2 was never selected. Four of the 1,549 single guards actually requested matched a complete cover option. The count requires a nonempty issued list equal to the candidate list with no missing job at issuance precision. Other choices of a single resource could cover the same jobs. This count measures exact agreement with the computed option.
* `small.log` contains constructed checks for role matching, priority interactions, numerical thresholds and tied ranks. They have no sampling interpretation.

## Which policy is being compared?

Each row averages 200 simulated episodes on the same 50 seeds, two sizes and two layouts with reliable delivery. WT denotes weighted tardiness. OT is the fraction of urgent jobs that meet their due dates. RT is resource time held. Commit is the fraction of attempts that commit in each episode. Both percentages give each episode equal weight. All four rows use reconciliation.

| Policy | WT | OT (%) | RT | Commit (%) | Origin |
|---|---:|---:|---:|---:|---|
| Mandatory frontier requests (Always-Guard) | 2,327.49 | 53.49 | 146.99 | 99.38 | Original 3A |
| Selective requests (G) | 2,244.97 | 53.11 | 79.68 | 99.07 | Original 3A |
| Participant holds only | 2,241.54 | 51.92 | 72.94 | 99.26 | Post hoc |
| Publish on receipt | 1,990.60 | 59.23 | 0.00 | 98.55 | Post hoc |

The last two rows remove selected holds. Only the last row also removes confirmation and participant holds. All branches use the same executor to authorize starts. The immediate control also assumes reliable delivery and permission to validate and publish in the receipt event, with no added validation delay. None of these comparisons assigns a separate gain to the learned choice of resource.

Immediate publication saved 254.4 WT on average. The four size and layout combinations contribute equally. The following rows show why the average alone cannot determine which rule to use in an individual fleet. Intervals are descriptive. Differences are G minus immediate. Positive values favor immediate publication.

| Input | Mean WT difference | 95% interval | Immediate lower |
|---|---:|---:|---:|
| Medium Balanced | 246.1 | [125.5, 382.0] | 38/50 |
| Large Balanced | 560.1 | [404.6, 715.3] | 46/50 |
| Medium Hub | −6.2 | [−141.3, 108.1] | 34/50 |
| Large Hub | 217.4 | [−76.4, 455.7] | 45/50 |

In Large Hub, seed 32009, immediate publication incurred 7,331.65 WT compared with 2,772.86 for G. A few large losses can outweigh many smaller gains. The original two-process comparison in Experiment 6 uses an ATC proposal for Direct-Atomic. Its OT test is entry 60913 of the original comparison list, also keyed by index in the rate file.

## Urgency at the first wave and after all waves

The simulator promotes only pending jobs when a later wave arrives. Counting orders can therefore hide changes in which jobs were promoted. Among 200 pairs, G and the participant-only control had different final counts on nine inputs and different job IDs on ten. For G and immediate publication, the corresponding numbers were 48 and 53.

The `orders` array in `scope.json` follows G and the calendar planner on these same 200 inputs under each planner's usual protocol, participant holds alone (`staged`), and publication on receipt (`immediate`). It contains 1,200 trajectories in total, including the replayed controls. The three versions of each planner share their first proposal. All six runs start from the same snapshot and use the same initial deliveries. Later proposals depend on the subsequent state.

For a secondary outcome, fix both the urgent set and due dates at first observation. Then score the same jobs at completion on all six paths. No first-wave due date tightened later in these runs. All disturbances still act on the system. The fraction averages episodes equally. Intervals below resample 50 seed blocks, each containing the four cases for a seed, with 10,000 draws as for the other post hoc checks. They are pointwise intervals.

| Difference in on-time percentages | All realized urgent jobs | First-wave jobs and deadlines | First-wave 95% interval |
|---|---:|---:|---:|
| G minus participant holds only | +1.19 | +1.09 | [−0.22, 2.45] |
| G minus immediate publication | −6.12 | −8.30 | [−10.48, −6.17] |

This second analysis changes the population whose completion is scored. It does not estimate what would happen if all later order sets were fixed. A further comparison holds the publication rule constant. The paired WT difference, G minus the calendar rule, was −14.09 [−180.08, 151.50] with participant holds alone and +37.70 [−142.41, 216.62] with immediate publication. Neither interval identifies a better planner. For the calendar planner alone, switching from its usual guard rule to publication on receipt reduced mean WT by 270.30 [179.02, 357.43].

## A calendar rule as a standalone policy

One of the two training teachers also runs without a trained network. In the training history ATC supplied 342 trajectories and the calendar rule supplied 458. The comparison here runs the latter rule alone on **every** original input of Experiments 1A and 3A. It never chooses the better teacher after seeing either outcome. In the release this rule is `dynamic_rec` in `code/coguard/lns_baseline.py`. It propagates urgency to predecessors, assigns teams from resource calendars and may guard one station where a nonurgent start competes with urgent work. It uses the same reconciliation path as G and S. Running this policy differs from supplying its proposed rows to LNS.

`calendar_replay.py` regenerates held-out instances using the release design, original logical delay, realized durations and disturbances. The first 1A seed also reproduces ATC's non-timing outcomes in all 12 cells as a check on the replay path. G and S come from the frozen episode tables. No device timings were added. `calendar.csv` holds all 800 calendar episodes. `calendar.json` gives paired comparisons on each population, on each wave pattern and on all size, layout and pattern combinations. Differences are policy minus calendar, first averaged within each of 50 seeds. The intervals use the same 10,000 block draws as the controls above. They describe these inputs, without adjustment for the choice of comparison after inspecting results.

| Experiment | Policy | Mean WT | OT (%) | Mean held resource time | Commit rate (%) | WT difference [95% interval] | Resource time difference [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|
| 1A, 600 pairs | Calendar | 1,617.73 | 49.39 | 55.80 | 98.04 | — | — |
| 1A | G | 1,631.53 | 48.17 | 48.19 | 98.23 | +13.79 [−133.21, 177.43] | −7.60 [−7.97, −7.22] |
| 1A | S | 1,680.89 | 48.30 | 49.34 | 98.22 | +63.16 [−78.94, 205.84] | −6.45 [−6.86, −6.02] |
| 3A, 200 pairs | Calendar | 2,223.20 | 52.90 | 101.45 | 99.18 | — | — |
| 3A | G | 2,244.97 | 53.11 | 79.68 | 99.07 | +21.77 [−107.26, 155.57] | −21.77 [−22.76, −20.79] |
| 3A | S | 2,165.91 | 53.07 | 84.15 | 99.14 | −57.29 [−200.57, 88.24] | −17.29 [−18.37, −16.24] |

On 1A, G used less resource time in all 50 seed blocks. Among individual workloads, 277 used less, 277 tied and 46 used more. Its WT was lower in 25 blocks. On three-wave Hub workloads, mean WT changed by −160.17 on Medium and +675.07 on Large. Urgent counts differed between G and the calendar rule on 53 of 600 inputs, all with three waves. The single-wave comparison on 300 inputs yielded a WT difference of −25.96 [−236.61, 206.70]. There is no consistent direction for tardiness in these comparisons. Both proposals and guard choices can change.

## What changes between two checks?

`publication_effects.py` replays all 400 Always-Guard and G episodes of Experiment 3A. For each attempt it checks the original history against the release. `branches.csv` keys each observation by method, seed, size, topology, wave and retry. `effects.json` summarizes the two interventions below and gives two lengths for the constructed example. Both interventions are post hoc and reuse the histories above. No simulated branch changes subsequent proposals in the original run.

1. At receipt, copy the complete executor twice after scheduling all acquisition events. Keep every callback, including its timestamp. In one copy skip only the act of taking selected holds. Stop both copies at prepare, before any participant hold. Verify the original snapshot and decision. The columns `saved` and `lost` count edited jobs still pending in only the original or only the masked copy. The columns ending in `_team` count edits that would change team tuples. `prepare` and `masked_prepare` record the two admission decisions. Blocking a start can preserve an edit without changing either decision. These are local effects at the same preparation time. The staged control in the policy table also saves acquisition time.
2. Immediately before a successful third-wave commit, verify that no wave or planning request remains. Preserve the queue, current trips, realized durations and incurred holds. At the same time either publish normally, retain both the old plan and its staging reservations, or retain the plan but clear those reservations. Release the holds, disable further decisions and run to completion. `publish`, `keep` and `clear` give the three final WT values. Publication must reproduce the archived WT exactly. The three columns are blank for other attempts. `untouched` counts reservations on unedited jobs. `outside` restricts those reservations to jobs disjoint from the participant holds. The comparisons below condition on successful publication in the original run. Differences within 1e-8 WT count as ties.

| Last-wave comparison against keeping the plan and reservations | Lower WT | Tied | Higher WT | Total |
|---|---:|---:|---:|---:|
| Always-Guard, publish | 195 | 3 | 2 | 200 |
| Always-Guard, publish partial commits only | 131 | 0 | 1 | 132 |
| Always-Guard, clear reservations alone | 105 | 74 | 21 | 200 |
| G, publish | 191 | 4 | 4 | 199 |
| G, publish partial commits only | 156 | 1 | 4 | 161 |
| G, clear reservations alone | 105 | 69 | 25 | 199 |

Of G's 161 final-wave partial commits, 101 had no guard request before prepare and 60 had one. Against keeping the old plan and its reservations, WT fell in 98 and 58 cases, respectively. The policy chooses whether to request a guard. Comparing these two fractions would therefore mix the effect of the guard with the conditions that led to its selection.

One G episode has no successful third-wave commit. Partial commits form subsets of the corresponding publication rows. Clearing reservations alone may help or hurt. A difference along this path does not identify a unique causal contribution of each schedule edit.

For G, the only change in the prepare decision was on Medium Balanced, seed 32046, zero-based wave 2 and retry 1. The selected hold preserved an edit to job 17. Prepare refused the guarded proposal and accepted its counterpart with the grant masked. The comparison stops before any subsequent attempt.

The 161 partial publications under G reduced WT by 2,653.6 on average against retaining the old plan with its reservations. A second comparison clears reservations on **both** paths. Use rows with `method=coguard2_g`, a recorded `publish` value and `stale > 0` in `branches.csv`. Subtract `clear` from `publish`. In 153 cases WT decreased, in two it was unchanged and in six it increased. The mean difference was −2,167.1. This comparison keeps the cost of clearing reservations common to the two paths. It measures the remaining row changes as a group, conditional on the original decision to publish.

### If the executor accepted every nonempty valid remainder

All 17 rejections in the two 3A histories occurred at prepare in the final wave. They include retries. They belong to eight runs of a policy on a workload, covering five distinct workloads. Each involved a valid nonempty remainder whose forecast cost had risen.

`rejected.py` takes the first rejection in each affected run. The original policy follows its normal retry rule. A copy of the same state keeps the original guard schedule, restores every started row, checks validity and fences the remaining participants. It omits the cost comparison in Eq. (6) at prepare and commit. No more orders arrive on either path. In every copy the next check leads to a commit, so later retries of the original proposal history disappear.

The script also runs both rules from time zero on **all 400 policy–workload pairs**. For the 392 pairs with no rejection, the entire event histories agree after removing measured host runtimes. In the remaining eight, each pair first diverges at the same prepare event as in the state-copy test and has identical realized service durations and orders. Each alternative gives exactly the same WT as the corresponding state copy. The production auditor checks the original eight runs. For the alternative, the script checks started rows, resource intervals, precedence, hold coverage and completion separately.

In `rejected.json`, `from_start` contains all 400 comparisons and `branches` contains the additional checks on the eight diverging runs. For each policy, average the four paired WT differences within each seed. Resample the resulting 50 blocks with replacement, using 10,000 draws from NumPy `default_rng(20261210)`. The paired mean differences and pointwise 95% percentile intervals are descriptive. The original multiple-testing families exclude this post hoc check.

| Policy | Original mean WT | Without Eq. (6) | Without minus original | 95% interval |
|---|---:|---:|---:|---:|
| G | 2,244.97 | 2,246.19 | +1.22 | [−4.23, 7.22] |
| Always-Guard | 2,327.49 | 2,323.98 | −3.51 | [−10.49, 0.49] |

These results leave the sign of the mean effect uncertain. Individual differences can be large. The underlying policy affects later decisions and the set of retries. An episode contributes one difference even if the original validator rejected several attempts.

| Policy | Balanced workload | Rejections, including retries | Edits retained at first rejection | Forecast increase at prepare | WT change without Eq. (6) |
|---|---|---:|---:|---:|---:|
| G | Medium 32027 | 1 | 17 | 2.94 | +421.30 |
| G | Medium 32033 | 5 | 20 | 388.92 | +245.39 |
| G | Medium 32046 | 2 | 23 | 19.39 | −65.42 |
| G | Large 32034 | 1 | 42 | 475.02 | −36.34 |
| G | Large 32037 | 1 | 40 | 106.27 | −321.66 |
| Always-Guard | Medium 32033 | 3 | 28 | 324.86 | +49.34 |
| Always-Guard | Medium 32046 | 1 | 27 | 33.05 | −156.00 |
| Always-Guard | Large 32037 | 3 | 43 | 58.69 | −595.37 |

Forecast increase compares the restored proposal with the old plan at prepare. The last column subtracts the original run's realized WT from WT under the alternative. The original run can subsequently retry, so the two columns answer different questions. See `rejected.json` for both endpoints and the common event counts. The signs describe just these affected runs. The two policies share inputs, and the results do not establish a general performance ranking.

### Deterministic example

Use two stations A and B, each with its own stationary team of two robots. Durations are exact. All weights are one. Smaller ranks run first. Unspecified deadlines equal L + 100, where L exceeds one.

| Job | Station | Duration | Predecessor | Rank | Deadline |
|---|---|---:|---|---:|---|
| 0 | A | 5 | — | 0 | — |
| 1 | A | 1 | — | 4 | 6 |
| 2 | B | 1 | — | 0 | — |
| 3 | B | 4 | 2 | 3 | — |
| 4 | A | L | 3 | 1 | — |
| 5 | B | 1 | 3 | 6 | — |
| 6 | B | 1 | 3 | 7 → 5 | 6 |

At time zero jobs 0 and 2 start. Job 3 has yet to start, so job 4 is ineligible for staging. Job 1 reserves the next turn at A. Job 3 starts at time 1. At both checks (times 2 and 3) the serial forecast orders job 4 ahead of job 1 under either plan. The priority change at B reduces predicted WT from L + 1 to L. In execution the old reservation would have given job 1 the next turn. Publishing clears it. Job 4 runs first, so job 1 finishes at 6 + L. The improvement at B saves one unit while the loss at A costs L. Actual WT rises from 1 to L with no further orders or travel. This example tests the executor with a specified valid proposal. It does not establish that any particular network will generate that proposal.

## How much of the schedule changed?

`scope_checks.py` runs the two 3A policies on the 200 original inputs and reads the pending set at observation. Each entry in `scope.json` under `attempts` records one attempt, including its wave and retry indices (both zero-based). Edited rows change team, priority or both. They are a subset of the pending set. The fractions below divide the pooled sums for the first attempt per wave. No retry contributes a second observation.

| Policy | Wave 1 | Wave 2 | Wave 3 |
|---|---:|---:|---:|
| Always-Guard | 14,473 / 14,525 | 8,103 / 11,464 | 6,123 / 8,305 |
| G | 14,473 / 14,525 | 8,093 / 11,275 | 5,904 / 7,881 |

In the first wave, 13,652 rows changed the team tuple. The generator picks distinct robots from the corresponding role pools, sets priorities to 8, draws predecessors from lower job IDs and sets due dates using an increasing function of job ID plus noise. Urgent candidates come from the last part of the job list. Later policies can therefore encounter different urgent sets. The results characterize broad revisions to these schedules. With G the number of team edits fell to 787 out of 7,881 pending rows by the third wave. Of the 161 partial commits in that wave, 33 restored a stale team edit. All 33 reduced WT relative to continuing with the old plan, with or without the common reservation reset. These conditional counts are obtained by joining `branches.csv` on policy, size, topology, seed, wave and retry.

At each successful prepare, the script checks the union of incumbent and proposed resources for all remaining edits. For G, the 599 positive prepares had 14,642 participant holds, 3,105 on stations. The reliable protocol holds participants for two phase intervals. The resulting 73.21 units per episode match recorded participant time. The union included all stations on 403 of the 599 occasions and every robot and station on 174. The first wave accounted for 169 of these 174. When the hold includes every station, no new job can start service for one model time unit. Travel and service already in progress can continue. This counts restrictions, not delayed jobs.

## When did the frontier require fewer guards?

For each Always-Guard observation we fix the original prepare time h, including the delay for the issued guards. We use the release's lower bounds, tolerance and incumbent teams. A pending job is early if its bound is at or before h within that tolerance. We compare three sets at this same h. The frontier consists of the early edited jobs. One comparison takes every edited job. The other takes every early job. A guard on a robot or station covers every job whose incumbent team or station uses that resource.

The program finds a minimum-cardinality cover for each set using the release's exact solver. In `scope.json`, `cover` gives h, issued IDs, optimal ID lists and one integer mask per job. Bit r represents resource r. Robot IDs precede station IDs. The arrays `both`, `edits_only` and `early_only` record the intersection and the two set differences. The separate verifier tests coverage, then tries to cover the same rows with one fewer resource. It branches on every member of an uncovered row and prunes when a disjoint family already exceeds the budget.

| At the 607 original attempts | Frontier | All edits | All early jobs |
|---|---:|---:|---:|
| Sum of minimum guard counts | 2,810 | 3,108 | 2,872 |
| Cases with fewer rows on the frontier | — | 580 | 431 |
| Cases with fewer guards on the frontier | — | 183 | 54 |

Restricting the early set to edited jobs reduced the minimum on 2 of 200 first-wave attempts, 26 of 200 second-wave attempts and 26 of 207 third-wave attempts. These counts include retries. The first wave had very few unedited rows.

The weighted policy issued 2,853 guards, above the cardinality minimum in 41 attempts. The calculation keeps the observation and h fixed. Changing the actual guard count could change h, delivery order, subsequent decisions and final WT. These counts measure coverage requirements alone.

For Rollout-MPC the program observes the alternatives that actually enter `rollout_costs`. It delegates scoring to the original code. The 100 Medium three-wave workloads in 1A gave 295 scoring calls, each using eight shared duration samples. Of these, 230 compared five actions with two distinct schedules, four compared four actions with two schedules and 61 compared four actions with one schedule. Different guards can yield distinct actions on the same schedule. All episode outcomes were checked against the release.

For the search gate, the program compares the minimum start bound over every pending job with the minimum over greedy edits at the same observation. They coincided in 711 of 720 proposals. For the 55 searches with a recorded launch, it applies the same strict 5.5 ms test to the larger set, at the recorded launch time. This admits 54. The exception occurred on Hub, seed 35023, at 2 ms per unit in the final wave. Here 16 of 24 pending jobs were edited and the two bounds were 144.69 and 154.69 model units. Launch occurred at 150.866577 and software receipt at 153.0385035. The edited union therefore had 3.303 ms left. A failed gate on the full set need not imply that any service started. There is no second closed-loop policy run and no estimate of its WT.

## Reconstructing single-graph admission

In the 609 G decisions from Experiment 3A, `scope_checks.py` reconstructs both the admissible actions and the chosen action independently of the release's mode selector. It uses the original lower bounds and the network's raw scores. Let Q be the edited jobs whose lower bounds fall by the nominal prepare time with one guard, allowing the implementation tolerance. The single-resource pool M consists of the incumbent resources of jobs in Q with current weight below 10. In particular, an urgent descendant does not remove a nonurgent ancestor from this pool. The urgency signal propagated along precedence arcs enters a different feature.

For N pending jobs, the five mode features are 1, the number edited divided by N, the size of Q divided by N, the number of urgent jobs and their ancestors in Q divided by N, and the size of M divided by the total number of robots and stations. Each job counts at most once per feature. The network returns a matrix of mode coefficients and a score per resource. The log survival correction is zero here. The three modes, in order, are no request, one resource and a cover. The last two require M and Q to be nonempty, respectively. Evaluation uses the first legal maximum, including ties among resource IDs for a single request.

The check matches all 609 decisions. For a sensitivity check, let all early nonurgent jobs contribute resources to M. Retain Q for the other features and keep the scores and history fixed. This expands M in 155 attempts and changes the mode in 21, all from no request to one request. The alternative actions never enter the simulator. These counts describe a difference in selection rules, with no estimate of their effect on tardiness. Each G entry in `scope.json` contains the original pool, selected IDs, additional IDs and both mode indices under `gate`.

## Implementation boundaries

`event_cuts.py` checks the order of events 239 through 246 in the published Hub trace, one-pass dispatch in both executor implementations, and two deliberately different releases at the same timestamp. It also exercises the late-guard construction and contrasts two post-prepare contracts at the first dispatch. Holding station A alone prevents its edited job from starting but lets the proposed robot start an unchanged job at station B. Holding the full union prevents both starts. This example stops before commit.

`ordering.py` checks the simulator event order and the forecast's ready queues. In a two-job example, processing a completion before a simultaneous disturbance gives WT 0. Insertion order alone gives 5.2. In a three-job example, breaking forecast ties by job identifier changes the admission decision. In the final wave on Medium Balanced 32000, the recorded queue rule accepts at the first prepare. Breaking ties by identifier would reject there. The same script rebuilds the greedy proposal on the first snapshot, holding each prior assignment fixed when it compares the next role. In 23 of 128 role slots, the highest raw score and the highest score after the time penalties select different robots. See `ordering.json` for the counterexamples and the individual scores.

`numerical_checks.py` tests the original code on small constructed cases. In the first, one robot leaves a workstation when an outage is within the release tolerance. The next motion step can start a fraction of a tick early. The second job starts at 22.25, before the recorded lower bound of 22.2500000015. The controller proposes no change in this example. The script checks a hypothetical priority edit separately. The second example submits priority edits under both immediate and staged publication, with an unaffected task contributing either one million or ten million units of tardiness. The file `numerical.json` records these constructed cases separately from the replays.

The calendar case schedules two jobs on one station while a predecessor on another station runs until time 5. The first schedule forecasts completion of the due-at-one job at time 1. Advancing the other job in the ready queue puts that job at time 5 first. The predictor never fills the preceding gap. Completion of the due-at-one job moves to time 7, raising predicted WT from 0 to 6. The Python and C++ implementations both reject the proposal.

For a route update received at 2.5000000005 model units, subtracting the simulator tolerance before ceiling division by 0.25 produces tick 10. A strict ceiling gives tick 11. The former replaces the outgoing edge from cell 173 after its start. The latter preserves the edge to cell 174. Both paths pass the final conflict check, yet the urgent job starts at 5.0 and 5.5, respectively. This test uses a specified proposal. It only changes the rounding at the redirect calculation in the comparison run.

Independently, `scope_checks.py` replays the 80 Full episodes in Experiment 7. For each accepted redirect it compares the original cell sequence through the strict ceiling of the receipt time with the retained prefix and the first cell of the replacement. All 62 accepted updates in 32 episodes passed. The minimum time since the preceding tick was about 0.000305 model units. The 71 requests also include six drops and three deliveries without a route change. The `paths` entries in `scope.json` match the redirect receipts in the release.

The decision code compares `new_cost - old_cost <= 1e-9`. The original trace checkers use `new_cost <= old_cost + 1e-9`. At a cost of ten million the next binary64 value separates these expressions. The decision code rejects that increase. The original trace checker can flag this rejection as spurious. The reanalysis uses subtraction and checks both expressions at all 2,415 validation points in the two original 3A histories. None differed there.

Completing a cover checks membership for supplied lower bounds at the final count. Actual exclusion of starts additionally requires a conservative bound on every operation and uninterrupted grants. Release tests and the conversion from model time to a grid tick can both allow a slightly early transition. One final tolerance cannot bound accumulated early releases along a path. Nominal screens in the simulator should be distinguished from exact-time certificates.

In Experiment 3A the immediate control uses the G policy. It reconciles at receipt in a single simulator event with no added validation time. Direct-Atomic in Experiment 1A instead uses an ATC proposal. Releasing a hold or publishing at a different time can change which jobs are still pending at the next order. There are nine pairs with different urgent counts for the staged control and 48 for the immediate control. Equal counts alone do not establish identical urgent sets.

## At what point is search still possible?

The controller first constructs the graph, scores it, decodes the greedy plan and finds the edited jobs. It then reads the clock. To measure how the choice of timestamp matters, `verify_extra.py` matches all 720 bounds in `scope.json` to the recorded Anytime transactions by seed, layout, clock, wave and retry. At nominal observation, 160 greedy edit sets had more than 5.5 ms left. At decision start 123 still did. There were 55 actual launches after greedy decoding. The first two counts apply the test earlier on those same histories. They cannot predict outcomes of a different scheduling policy.

The receiver timestamp minus the origin, converted to milliseconds and reduced by `obs_to_install_ms`, gives the nominal observation time. We compare the absolute model-time bound multiplied by milliseconds per unit with each clock reading. Of 665 skips, 597 already had insufficient time at decision start. In the other 68 the margin crossed the threshold by decision end. For skips the log gives an interval for the read. It gives an exact start for launches.

## Which plans changed during search?

`clock_checks.py` replays all 240 Anytime episodes at the 720 recorded INSTALL times. It uses the original weights, greedy decoder, candidate sampler and admission routine. Each response has a recorded wave, retry and receiver timestamp. The release records which searches ran and their start and end times. It does not record each intermediate clock read. We condition on the recorded triggers. For each search, the reconstruction evaluates the 2 ms eligibility test for the same cost ranking at both ends of the interval. Both endpoints select the same index in all 55 cases. For any candidate, time remaining can only decrease. A better-ranked alternative that failed at the start cannot pass later. The selected alternative, if any, still passes at the end.

The replay checks the union of edited jobs and its deadline, the absence of starts on that union through receipt, the receipt order, the resulting WT, urgent count, OT, commit and abort counts, resource times and makespan. In `clocks.json`, `position` indexes the original batch of candidates with zero for the greedy plan. The other columns list the rows that differ from the greedy plan, those whose teams differ and the number of proposed edits overtaken by service at prepare. Sixteen returned plans differ from greedy, eleven change teams, and 22 searches have at least one started edit by prepare. The last count concerns the returned plan relative to the incumbent. It can include a search that kept the greedy plan. These are reconstructions from the recorded responses. There is no new wall-clock measurement.

The same script recreates the six first-wave inputs to the 1,000-robot standalone validator profile. The priority of row i becomes i modulo 16. Each validator processes one warm-up call and five repetitions. The packed candidate is available at the start of 27 of 30 calls with a reused tuple and none with a fresh equal tuple. Both tracks return the same decisions and costs as the Python implementation. These counts describe identity-based reuse. The timing data remain those of the original profile.

## Timing and quality at 250 robots

For each zone count in Table 8, `zone_inputs` in `verify_extra.py` joins 30 Zone-G logical simulations to the corresponding 30 first-wave inputs in the timing file by layout and seed (34300 through 34314). There are five calls per input for each device. It checks the per-input medians before taking the median of all 150 calls on that device. The one-zone case retains the zoned implementation and its global forecast. The original episodes supply WT and OT. Timing a GPU call on the first observation does not measure the quality of an entire GPU-controlled episode. For Table 7 the default Zone-G profile uses ten inputs at this scale, alternating layouts over seeds 34300 through 34309, with five calls each.

In the six-zone experiment, the ratio comparisons form a family of 18 tests. The four target shares of cross-zone arcs yield six pairs of density levels in each of two layouts and six pooled contrasts. From 0% to 55% the adjusted p values are 0.02747 on Hub, 0.63721 on Balanced and 0.02747 pooled. Only the first two answer the layout-specific question.

In the default scaling experiment, compare Zone-G with single-graph G by layout on seeds 34000 through 34014. These logical-clock inputs are separate from the timing sample. Mean WT rose by 6,694 on Balanced (all 15 pairs, 95% interval [4,342, 9,339], adjusted p = 0.00970) and fell by 18,818 on Hub (11 of 15 pairs, interval [−40,778, 977], adjusted p = 1.000). Urgent counts differed in 17 of the 30 pairs. This comparison includes changes to team selection, decoding and validation. The Zone-G sweep with one zone retains a different implementation from single-graph G.

## Configured and realized packet loss

Among the 2,700 episodes with bounded leases in 4A and 4B, 2,400 had a positive configured loss probability. The send logs show at least one dropped packet in 603 independent-loss, 506 burst-loss and 574 clock-offset episodes. These groups are disjoint. The 1,683 affected episodes and the 1,017 others all completed without protocol deadlock. Filter out `naive_unbounded` and compare `drop` with the realized count `dropped`. The five bounded methods have distinct request patterns.

## Multiple comparisons for the scale and aisle results

The `families` function in `verify_extra.py` uses the release's `supplementary/check_contrasts.py` to reconstruct all WT contrasts in these two experiments from their CSV files. It checks the seed-level differences, signed-rank probabilities and intervals, then verifies the Holm correction over the finite raw probabilities for each experiment separately. The scaling family has 307 tests. The narrow-aisle family has 75, covering all 15 policy pairs in four cells and in the pooled comparison. For Full versus No-Redirect, only the pooled difference passes at 0.05 (raw p = 0.0002823, adjusted p = 0.01553). The Medium Balanced cell has raw p = 0.004883 and adjusted p = 0.25391. Restricting correction to the five Full versus No-Redirect comparisons would change that decision.

## Reconstructing ties

`rates.csv` links each rate comparison to its zero-based position in the release's statistics file. Counts reconstruct exact fractions. Where only an urgent count and a proportion are stored, the unique integer numerator is recovered by rounding their product and checking the original quotient. The script takes paired differences and seed means as rational numbers. It assigns midranks to equal magnitudes including zeros, enumerates the signed-rank distribution by integer dynamic programming for the nonzero differences and applies Holm adjustment within each experiment and endpoint. Exact probabilities are converted to floating point only for output. The original columns remain available beside the recomputed ones. Empty comparisons do not enter the adjustment. `rates.json` lists all changes in decisions at 0.05. Continuous outcomes retain recorded precision.

`verify_extra.py` checks the paired control and teacher summaries against their input rows, the admission ledger, local interventions and their final WT values, the reconstructed trigger list, the cache counts, the urgent-job and lease-cost means, the correspondence between recorded and issued leases, the layout means, live search counts and rate comparisons used in the text. Its optional reranking rebuilds the rate files from source. For an independent check of the underlying policy choices and hypothetical actions, rerun the CPU scripts above.

## Controlled closed-loop mechanism separation and wave-by-wave audit

The following three files document the controlled runs.

- `controlled_mechanisms.py`: portable pure-CPU controlled closed-loop script running seven arms (`strict`, `prio_only`, `filter_only`, `reconcile`, `reconcile_guard`, `reconcile_frontier`, `immediate`) across three initial-schedule / deterministic-planner regimes (`random_init` with `Calendar`, `calendar_init` with `Calendar`, and `atc_calendar_init` with localized `ATC`) on the 200 Experiment 3A workloads (50 seed blocks `32000`–`32049`, 4,200 audited episodes total; 600 overlapping runs verified against frozen `scope.json` to `<1e-9`) under identical timing (`c=0.55`, `g_a=0.075`, `w_wait=0.85`, `delta_phase=0.5`, 4 retries) and identical forecast checks (Eq. (6), except `filter_only`). It also extracts wave-by-wave edit scopes from `supplementary/start_audit.csv` and `scope.json` and verifies resource hold durations for the Medium Hub seed `36005` wave-0 timeline from `data/case_study/medium_hub_36005_coguard2_full.json`.
- `controlled_mechanisms.json`: machine-readable summary, including per-arm means, 10,000-draw seed-block bootstrap 95% intervals, exact two-sided Pratt signed-rank p-values, wave-by-wave admission breakdowns, and provenance metadata (zero safety, occupancy, precedence, or guard violations across all 4,200 episodes).
- `controlled_mechanisms.csv`: episode-level table for all 4,200 controlled runs.

To reproduce from the root of a disposable copy of the replication release (tag `paper-20261227`) with `$CHECKS` pointing to this unpacked archive and outputs written to a new directory `$OUT`:

```bash
COGUARD_OUTPUT="$OUT" python3 -B "$CHECKS/controlled_mechanisms.py"
cmp "$OUT/controlled_mechanisms.csv" "$CHECKS/controlled_mechanisms.csv"
```
