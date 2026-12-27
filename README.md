# CoGuard 2.0: Reconciliation and partial commitment for robot fleet schedule repair

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · The State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, Zhejiang University, Hangzhou 310027, China

This repository contains the code, frozen checkpoints, measurements, post-hoc reanalysis checks and publication figures for reproducing the experiments in our *Journal of Systems Architecture* manuscript.

In the [Hub simulation](figures/fig01_repair.pdf), the coordinator proposed 53 schedule edits. Two affected jobs started before the proposal arrived and a third started before validation. The executor restored their original priorities and kept the other 50 edits. One reassigned two moving robots. Their [route updates](figures/fig09_routes.pdf) took effect later.

[Runtime architecture](figures/fig02_runtime.pdf) · [Which starts to protect](figures/fig03_frontier.pdf) · [Search and lease deadlines](figures/fig04_clocks.pdf) · [Reproduction guide](supplementary/REPRODUCIBILITY.md) · [Post-hoc reanalysis](supplementary/reanalysis/README.md)

The [4,200 controlled episodes](supplementary/reanalysis/controlled_mechanisms.csv) compare seven execution rules on 200 workloads under three initialization and planning settings. With calendar initialization and local ATC, reconciliation lowered mean weighted tardiness by 1,034.3 units relative to strict validation. Early holds required more reserved time without a clear additional reduction in tardiness. Immediate publication remained competitive when the execution rules permitted it. The [reanalysis guide](supplementary/reanalysis/README.md) identifies overlaps with the original replays.

Release tag for this paper: `paper-20261227`.

## Check the release

From the repository root, use Python 3.12 with NumPy and assertions enabled. Run these checks before rebuilding any figures.

```sh
python3 -B verify_artifact.py
python3 -B supplementary/check_contrasts.py
python3 -B supplementary/reanalysis/verify_extra.py --rerank
```

The first command checks the [file hashes](SHA256SUMS), checkpoint size, selected results, timing records, [attempt counts](supplementary/start_audit.csv), figure inventory and finite examples. The second reconstructs all 75,536 statistical comparisons from the archived tables. The third verifies the [post-hoc reanalysis](supplementary/reanalysis/README.md) controls, replay checks and exact rate rankings. None of the three commands requires a GPU. The [guide](supplementary/REPRODUCIBILITY.md) maps all 9 main figures, 2 supplementary figures and 9 tables to their sources and gives commands for five CPU examples, replay audits, training and a fresh Linux run.

## What the experiments show

| Question | Findings in these workloads |
|---|---|
| [How often did partial repairs succeed?](figures/fig05_admission.pdf) | With forced protection, reconciliation admitted 600 of 607 attempts. Of those 600 commits, 409 retained only part of the proposal. A strict check with the same predicted cost test would have admitted 191. |
| [What did selective protection save?](data/exp3_ablation_episodes.csv) | Across 200 workloads, the greedy policy (G) reduced mean hold cost from 147.0 to 79.7 resource-time units relative to forced protection. Its mean episode commit rate was 99.1%. |
| [Which schedule performed better?](figures/fig06_schedule.pdf) | Across 600 matched workloads, G lowered mean weighted tardiness by 826.1 relative to Direct-Atomic. Direct-Atomic finished a larger fraction of urgent jobs on time, 56.5% versus 48.2% for G. |
| [What happened under packet loss?](figures/figS1_wireless.pdf) | Five bounded-lease policies recorded zero protocol deadlocks in 2,700 episodes. The [adaptive replay](supplementary/audit_adaptive.py) found five incomplete candidate covers in 5,700 evaluations. The policy selected none of them. |
| [How much search time remained?](figures/fig07_margins.pdf) | Anytime ran 55 optional searches in 50 of 240 two-process Linux episodes. The smallest margin at software receipt was +1.20 ms. |
| [What did zoning cost?](figures/figS2_partition.pdf) | At 1,000 robots, [one Zone-G proposal and check](figures/fig08_compute.pdf) took a median 52.22 ms on CPU and 30.05 ms with GPU inference. On Hub, Zone-G had 8.6% higher mean weighted tardiness than global ATC. |
| [Did route changes help?](figures/fig09_routes.pdf) | Enabling redirection reduced mean weighted tardiness by 283.8 across all 80 matched narrow-aisle simulations. In the opening Hub case it raised tardiness by 6.4. |

The [archive](data/) contains 29,210 held-out episodes and 5,210 isolated timing repetitions. Only the two-process study advances execution on a live operating-system clock. The narrow-aisle simulations use a logical clock.

## Cite the replication materials

```bibtex
@misc{wang2026coguard2,
  title  = {{CoGuard 2.0: Reconciliation and partial commitment for robot fleet schedule repair}},
  author = {Wang, Zixi and Wu, Weimin},
  year   = {2026},
  note   = {Research software and evaluation data accompanying the Journal of Systems Architecture manuscript},
  url    = {https://github.com/perceptie/coguard-cyber-physical-fleet-repair}
}
```

[MIT license](LICENSE)
