# CoGuard 2.0

**Repairing robot fleet schedules while execution continues**

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · Zhejiang University

A team can start a long job in the time it takes a coordinator to change its priority. CoGuard asks which starts still need protection, then checks which changes remain useful after the executor has moved on. The coordinator proposes a schedule. The executor owns service history and commits the surviving edits.

[Opening scenario](figures/fig1_scenario_jsa.pdf) · [Architecture](figures/fig2_architecture_jsa.pdf) · [Transaction protocol](figures/fig3_protocol_jsa.pdf) · [Reproduction guide](supplementary/REPRODUCIBILITY.md)

## Read the evidence

| Question | Result in the released workloads | Source |
|---|---|---|
| What survives a concurrent start? | With forced frontier coverage, changing the validator raises the mean per-episode commit rate from 17.1% to 99.4%. Selective admission then reduces mean restriction time from 147.0 to 79.7. | [Admission ablations](data/exp3_ablation_episodes.csv) · [Scheduling contrasts](figures/fig4_benchmark.pdf) |
| What if a message never arrives? | Five bounded-lease policies record zero protocol deadlocks in 2,700 episodes, including 2,400 with positive loss. | [Wireless recovery](figures/fig5_wireless.pdf) |
| How long can search run? | Across 55 gated searches on two Linux processes, the smallest margin at software receipt is 1.20 ms. | [Paired margins](figures/fig6_live_clock.pdf) |
| What does zoning cost? | At 1,000 robots the median for a Zone-G proposal and one check is 52.22 ms on CPU and 30.05 ms on the GPU path. Hub tardiness is 8.6% above global ATC. | [Hardware profile](figures/fig7_hardware.pdf) · [Partition choices](figures/fig8_partition.pdf) |
| Can a robot change course? | In the coupled simulation, Full reduces weighted tardiness by 283.8 on average across 80 matched cases relative to disabling redirection. | [Route changes](figures/fig9_rerouting.pdf) · [Representative traces](data/case_study/) |

The strict ablation changes the entire validation rule, including the forecast check. Timing samples, live Linux processes and simulated motion are separate experiments. The [guide](supplementary/REPRODUCIBILITY.md) maps the figures and tables to the original experiment identifiers and explains the comparisons.

The [adaptive replay](supplementary/audit_adaptive.py) detected five incomplete candidate covers in 5,700 evaluations. None was selected. [Completing the candidate sets](supplementary/checked_cover.py) changed zero decisions across the 1,240 adaptive-lease episodes.

## Verify the release

From the repository root, use Python with NumPy and assertions enabled.

```sh
python3 verify_artifact.py
```

This checks the [file hashes](SHA256SUMS), the selected model's parameter count, headline results and [finite examples](supplementary/finite_witnesses.py). The archive includes 29,210 held-out episodes, 5,210 profiling repetitions and 75,536 statistical contrasts. [Five v2 checkpoints](checkpoints/) and the [legacy control](hgat_repair_v1/) support replay. The [source tree](code/) contains the scheduler, motion simulator, native validator and tests.

For a CPU replay, the Linux hardware campaign or the editable PowerPoint and Blender sources, follow the [step-by-step guide](supplementary/REPRODUCIBILITY.md). Redraw the six data figures in a working copy with NumPy, pandas and Matplotlib.

```sh
python3 figures/build_results.py
```

## Citation

```bibtex
@misc{wang2026coguard2,
  title  = {{CoGuard 2.0}: Repairing robot fleet schedules while execution continues},
  author = {Wang, Zixi and Wu, Weimin},
  year   = {2026},
  note   = {Research software and evaluation data},
  url    = {https://github.com/perceptie/coguard-cyber-physical-fleet-repair}
}
```

[MIT license](LICENSE)
