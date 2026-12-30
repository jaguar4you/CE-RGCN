# Additional Experiment Documentation

## 1. Purpose

This document describes the additional experimental
artifacts distributed with CE-RGCN v1.1.0.

The analyses examine ranking conventions, identity-start
initialization, continued optimization, initialization
sensitivity, and graph-level statistical variability.

## 2. Execution environment

The additional experiment utilities and their PowerShell
launchers were validated using the following environment:

| Component | Version |
|---|---|
| Operating system | Windows |
| Python | 3.13.18 |
| PyTorch | 2.12.0+cu130 |
| CUDA runtime | 13.0 |
| PyTorch Geometric | 2.8.1 |
| GPU | NVIDIA GeForce RTX 5090 |

Consult the repository requirements and environment
documentation before executing the experiments.

## 3. Experimental units

The evaluation uses five benchmark seeds:

- 101
- 211
- 307
- 401
- 503

Each benchmark is evaluated with training seeds 17 and 43.

The development benchmark uses seed 701 and is separated
from the five evaluation benchmarks.

The ten benchmark-training combinations are not treated
as ten independent graph instances.

## 4. Native ranking and graph-level reanalysis

Source:

`src/20_postreview_reanalysis_native.py`

Archived results:

`results/postreview_reanalysis_native/`

This analysis examines native ranking conventions,
relation-family metrics, epoch-zero identity, refinement
behavior, and graph-level paired differences.

The realistic rank is the arithmetic mean of the
optimistic and pessimistic ranks.

Self-test:

```powershell
.\scripts\03_postreview_reanalysis.ps1
```

Full execution:

```powershell
.\scripts\03_postreview_reanalysis.ps1 -Run -Device cuda
```

Compatible native-model checkpoints are required for
checkpoint-dependent evaluation.

## 5. Schedule-matched continued ComplEx

Source:

`src/21_continued_complex_equal_budget.py`

Archived results:

`results/continued_complex_equal_budget/`

The continuation experiments initialize ComplEx from the
corresponding pretrained checkpoint and continue
optimization using the selected training schedule
associated with each CE-RGCN variant.

These comparisons help distinguish improvements associated
with residual graph refinement from improvements obtainable
through continued optimization.

The continuation schedules are not independently optimized
ComplEx hyperparameter configurations.

Schedule matching does not imply identical wall-clock time,
floating-point operation counts, or computational cost.

Self-test:

```powershell
.\scripts\04_continued_complex.ps1
```

Full execution:

```powershell
.\scripts\04_continued_complex.ps1 -Run -Device cuda
```

The corresponding pretrained ComplEx checkpoints are required.

## 6. Validation-tuned random initialization

Source:

`src/22_random_init_cergcnb_tuning.py`

Archived results:

`results/random_init_cergcnb_tuned/`

The random-initialization experiment evaluates CE-RGCN-B
without pretrained ComplEx initialization.

Hyperparameter selection is performed on the development
benchmark using validation performance.

The selected configuration is subsequently evaluated
across the five evaluation benchmarks and two training
seeds per benchmark.

The archived development trials, selected configuration,
training histories, and paired results document the
selection and evaluation procedures.

Self-test:

```powershell
.\scripts\05_random_init_cergcnb.ps1
```

Full execution:

```powershell
.\scripts\05_random_init_cergcnb.ps1 -Run -Device cuda
```

Although the random-initialization model does not require
a pretrained embedding for initialization, the complete
paired-analysis utility may require existing comparison
artifacts.

## 7. NBFNet realistic-tie evaluation

Source:

`src/24_nbfnet_realistic_tie_audit_v2.py`

Archived results:

`results/nbfnet_realistic_tie_audit/`

This analysis evaluates NBFNet using realistic-tie ranking
and reports aggregate and relation-family metrics.

The evaluation requires the bundled NBFNet implementation,
compatible dependencies, and trained NBFNet checkpoints.

Self-test:

```powershell
.\scripts\06_nbfnet_tie_audit.ps1
```

Full execution:

```powershell
.\scripts\06_nbfnet_tie_audit.ps1 -Run -Device cuda
```

## 8. Statistical interpretation

Graph-level paired differences are computed by averaging
the two training-seed differences within each benchmark.

The graph is the primary experimental unit.

The default graph-cluster bootstrap configuration is:

| Parameter | Value |
|---|---:|
| Number of benchmark clusters | 5 |
| Training runs per cluster | 2 |
| Bootstrap resamples | 100000 |
| Bootstrap seed | 20261218 |

Bootstrap intervals are descriptive uncertainty estimates.

With five nonzero paired graph-level differences, the
smallest attainable exact two-sided Wilcoxon signed-rank
p-value is 0.0625.

Consequently, the graph-level Wilcoxon analysis cannot
establish statistical significance at the conventional
0.05 threshold.

Run-level statistics are supplementary sensitivity analyses
and should not be treated as independent graph-level tests.

## 9. Capacity-matched controls

The existing paired-run data are available at:

`results/capacity_matched_controls/statistics/capacity_control_paired_runs.csv`

Graph-level win/loss counts can be obtained by averaging
the paired differences across training seeds within each
benchmark.

Capacity-matched comparisons are descriptive auxiliary
analyses. Parameter-count matching does not imply identical
optimization dynamics or computational requirements.

## 10. Launcher parameters

| Parameter | Description |
|---|---|
| `-Python` | Python executable |
| `-DataRoot` | Benchmark dataset directory |
| `-ResultsDir` | Existing training-result directory |
| `-OutputDir` | New output directory |
| `-Device` | auto, cpu, or cuda |
| `-Bootstrap` | Number of bootstrap resamples |
| `-BootstrapSeed` | Bootstrap random seed |
| `-Run` | Execute the full experiment |

Without `-Run`, the launchers perform utility self-tests only.

The default output directory is under `recomputed_results/`.

## 11. Checkpoint requirements

Binary checkpoints are intentionally excluded from the
public archive.

For checkpoint-dependent analyses, researchers must first
obtain compatible checkpoints using the corresponding
training implementations and experimental configurations.

Alternatively, an existing compatible training-result
directory can be supplied:

```powershell
.\scripts\03_postreview_reanalysis.ps1 `
    -Run `
    -Device cuda `
    -ResultsDir ".\recomputed_results\inputs\results"
```

The required directory structure and checkpoint formats
must match the corresponding experiment utility.

Archived CSV and JSON files can be inspected without
executing model training.

## 12. Validation scope

The release preparation included:

- SHA-256 comparison of 36 benchmark data files.
- Shared source compatibility checks.
- SHA-256 verification of 128 additional result files.
- Python syntax validation.
- Shared module interface validation.
- Four Python utility self-tests.
- Four Python CLI checks.
- Four PowerShell syntax checks.
- Four launcher self-tests.

These checks do not constitute a complete end-to-end
reproduction of the archived experimental results.

## Reading the archived experiment paths

Run the analysis scripts from the repository root. The default dataset directory is `data`.
The prefix `results/` in the archived CSV and JSON files records where a run came from.
For example, `results/main_converged/` refers to `main_converged/` under the training results directory.

The archive excludes model checkpoints. To rerun an analysis, supply the corresponding
training results and checkpoints through `-ResultsDir` in PowerShell or `--results-dir` in Python.
The example directory `recomputed_results/inputs/results` represents a local copy of those inputs.
When calling Python directly, use `--out` to write to a separate directory under
`recomputed_results/` and preserve the archived summaries.
