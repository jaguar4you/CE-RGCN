# CE-RGCN

## Context-Enhanced Relational Graph Convolutional Network

This repository contains the source code, experimental configurations, datasets, evaluation pipelines, and reproducibility artifacts for CE-RGCN.

The repository supports knowledge graph completion experiments with relation-aware graph neural networks and embedding-based models, including the proposed CE-RGCN architecture and comparative baselines.

---

## 1. Experimental Environment

The experiments were validated under the following environment:

- Operating System: Windows 11
- Python: 3.13.12
- PyTorch: 2.12.0+cu130
- CUDA: 13.0
- GPU: NVIDIA GeForce RTX 5090
- GPU Memory: approximately 31.84 GB

CUDA availability and model smoke tests were verified before the benchmark experiments.

---

## 2. Dataset

The benchmark knowledge graph contains:

- Entities: 1,923
- Relations: 23
- Total triples: 12,573
- Training triples: 10,059
- Validation triples: 1,257
- Test triples: 1,257

The benchmark additionally contains relation-family information used for relation-aware analysis and topology-oriented evaluation.

The main experiments use five benchmark seeds:

```text
101, 211, 307, 401, 503
```

Each benchmark seed is evaluated with two independent training seeds:

```text
17, 43
```

This produces 10 paired runs per model.

---

## 3. Evaluated Models

The integrated benchmark includes the following models:

1. TransE
2. DistMult
3. ComplEx
4. RotatE
5. R-GCN
6. CompGCN
7. ConvE
8. TuckER
9. CE-RGCN
10. CE-RGCN-B
11. NBFNet

CE-RGCN and CE-RGCN-B are evaluated together with standard embedding-based, convolutional, and relational graph neural network baselines.

---

## 4. Experimental Protocol

The principal benchmark uses paired evaluation across identical benchmark and training seeds.

For the core benchmark models, hyperparameter configurations are selected before the final paired evaluation. Hyperparameter search uses 20 trials per applicable model.

The main evaluation reports standard filtered knowledge graph completion metrics including:

- Mean Reciprocal Rank (MRR)
- Hits@1
- Hits@3
- Hits@10

Relation-family-level metrics and additional statistical analyses are also generated.

Statistical evaluation includes paired comparisons, Wilcoxon signed-rank tests, bootstrap confidence intervals, and effect-size analysis where applicable.

---

## 5. CE-RGCN Initialization

CE-RGCN uses a ComplEx-based warm-start mechanism.

The identity-start implementation was explicitly validated at epoch zero. The initialization diagnostics confirmed zero discrepancy between the transferred ComplEx representation and the corresponding CE-RGCN initialization state.

The implementation also includes CE-RGCN-B as a reduced-capacity variant for capacity-oriented comparison.

---

## 6. NBFNet

NBFNet is included as an additional path-based knowledge graph reasoning baseline.

The NBFNet integration is located under:

```text
third_party/NBFNet-PyG
```

The NBFNet-PyG source tree required by the experimental pipeline is bundled under the third-party directory. Git metadata may not be present in the release package.

The CE-RGCN repository includes compatibility code for running NBFNet under the Windows, Python 3.13, CUDA 13.0, and RTX 5090 environment used for the experiments.

Important NBFNet-related source files include:

```text
src/23_nbfnet_hpo.py
src/24_nbfnet_main_paired.py
src/nbfnet_bkg_adapter.py
```

### NBFNet hyperparameter optimization

```powershell
python .\src\23_nbfnet_hpo.py
```

The selected configuration is written under:

```text
results/nbfnet_hpo/
```

### NBFNet paired main evaluation

```powershell
python .\src\24_nbfnet_main_paired.py
```

The 10 paired NBFNet runs are stored under:

```text
results/nbfnet_main_paired/
```

---

## 7. Main Result Directories

Major result directories include:

```text
results/main_converged/
results/hpo_converged/
results/final_main/
results/final_statistics/
results/nbfnet_hpo/
results/nbfnet_main_paired/
results/nbfnet_integrated_statistics/
results/set_retrieval_preflight/
results/set_retrieval_evaluation_v2/
results/topology_preflight/
results/topology_evaluation/
results/capacity_matched_controls/
results/capacity_overfit_audit/
results/convergence_audit/
results/mechanism_v2/
```

Run directories contain metrics and, where available, configurations, training
histories, and provenance records. **The archive excludes trained model checkpoints.**
Checkpoint paths in CSV and JSON files identify the inputs used for each run.

Representative result artifacts include:

```text
metrics.json
config.json
training_history.json
replicate_manifest.json
aggregate_metrics.csv
aggregate_family_metrics.csv
run_level_metrics.csv
run_level_family_metrics.csv
pairwise_tests.csv
completeness.csv
```

---

## 8. Integrated Statistical Analysis

Integrated statistics can be regenerated from the repository root with the provided PowerShell analysis script:

```powershell
& .\scripts\02_recompute_integrated_statistics.ps1
```

The statistical pipeline aggregates paired model runs and regenerates the principal comparison tables used for analysis.

---

## 9. Set-Retrieval Evaluation

The repository also contains a deterministic inference-only set-retrieval evaluation pipeline.

The release package preserves the validated set-retrieval evaluation artifacts. The training-workspace batch launcher is not required for inspecting the released results.

To repeat the set-retrieval evaluation, supply the corresponding checkpoints
separately. The preflight step checks these inputs before evaluation.

Representative preflight outputs include:

```text
results/set_retrieval_preflight/query_audit.csv
results/set_retrieval_preflight/checkpoint_audit.csv
results/set_retrieval_preflight/metric_consistency.csv
results/set_retrieval_preflight/protocol.json
```

---

## 10. Additional Analyses

The repository contains supporting experiments for:

- Warm-start ablation
- Embedding drift analysis
- Layer-wise and effective-operator drift
- Capacity-matched controls
- Overfitting diagnostics
- Topology perturbation
- Shared-neighbor diagnostics
- Set-retrieval evaluation
- Relation-family analysis

These experiments are separated from the primary paired benchmark so that the principal model comparison and the mechanism-oriented analyses can be reproduced independently.

---

## 11. Reproducibility

All commands should be executed from the repository root unless otherwise specified.

For reproducibility, keep the benchmark seeds, training seeds, dataset split, selected hyperparameters, and evaluation protocol unchanged when reproducing the reported results.

The archived result directories contain the configurations and run-level outputs required to audit the reported aggregate statistics.

### Checking the cross-schedule comparison in Table 5

The third row compares CE-RGCN-B with ComplEx continued under the full CE-RGCN
schedule. Neither continuation schedule was independently tuned for ComplEx.
You can verify this comparison from the [run-level results](results/continued_complex_equal_budget/run_level_results.csv)
without loading a checkpoint.

1. Pair rows by `benchmark_seed` and `training_seed`. Each pair has one row for each value of `target_model`.
2. For each pair, compute `target_ce_mrr` (the `CE-RGCN-B` row) minus `continued_complEx_mrr` (the `CE-RGCN` row).
3. Average the two differences within each benchmark graph. Use these five graph means to count graph wins and losses.

CE-RGCN-B achieves higher MRR in 9 of the 10 paired runs and a higher mean MRR
on each of the five graphs. The mean difference is **+0.0178**. The 95%
percentile bootstrap interval is **[+0.0110, +0.0234]**. To compute the interval,
resample the five graph means with replacement 100,000 times using the Python
standard library (random seed 20261218). For each sample, take the mean of the
five draws. Use the 2.5th and 97.5th percentiles of the resulting means.

See the [additional experiments guide](docs/ADDITIONAL_EXPERIMENTS.md) for
the continuation controls, random-initialization experiments, and tie audits.

### How to cite this package

If you used **version 1.1.0**, cite the software using the metadata in [CITATION.cff](CITATION.cff).
The [changelog](CHANGELOG.md) lists the experiments included in this version.

The Zenodo DOI listed for **version 1.0.1** applies only to that release,
published on 8 December 2026. The additional analyses are part of version 1.1.0.

---

## 12. Third-Party Software

NBFNet-PyG is third-party software and remains subject to its original license and attribution requirements.

Users redistributing or modifying third-party components should review the corresponding license files included with those components.
## Additional Experiments in v1.1.0

Version 1.1.0 extends the experimental artifacts with
additional controlled comparisons, initialization diagnostics,
and ranking-protocol analyses.

### Additional experimental artifacts

| Analysis | Source | Archived results |
|---|---|---|
| Native ranking and graph-level reanalysis | `src/20_postreview_reanalysis_native.py` | `results/postreview_reanalysis_native/` |
| Schedule-matched continued ComplEx | `src/21_continued_complex_equal_budget.py` | `results/continued_complex_equal_budget/` |
| Validation-tuned random initialization | `src/22_random_init_cergcnb_tuning.py` | `results/random_init_cergcnb_tuned/` |
| NBFNet realistic-tie evaluation | `src/24_nbfnet_realistic_tie_audit_v2.py` | `results/nbfnet_realistic_tie_audit/` |

The additional result directories contain 128 CSV and JSON
files, including experiment protocols, aggregate statistics,
paired comparisons, and available training histories.

The original benchmark data and shared model implementations
are retained.

### Statistical analysis

The experimental design consists of five benchmark seeds
(101, 211, 307, 401, and 503), with two training seeds
(17 and 43) per benchmark.

The two training runs associated with the same benchmark
are treated as repeated measurements rather than independent
benchmark instances.

Graph-level paired differences are obtained by averaging
the training-seed differences within each benchmark.
Graph-cluster bootstrap intervals are reported as descriptive
uncertainty estimates.

Run-level paired statistics are retained as supplementary
sensitivity analyses and should not be interpreted as
independent graph-level evidence.

### Public experiment launchers

Run the following commands from the repository root:

```powershell
.\scripts\03_postreview_reanalysis.ps1
.\scripts\04_continued_complex.ps1
.\scripts\05_random_init_cergcnb.ps1
.\scripts\06_nbfnet_tie_audit.ps1
```

These commands execute internal utility self-tests only.

Full experiment execution requires the `-Run` option and
the relevant trained checkpoints or comparison artifacts.
For example:

```powershell
.\scripts\04_continued_complex.ps1 `
    -Run `
    -Device cuda `
    -ResultsDir ".\recomputed_results\inputs\results"
```

An explicit Python executable can be selected using the
`-Python` parameter.

Recomputed outputs are written to `recomputed_results/`
by default, separately from the archived result files.

### Scope of reproducibility

The repository provides benchmark data, model implementations,
experiment utilities, archived numerical results, and
available configuration and training-history files.

Binary model checkpoints are not included in this release.
Checkpoint-dependent analyses require compatible checkpoints
generated by the corresponding training procedures or
obtained separately.

Passing the utility self-tests establishes basic software
functionality but does not establish end-to-end experimental
reproduction.

The schedule-matched continuation experiments control selected
training settings. They do not establish equal computational
cost or an independently optimized continuation baseline.

For detailed protocols and execution requirements, see
[Additional Experiment Documentation](docs/ADDITIONAL_EXPERIMENTS.md).

## Previous Archived Release (v1.0.1)

The reproducibility package corresponding to release 1.0.1 is permanently archived on Zenodo.

**DOI:** [10.5281/zenodo.24966426](https://doi.org/10.5281/zenodo.24966426)

**Archived version:** 1.0.1

For reproducibility-sensitive citations, use this version-specific DOI to refer to the exact archived experimental artifact.

## Reading the archived experiment paths

Run the analysis scripts from the repository root. The default dataset directory is `data`.
The prefix `results/` in the archived CSV and JSON files records where a run came from.
For example, `results/main_converged/` refers to `main_converged/` under the training results directory.

The archive excludes model checkpoints. To rerun an analysis, supply the corresponding
training results and checkpoints through `-ResultsDir` in PowerShell or `--results-dir` in Python.
The example directory `recomputed_results/inputs/results` represents a local copy of those inputs.
When calling Python directly, use `--out` to write to a separate directory under
`recomputed_results/` and preserve the archived summaries.
