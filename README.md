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

Individual runs contain configuration, metric, training-history, checkpoint, and provenance information as applicable.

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

The preflight stage validates the required artifacts and checkpoints before evaluation.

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

---

## 12. Third-Party Software

NBFNet-PyG is third-party software and remains subject to its original license and attribution requirements.

Users redistributing or modifying third-party components should review the corresponding license files included with those components.
## Archived Release and DOI

The reproducibility package corresponding to release 1.0.1 is permanently archived on Zenodo.

**DOI:** [10.5281/zenodo.24966426](https://doi.org/10.5281/zenodo.24966426)

**Archived version:** 1.0.1

For reproducibility-sensitive citations, use this version-specific DOI to refer to the exact archived experimental artifact.
