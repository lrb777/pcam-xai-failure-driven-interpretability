# Failure-Driven Interpretability in PCam Classification

This repository is the submission-ready code companion to the MSc project
**“Failure-Driven Interpretability in Patch-Level Histopathology Classification:
A PCam Study of ResNet-50 and ViT-B/16.”** It contains the implementation,
configurations, tests, figure scripts and archived result tables used to support
the final report.

## Scope

The project compares ResNet-50 and ViT-B/16 on the image-level PatchCamelyon
(PCam) binary classification task. It separates predictive discrimination,
explanation faithfulness and error-focused intervention. It does **not** claim
medical correctness of model-highlighted regions, patient- or slide-level
generalisation, external validation, or a new explanation algorithm.

The reported analyses include:

- matched model training and fixed-holdout predictive comparison;
- frozen-representation classifier-head diagnostics;
- Rollout, Transformer Attribution, LeGrad, ViT Grad-CAM and Patch Occlusion;
- matched-random deletion, agreement, target-switch and sanity analyses; and
- predicted-class hotspot intervention on fixed ResNet-correct/ViT-wrong cases.

## Repository contents

- `src/`: code used for training, explanations, diagnostics and intervention.
- `configs/`: final experiment configurations. Paths are package-relative.
- `tests/`: unit and regression tests for the submitted implementation.
- `results/`: archived, compact tables and reports supporting manuscript values.
- `figures/scripts/`: scripts that render the reported result figures from
  archived tables; Figure 4 additionally needs the original PCam images and
  archived attribution maps, which are deliberately not redistributed here.
- `figures/source_data/`: panel-level source-data tables and provenance records.
- `docs/`: data-access, scope and reproducibility notes.

## Quick start

The tests do not require PCam images or trained weights.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pytest -q
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) before attempting a
full analysis. Full reruns require the original PCam dataset and the two trained
checkpoints. These artifacts are not included in the Git repository.

## Reproducing archived figures

The following scripts render from the included result tables and do not refit
models or recompute bootstrap statistics:

```powershell
.\.venv\Scripts\python.exe .\figures\scripts\figure1_holdout_auc.py
.\.venv\Scripts\python.exe .\figures\scripts\figure2_head_diagnostic.py
.\.venv\Scripts\python.exe .\figures\scripts\figure3_rollout_faithfulness.py
.\.venv\Scripts\python.exe .\figures\scripts\figure5_counterfactual_outcomes.py
```

## Data, checkpoints and licence

PCam images are not redistributed. Put an authorised copy under `data/pcam/`
as described in [docs/DATA_AND_ARTIFACTS.md](docs/DATA_AND_ARTIFACTS.md).
The exact ResNet-50 and ViT-B/16 checkpoints are distributed as assets of the
`v1.0-submission` GitHub Release rather than committed to Git history. Verify
every downloaded checkpoint against [MODEL_WEIGHTS_SHA256.txt](MODEL_WEIGHTS_SHA256.txt).
The source code is released under the [MIT License](LICENSE).

## Versioning for assessment

Before adding the repository link to the report, create a release such as
`v1.0-submission`, record its commit hash, and link to that immutable release
rather than to a moving branch.
