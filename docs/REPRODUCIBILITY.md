# Reproducibility guide

## Environment

Use Python 3.11 and install the locked dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pytest -q
```

The recorded operating-system, CUDA and package information is in
`environment.txt`. The test suite is a code check; it does not recreate the
reported experimental estimates.

## Analysis-to-artifact map

| Reported analysis | Configuration | Entry point | Archived output |
|---|---|---|---|
| ResNet-50 training | `configs/exp4_focal_weighted.yaml` | `src/train_resnet50.py` | `results/exp4_focal_weighted/metrics/` |
| ViT-B/16 training | `configs/exp5_vit_focal_weighted.yaml` | `src/train_vit.py` | `results/exp5_vit_focal_weighted/metrics/` |
| Holdout and head diagnostic | `configs/cross_model_comparison.yaml` | `src/run_cross_model_comparison.py` | `results/cross_model_comparison/` |
| ViT Grad-CAM and common validation | `configs/vit_gradcam.yaml` | `src/run_vit_gradcam.py` | `results/vit_gradcam/formal/` |
| Fixed target-switch cases | `configs/vit_gradcam.yaml` | `src/analyze_vit_gradcam_cases.py` | `results/vit_gradcam/case_analysis/` |
| Hotspot intervention | `configs/counterfactual_intervention.yaml` | `src/run_counterfactual_intervention.py` | `results/counterfactual_intervention/formal/` |

## Full-run prerequisites

Full analyses require an authorised PCam copy under `data/pcam/` and the exact
trained checkpoints under `artifacts/checkpoints/`. See
`docs/DATA_AND_ARTIFACTS.md`. Reruns should use a new output directory rather
than overwrite the archived records in `results/`.

## Figure provenance

The `figures/source_data/` directory contains panel-level source-data tables and
source mappings. Figure scripts read recorded summary tables only: they do not
recompute ROC curves, bootstrap confidence intervals or missing rankings.
