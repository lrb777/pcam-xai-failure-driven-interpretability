# Counterfactual Hotspot Intervention

Status: complete_with_limitations (mode=formal, completed 2026-08-03T20:48:16).

## Research Question

On images where ViT is wrong and ResNet is right, does removing the
predicted-class hotspots of ViT explainers reduce the wrong-class score more
than removing the same number of random patches, and can it correct ViT
without destroying ResNet's correct judgment?

## Frozen Protocol

- Cohort: 153 images from `results/cross_model_comparison/spatial_cohort.csv`
  with `comparison_group == resnet_correct_vit_wrong` (75 FP, 78 FN). No selection by
  heatmap appearance or experimental result.
- ResNet checkpoint: epoch 6 (sha256 1524ce02bd1a...).
- ViT checkpoint: epoch 11 (sha256 41805fd22ac7...).
- Config hash: cf246debd48c...
- ViT target: original predicted (wrong) class; FP uses +logit, FN uses -logit.
- ResNet target: original correct class (equals the label on this cohort).
- Patch grid: 16x16; primary operator Gaussian blur (kernel 31); secondary
  operator image channel-mean replacement. Fractions [0.0, 0.1, 0.25, 0.5].
- Main analysis: top 25% patches.
- Random control: the declared seeds [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119] are each combined with the global seed and sample-ID offset; the resulting orders are shared by every method, operator, and model.
- Bootstrap: 2,000 repetitions, seed 42, paired at image level; 95% intervals
  are percentile-bootstrap intervals. They quantify image-level uncertainty only
  because patient/slide provenance is unavailable.

## Per-Sample Quality

- Transformer Attribution: 153/153 finite, 0 constant, 153 valid rankings.
- LeGrad: 153/153 finite, 0 constant, 153 valid rankings.
- ViT Grad-CAM: 153/153 finite, 0 constant, 153 valid rankings.
- Rollout: 153/153 finite, 0 constant, 153 valid rankings.
- Patch Occlusion: 153/153 finite, 1 constant, 152 valid rankings.

- Maximum recomputed-to-recorded probability difference: 1.06e-03 (tolerance 0.001).
- Samples with a cohort prediction mismatch: 1.

## Logit Reproduction Audit

Recomputed logits from the frozen checkpoints are compared against the probability records in `results/cross_model_comparison/spatial_cohort.csv` (`sigmoid(logit)` vs recorded probability).

| Model | Median |abs diff| | Max |abs diff| | Samples > 1e-3 |
|---|---:|---:|---:|
| ViT | 3.04e-08 | 2.04e-07 | 0 |
| ResNet | 2.36e-04 | 1.06e-03 | 2 |

One ResNet sample sits on the decision boundary: `a5cf7e8e7538033c916578a77f9f60bca1edec1c` has recomputed logit -1.2235e-04, while the recorded probability implies logit about +4.8e-4. Its ViT logit is -1.1575. The intervention targets are frozen from the cohort records, so this pre-existing boundary discrepancy does not change any target or ranking in this experiment.

## Boundary-Sample Sensitivity

The pre-specified 153-image result is retained. As a sensitivity check, samples whose recomputed checkpoint prediction does not match the frozen cohort record are excluded without changing any other setting.

| Method | n | Targeted advantage [95% CI] | Selective advantage [95% CI] |
|---|---:|---:|---:|
| ViT Grad-CAM | 152 | +0.1135 [+0.0557, +0.1745] | +0.0605 [-0.0066, +0.1283] |
| LeGrad | 152 | +0.2209 [+0.1701, +0.2749] | +0.1658 [+0.1092, +0.2299] |
| Transformer Attribution | 152 | +0.3017 [+0.2464, +0.3585] | +0.2513 [+0.1865, +0.3158] |

## Primary Result: Targeted Advantage (top-25% intervention)

`targeted advantage = hotspot margin drop - mean random margin drop`.

| Method | Outcome | n | Mean | 95% CI | Positive |
|---|---:|---:|---:|---:|---:|
| ViT Grad-CAM | overall | 153 | +0.1134 | [+0.0552, +0.1726] | 64.1% |
| LeGrad | overall | 153 | +0.2196 | [+0.1684, +0.2741] | 77.1% |
| Patch Occlusion | overall | 152 | +0.1335 | [+0.0700, +0.2010] | 57.2% |
| Rollout | overall | 153 | +0.0506 | [+0.0094, +0.0924] | 53.6% |
| Transformer Attribution | overall | 153 | +0.2992 | [+0.2441, +0.3558] | 83.0% |

### FP subgroup

| Method | n | Mean | 95% CI | Positive |
|---|---:|---:|---:|---:|
| ViT Grad-CAM | 75 | +0.3412 | [+0.2726, +0.4095] | 92.0% |
| LeGrad | 75 | +0.4419 | [+0.3722, +0.5177] | 96.0% |
| Patch Occlusion | 74 | +0.3362 | [+0.2306, +0.4340] | 70.3% |
| Rollout | 75 | +0.1008 | [+0.0429, +0.1657] | 62.7% |
| Transformer Attribution | 75 | +0.4987 | [+0.4198, +0.5774] | 94.7% |

### FN subgroup

| Method | n | Mean | 95% CI | Positive |
|---|---:|---:|---:|---:|
| ViT Grad-CAM | 78 | -0.1056 | [-0.1710, -0.0440] | 37.2% |
| LeGrad | 78 | +0.0059 | [-0.0259, +0.0395] | 59.0% |
| Patch Occlusion | 78 | -0.0587 | [-0.1126, -0.0056] | 44.9% |
| Rollout | 78 | +0.0024 | [-0.0495, +0.0549] | 44.9% |
| Transformer Attribution | 78 | +0.1073 | [+0.0536, +0.1599] | 71.8% |

## Deletion-Curve AUC Gain Versus Random

`deletion-curve AUC gain = random-order deletion-curve AUC - hotspot-order deletion-curve AUC`; this is not ROC AUC.

| Method | Outcome | Mean deletion-curve AUC gain | 95% CI |
|---|---:|---:|---:|
| ViT Grad-CAM | overall | +0.0451 | [+0.0224, +0.0677] |
| LeGrad | overall | +0.0850 | [+0.0654, +0.1048] |
| Patch Occlusion | overall | +0.0750 | [+0.0491, +0.1007] |
| Rollout | overall | +0.0205 | [+0.0053, +0.0357] |
| Transformer Attribution | overall | +0.1191 | [+0.0974, +0.1406] |

## Correction and Selectivity (top-25%)

Correction rate is reported together with its random control; it is never used as standalone evidence.

| Method | Corrected hotspot/random | Correction diff [95% CI] | Selective hotspot/random | Selective diff [95% CI] |
|---|---:|---:|---:|---:|
| ViT Grad-CAM | 43.1% / 35.2% | +0.0794 [+0.0134, +0.1471] | 31.4% / 25.4% | +0.0601 [-0.0069, +0.1242] |
| LeGrad | 52.3% / 35.2% | +0.1709 [+0.1098, +0.2327] | 41.8% / 25.4% | +0.1647 [+0.1095, +0.2255] |
| Patch Occlusion | 44.7% / 35.4% | +0.0931 [+0.0260, +0.1595] | 33.6% / 25.5% | +0.0803 [+0.0174, +0.1431] |
| Rollout | 43.8% / 35.2% | +0.0859 [+0.0301, +0.1415] | 30.1% / 25.4% | +0.0471 [-0.0121, +0.1085] |
| Transformer Attribution | 62.7% / 35.2% | +0.2755 [+0.2078, +0.3402] | 50.3% / 25.4% | +0.2497 [+0.1843, +0.3131] |

## ResNet Correct-Class Retention (top-25%)

Median per-sample retention is reported because a few near-boundary samples (baseline ResNet score near zero) inflate the mean ratio.

| Method | Outcome | Median retention (hotspot) | Median retention (random mean) | Advantage (median) |
|---|---:|---:|---:|---:|
| ViT Grad-CAM | overall | 0.599 | 0.527 | +0.0455 |
| LeGrad | overall | 0.689 | 0.527 | +0.1128 |
| Patch Occlusion | overall | 0.577 | 0.538 | +0.0000 |
| Rollout | overall | 0.495 | 0.527 | +0.0000 |
| Transformer Attribution | overall | 0.674 | 0.527 | +0.0906 |

## Operator Sensitivity

| Method | Outcome | Blur advantage | Channel-mean advantage |
|---|---:|---:|---:|
| ViT Grad-CAM | overall | +0.1134 | +0.3098 |
| LeGrad | overall | +0.2196 | +0.3920 |
| Patch Occlusion | overall | +0.1335 | +0.0461 |
| Rollout | overall | +0.0506 | +0.0714 |
| Transformer Attribution | overall | +0.2992 | +0.5887 |
| ViT Grad-CAM | FP | +0.3412 | +0.5905 |
| LeGrad | FP | +0.4419 | +0.6681 |
| Patch Occlusion | FP | +0.3362 | +0.1477 |
| Rollout | FP | +0.1008 | +0.3408 |
| Transformer Attribution | FP | +0.4987 | +0.8272 |
| ViT Grad-CAM | FN | -0.1056 | +0.0398 |
| LeGrad | FN | +0.0059 | +0.1266 |
| Patch Occlusion | FN | -0.0587 | -0.0502 |
| Rollout | FN | +0.0024 | -0.1875 |
| Transformer Attribution | FN | +0.1073 | +0.3595 |

## Decision Rules

- A 95% CI entirely above zero: the method's hotspot affects the wrong-class score more than random regions (pass).
- A CI crossing zero: inconclusive; the method is not called effective.
- A CI entirely below zero: the hotspot intervention is not better than random; reported as contrary evidence.

## Limitations

- Patient/slide provenance is unavailable, so all bootstrap statistics are image-level only; samples from the same source slide may be correlated.
- Patch Occlusion is a perturbation-type reference whose map is constructed with the same blur deletion used by the primary intervention, so its agreement is not independent confirmation.
- Heatmaps are not pathology annotations. No medical interpretation of highlighted morphology is made.
- One legacy ResNet probability record crosses the decision boundary under single-image recomputation. The full result and a fixed exclusion sensitivity analysis are both reported.

## Artifacts

- `cohort_manifest.csv`, `map_metadata.csv`, `per_sample_intervention_metrics.csv`, `random_control_metrics.csv`, `summary_by_method.csv`, `summary_by_outcome.csv`, `summary_boundary_sensitivity.csv`, `summary.json`, `run_status.json`, `figures/`, `sample_records/`, `maps/`.
