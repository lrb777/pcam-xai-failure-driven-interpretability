# Fixed-Rule ViT Error-Case Analysis

Status: completed on 2026-08-03.

## Purpose

This analysis explains what the completed spatial results mean at case level,
with emphasis on the false-positive subgroup. It does not add an explainer or
change the formal 381-image experiment.

Two questions are kept separate:

1. **Ground-truth target:** where does the model contain evidence for the correct
   class? This is the target used by the formal cross-model comparison.
2. **Prediction target:** which regions support the class the model actually
   predicted? This is more appropriate for describing why an error occurred.

## Selection Without Heatmap Cherry-Picking

Cases were selected from the 378 valid Grad-CAM rankings before viewing the
comparison figures:

- One case closest to the median Grad-CAM gain in each of FN, FP, TP, and TN.
- Three additional FP cases: closest to the 10th percentile, closest to the 90th
  percentile, and lowest mean Grad-CAM agreement with LeGrad and Transformer
  Attribution.
- Ties are resolved by image ID.

This produces eight display rows and seven unique cases. The FP median appears
in both panels. All five selected error cases happened to be ResNet-correct and
ViT-wrong cases; this is an observed property of the fixed selection, not an
additional selection condition.

## Outcome-Level Result

The table below uses the common 378-case subset and the ground-truth target.
Values are mean deletion-curve faithfulness gain with pointwise 95% image-level
percentile-bootstrap confidence intervals; this AUC-derived measure is not ROC AUC.

| ViT method | FN | FP | TP | TN |
|---|---:|---:|---:|---:|
| Rollout | -0.0074 [-0.0141, -0.0004] | -0.0158 [-0.0247, -0.0069] | +0.0248 [+0.0132, +0.0374] | +0.0068 [-0.0022, +0.0164] |
| Transformer Attribution | +0.0466 [+0.0393, +0.0535] | +0.0060 [-0.0027, +0.0142] | +0.0807 [+0.0660, +0.0950] | +0.0193 [+0.0119, +0.0262] |
| LeGrad | +0.0245 [+0.0171, +0.0320] | +0.0051 [-0.0018, +0.0120] | +0.0718 [+0.0596, +0.0849] | +0.0203 [+0.0134, +0.0274] |
| Grad-CAM | +0.0344 [+0.0270, +0.0420] | +0.0057 [-0.0039, +0.0153] | +0.0540 [+0.0422, +0.0658] | +0.0126 [+0.0057, +0.0200] |
| Patch occlusion | +0.0224 [+0.0145, +0.0305] | -0.0012 [-0.0101, +0.0073] | +0.0394 [+0.0254, +0.0539] | +0.0154 [+0.0067, +0.0250] |

FP is the only outcome for which every class-specific ViT method has a confidence
interval spanning zero. Rollout is significantly below random. The Grad-CAM FP
distribution is broad: its 10th percentile is `-0.0477`, median `+0.0032`, and
90th percentile `+0.0677`; only 53.0% of FP cases have positive gain.

This is not evidence that every explainer fails on false positives. In an FP,
the formal target is class 0 while the ViT predicts class 1. The formal map asks
about weak or missing correct-class evidence, rather than the evidence that
caused the wrong positive prediction.

![Outcome-level method comparison](figures/method_gain_by_outcome.png)

![ViT Grad-CAM distribution by outcome](figures/gradcam_gain_by_outcome.png)

## Fixed Ground-Truth-Target Cases

The four median cases confirm that Rollout remains visually diffuse while the
class-aware methods produce different localized or distributed patterns. The TP
and FN examples have positive Grad-CAM gain, whereas the median FP is essentially
random (`+0.0032`). The methods do not converge on one unique region.

![Fixed outcome median cases](figures/outcome_median_cases.png)

The FP spectrum shows why a single example would be misleading:

- **Lower 10% FP:** Grad-CAM is broad and has negative gain (`-0.0486`).
- **Median FP:** the methods highlight visibly different structures and all five
  ViT ground-truth-target gains are close to or below zero.
- **Upper 10% FP:** the patch contains large tissue-background interfaces, and
  several methods emphasize those interfaces. This suggests sensitivity to
  coarse tissue composition, but does not establish a pathological concept.
- **Lowest-agreement FP:** a dense cellular field produces sharply different
  class-aware maps. Multiple candidate cues or method dependence are more
  defensible explanations than one allegedly correct heatmap.

![Fixed false-positive spectrum](figures/fp_diagnostic_spectrum.png)

## Prediction-Target Error Diagnosis

The same fixed FN and FP cases were recomputed using the class predicted by the
ViT. This five-case check is descriptive only and has no confidence interval.
All 25 maps were finite and non-constant, and the maximum logit difference across
explainers was below `8e-7`.

| Method | Mean selected-case gain | Positive cases | Mean ground-truth vs prediction-target Spearman |
|---|---:|---:|---:|
| Rollout | +0.0267 | 4/5 | 1.000 |
| Transformer Attribution | +0.0754 | 5/5 | 0.229 |
| LeGrad | +0.0532 | 5/5 | -0.079 |
| Grad-CAM | +0.0490 | 4/5 | -0.590 |
| Patch occlusion | +0.0541 | 5/5 | -0.700 |

The unchanged Rollout map has correlation `1.000` because Rollout is
target-independent. Grad-CAM and occlusion strongly reverse their spatial
ranking when the target switches, demonstrating class sensitivity. The positive
prediction-target gains show that the selected errors contain removable regions
supporting the wrong predicted class, although the exact regions remain
method-dependent.

![Prediction-target error cases](figures/predicted_target_error_cases.png)

## Cross-Model Implication

The outcome analysis also exposes class dependence in the CNN baseline. ResNet
Grad-CAM is positive for the label-0 FP/TN groups but null or negative for the
label-1 FN/TP groups under the same deletion definition. Therefore the overall
ResNet Grad-CAM mean must not be presented as universal faithfulness across
classes. The framework needs outcome- and target-aware reporting for both
architectures.

## Supported Conclusion

1. The weak formal FP result is partly a target-definition issue and partly
   genuine case heterogeneity; it is not a Grad-CAM-only failure.
2. Rollout cannot distinguish correct-class from predicted-class evidence and
   therefore cannot answer why a particular FP or FN occurred.
3. Class-aware maps can identify decision-relevant wrong-class evidence in the
   fixed error cases, but they disagree spatially and have no pathology-ground
   truth.
4. The next experimental stage should use controlled counterfactual perturbations
   of predicted-class hotspots in model-disagreement cases. It should test whether
   suppressing that evidence changes or corrects the erroneous prediction.

## Artifacts

- `selection_manifest.csv`: auditable ground-truth-target selection rules.
- `case_metrics.csv`: case probabilities, gains, and map agreement.
- `method_outcome_summary.csv`: common-subset outcome means and bootstrap CIs.
- `predicted_target_selection_manifest.csv`: the five fixed error cases.
- `predicted_target_deletion_metrics.csv`: descriptive prediction-target deletion
  results.
- `target_switch_agreement.csv`: map changes after switching the class target.
- `figures/`: four aggregate/fixed-case figures and one prediction-target grid.
