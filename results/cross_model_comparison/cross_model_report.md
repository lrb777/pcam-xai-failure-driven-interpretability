# Cross-Model Failure-Driven Comparison

## Frozen Protocol

- ResNet checkpoint: epoch 6, validation AUC 0.983848
- ViT checkpoint: epoch 11, validation AUC 0.961717
- Spatial cohort: N_cohort=381 images from eight predeclared prediction strata
- Target: shared ground-truth class; 16x16 common deletion grid
- Independence claim: image-ID level only; patient/slide sources are unavailable

## Performance Confirmation

- ResNet holdout AUC: 0.981695
- ViT holdout AUC: 0.966535
- Paired ResNet-minus-ViT holdout AUC: +0.015160

## Duplicate Audit

- Images audited: 17000
- Cross-split exact-hash collision rows: 0
- Cross-split dHash collision rows: 9
- Cross-split dHash candidate pairs: 24
- Minimum candidate-pair pixel MAE: 0.057936325669288635
- Maximum candidate-pair pixel correlation: 0.8106714283813605

dHash is a coarse perceptual collision screen. Candidate pairs are therefore retained
for pixel-level review rather than counted as duplicates. This audit cannot establish
slide/patient independence because those source identifiers are unavailable.

## Attribution Faithfulness

```
 model                  method  estimate    ci_low   ci_high   n
resnet            center_first -0.017275 -0.028619 -0.005696 381
resnet                 gradcam  0.021020  0.009967  0.032294 381
resnet               occlusion  0.119494  0.112133  0.126412 381
resnet                  random  0.000000  0.000000  0.000000 381
   vit            center_first -0.002166 -0.005012  0.000616 381
   vit                  legrad  0.025435  0.020942  0.030155 381
   vit               occlusion  0.016451  0.011523  0.021503 381
   vit                  random  0.000000  0.000000  0.000000 381
   vit                 rollout -0.000603 -0.005337  0.004161 381
   vit transformer_attribution  0.033143  0.028034  0.038264 381
```

Positive faithfulness gain means the attribution order suppresses the shared target
faster than the sample-specific random order. Here, AUC denotes the area under the
target-score deletion curve, not ROC AUC. The displayed archival n values predate the
uniform constant-map exclusion rule below and must not be used for direct cross-method
inference until this summary is regenerated. Future summaries will report only maps
with a defined spatial ranking and will show method-specific valid n. All bootstrap
intervals are image-level only and do not establish patient- or slide-level
generalization. Occlusion is a perturbation reference, not independent validation of
itself.

## Spatial Agreement

```
                      first                      second  spearman  topk_iou  valid_spearman_n
             resnet_gradcam            resnet_occlusion  0.040718  0.134772               378
             resnet_gradcam                  vit_legrad -0.012237  0.117895               378
             resnet_gradcam                 vit_rollout  0.025196  0.129766               378
             resnet_gradcam vit_transformer_attribution  0.019123  0.131902               378
           resnet_occlusion               vit_occlusion  0.086913  0.159458               373
                 vit_legrad               vit_occlusion -0.212781  0.081603               373
                vit_rollout               vit_occlusion  0.005295  0.138822               373
vit_transformer_attribution               vit_occlusion -0.015569  0.161647               373
```

- Constant zero maps: 11
- Undefined Spearman rows caused by constant maps: 44

Constant maps are retained in the cohort audit and undefined rank correlations are
retained as missing rather than replaced by zero. They should also be excluded from
deletion-ranking summaries under the unified rule described above.

## Concept Encoding

```
              concept model  estimate_resnet  estimate_vit  estimate_difference_resnet_minus_vit
nuclear_density_proxy   CAV         0.977608      0.993641                             -0.016033
nuclear_density_proxy   CAR         0.974672      0.993184                             -0.018512
      tissue_fraction   CAV         0.952856      0.983575                             -0.030719
      tissue_fraction   CAR         0.962544      0.987514                             -0.024970
hematoxylin_dominance   CAV         0.936852      0.967863                             -0.031011
hematoxylin_dominance   CAR         0.933186      0.974172                             -0.040986
      eosin_dominance   CAV         0.890824      0.982747                             -0.091922
      eosin_dominance   CAR         0.896541      0.981916                             -0.085374
          focus_score   CAV         0.964432      0.971093                             -0.006661
          focus_score   CAR         0.950820      0.975819                             -0.024998
```

Concepts are reproducible visual proxies, not pathologist-validated clinical concepts.
Final-layer TCAV signs are degenerate under a linear head, so this comparison reports
independent CAV/CAR encoding and head separability rather than overstating a
sample-varying final-layer TCAV result.

## Representation Heads

```
backbone                head metric  estimate   ci_low  ci_high    n
  resnet     checkpoint_head    auc  0.981695 0.978081 0.984863 5000
  resnet     checkpoint_head    ece  0.156053 0.150669 0.162229 5000
  resnet logistic_regression    auc  0.986223 0.983169 0.989016 5000
  resnet logistic_regression    ece  0.018092 0.015171 0.024215 5000
     vit     checkpoint_head    auc  0.966535 0.961738 0.970824 5000
     vit     checkpoint_head    ece  0.182819 0.177285 0.190563 5000
     vit logistic_regression    auc  0.971720 0.967318 0.975901 5000
     vit logistic_regression    ece  0.027256 0.022771 0.033965 5000
```

```
                                                contrast metric  estimate   ci_low  ci_high    n
                        resnet_logistic_minus_checkpoint    auc  0.004528 0.002921 0.006252 5000
                        resnet_logistic_minus_checkpoint     ap  0.004915 0.003403 0.006582 5000
                           vit_logistic_minus_checkpoint    auc  0.005185 0.003118 0.007184 5000
                           vit_logistic_minus_checkpoint     ap  0.006719 0.003901 0.009658 5000
        resnet_checkpoint_head_minus_vit_checkpoint_head    auc  0.015160 0.011344 0.019104 5000
        resnet_checkpoint_head_minus_vit_checkpoint_head     ap  0.020074 0.015237 0.025278 5000
resnet_logistic_regression_minus_vit_logistic_regression    auc  0.014503 0.011067 0.018109 5000
resnet_logistic_regression_minus_vit_logistic_regression     ap  0.018270 0.013771 0.023359 5000
```

## Sanity Checks

```
                       check                      method  spearman
horizontal_flip_equivariance              resnet_gradcam  0.404111
horizontal_flip_equivariance                  vit_legrad  0.798220
horizontal_flip_equivariance                 vit_rollout  0.741925
horizontal_flip_equivariance vit_transformer_attribution  0.768353
    last_block_randomization              resnet_gradcam  0.052407
    last_block_randomization                  vit_legrad  0.997030
    last_block_randomization                 vit_rollout  0.990214
    last_block_randomization vit_transformer_attribution  0.910273
    late_stage_randomization              resnet_gradcam  0.089889
    late_stage_randomization                  vit_legrad  0.023025
    late_stage_randomization                 vit_rollout  0.034042
    late_stage_randomization vit_transformer_attribution  0.177944
```

Low randomization correlation is desirable. The late-stage check resets ResNet
layer4 and all ViT encoder blocks; the last-block check is intentionally weaker.
High flip correlation after inverse alignment indicates geometric stability.
Neither test establishes clinical validity.

## Interpretation Rules

- A visually sharp map is accepted only when its deletion result beats random.
- Rollout near random while gradient/perturbation methods beat random supports an
  explanation-method limitation, not an absence of learned features.
- Disagreement strata are primary for explaining the performance gap; agreement
  strata isolate architecture-specific explanation behavior.
- Null and contradictory results are retained, and all claims remain PCam
  image-level claims.

## Supported Conclusions

1. Uniform Attention Rollout is not faithful under the common deletion test and
   cannot support the claim that ViT learned no useful spatial evidence.
2. LeGrad and Transformer Attribution recover statistically positive ViT
   faithfulness, but their low agreement with occlusion prevents a claim that the
   methods identify one stable explanatory region.
3. Re-fitting the classifier heads produces small gains for both backbones and
   leaves nearly the full ResNet/ViT AUC gap. The original ViT head contributes,
   but is not the main source of the performance deficit.
4. ViT strongly encodes the five visual proxy concepts, often more strongly than
   ResNet, despite lower tumor discrimination. Rich proxy-feature encoding is not
   equivalent to task-optimal representation or clinically complete concepts.
5. Late-stage randomization confirms that ViT explanations depend on learned
   encoder weights collectively. The high last-block-only correlation means the
   explanatory signal is not concentrated in the final encoder block.

These conclusions are limited to image-ID-independent PCam patches. They do not
establish patient/slide generalization, pathology-level concept validity, or
causal sufficiency of any heatmap.

## ViT Grad-CAM Extension (2026-08-03)

The predeclared activation-space extension was completed on this unchanged
381-image cohort. TorchCAM Grad-CAM on reshaped final pre-attention patch tokens
produced 378 defined rankings and three reported post-ReLU zero maps. Mean
faithfulness gain is `+0.02332`, 95% CI `[+0.01871,+0.02777]`, with 70.37% of
valid samples above the shared random order. Mean spatial Spearman is `0.45972`
with LeGrad but only `0.02317` with Rollout.

Flip equivariance is `0.75809`; final-block and all-encoder randomization reduce
correlation to `-0.18321` and `0.12302`. This independently supports learned
token-activation evidence and strengthens conclusion 1: uniform Rollout is an
inadequate standalone account of the ViT decision. The FP subgroup CI crosses
zero, and no new pathology-ground-truth claim is made. Full extension report:
`results/vit_gradcam/vit_gradcam_report.md`.
