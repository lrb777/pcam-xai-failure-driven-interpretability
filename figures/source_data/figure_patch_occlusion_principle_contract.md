# Figure contract: Patch Occlusion principle

- Core conclusion: the implemented Patch Occlusion route ranks 16 x 16 image patches by the reduction in a selected class probability when each patch is individually replaced by its Gaussian-blurred counterpart.
- Manuscript role: explain the perturbation-derived reference method and why its evidence is coupled to the blur operator.
- Evidence category: method implementation, not an experimental result.
- Evidence basis: `src/vit_interpretability.py`, functions `_target_probability`, `_blurred_baseline`, `patch_occlusion_map` and `normalize_map`, with spatial parameters from `configs/vit_gradcam.yaml`.
- Included: 224 x 224 model input, 16 x 16 patches, 196 single-patch variants, Gaussian blur kernel 31, fixed target class, probability-drop calculation, positive-only normalisation and 14 x 14 ranking.
- Excluded: real images, measured probabilities, real attribution maps, deletion results, intervention effects and pathology localisation.
- Supported inference: the ranking records local target-score sensitivity under the stated blur replacement.
- Prohibited inference: independent validation of blur-based deletion or intervention, medical correctness or tumour localisation.

