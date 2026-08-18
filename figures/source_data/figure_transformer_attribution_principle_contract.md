# Figure contract: Transformer Attribution principle

- Core conclusion: the implemented Transformer Attribution route weights each attention head by the positive gradient of a selected class score before head aggregation and attention rollout.
- Manuscript role: explain how this route introduces target-class dependence that is absent from Attention Rollout.
- Evidence category: method implementation, not an experimental result.
- Evidence basis: the formal implementation in `src/cross_model_comparison.py`, function `vit_transformer_attribution_map`, together with its shared `_rollout` helper.
- Included: selected class score, positive attention gradient, element-wise attention-gradient weighting, head mean, identity augmentation, row normalisation, 12-layer propagation and 14 x 14 patch-grid extraction.
- Excluded: measured gradients or attention values, real heatmaps, faithfulness estimates, cross-method comparisons and pathology localisation.
- Supported inference: changing the target class may change the gradients and the resulting spatial ranking.
- Prohibited inference: complete reproduction of the official Chefer LRP pipeline, guaranteed faithfulness, medical correctness or tumour localisation.

