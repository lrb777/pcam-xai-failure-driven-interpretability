# Figure contract: Attention Rollout principle

- Core conclusion: the implemented Attention Rollout route propagates head-averaged attention through 12 ViT-B/16 encoder layers and produces one class-target-independent 14 x 14 patch ranking per image.
- Manuscript role: explain why Attention Rollout cannot change when the selected output class changes.
- Evidence category: method implementation, not an experimental result.
- Evidence basis: `src/vit_rollout.py`, function `rollout_map`, and the established Attention Rollout definition.
- Included: head averaging, residual combination, recursive matrix multiplication, class-token row extraction and patch-grid reshaping.
- Excluded: measured attention values, real heatmaps, deletion results, cross-method comparisons and medical localisation.
- Supported inference: the construction contains no output-class score or class gradient.
- Prohibited inference: the output is faithful, medically correct, a tumour mask, or evidence that ViT-B/16 succeeded or failed to learn spatial information.

