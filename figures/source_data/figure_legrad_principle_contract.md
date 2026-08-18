# Figure contract: LeGrad principle

- Core conclusion: the implemented LeGrad route constructs one class-specific patch-sensitivity vector from positive attention gradients at each ViT-B/16 encoder layer and averages the 12 vectors.
- Manuscript role: distinguish direct layer-gradient aggregation from both attention-gradient multiplication and recursive attention rollout.
- Evidence category: method implementation, not an experimental result.
- Evidence basis: `src/vit_interpretability.py`, function `legrad_map`, together with `AttentionCapture` and `_binary_target`.
- Included: layer attention and token capture, layer-specific target score, positive attention gradient, averaging over heads and query-token rows, exclusion of the class-token key position, averaging across 12 layers and 14 x 14 reshaping.
- Excluded: measured gradients, real attribution maps, faithfulness estimates, cross-method comparisons and pathology localisation.
- Supported inference: changing the target class may change the layer gradients and the final patch ranking.
- Prohibited inference: official implementation equivalence, guaranteed faithfulness, medical correctness or tumour localisation.

