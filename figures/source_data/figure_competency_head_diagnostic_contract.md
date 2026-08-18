# Figure contract: predictive competency and frozen-head diagnostic

- Core conclusion: checkpoint predictive competency and classifier-head limitation are tested by two distinct routes: an unchanged-model holdout evaluation and a frozen-representation replacement-head diagnostic.
- Manuscript role: show why predictive performance is established before interpretation and how the contribution of the final decision boundary is isolated without changing the backbone.
- Evidence category: experimental design schematic, not a result plot.
- Evidence basis: current Methods text, `src/vit_diagnostics.py`, `src/run_vit_diagnostics.py` and the archived cohort definitions.
- Included: selected ResNet-50 and ViT-B/16 checkpoints, fixed 5,000-image holdout, unchanged forward pass, ROC AUC, frozen backbones, stored representations, 10,000 training embeddings, logistic-regression replacement heads for both models, a small ViT MLP diagnostic and evaluation on the same holdout.
- Excluded: recorded AUC estimates, confidence-interval endpoints, training curves, explanation methods and medical claims.
- Supported inference: replacement-head performance can reveal unused task information or classifier-head headroom while holding the backbone representation fixed.
- Prohibited inference: a unique architectural cause of the remaining model difference, end-to-end retraining improvement, explanation faithfulness or medical correctness.

