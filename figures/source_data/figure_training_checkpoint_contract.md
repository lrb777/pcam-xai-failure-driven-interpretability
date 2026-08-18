# Figure contract: training histories and checkpoint selection

Core conclusion: The final ResNet-50 and ViT-B/16 runs have complete stored validation trajectories and saved checkpoints selected by the stated validation-ROC-AUC early-stopping rule; these histories document optimisation but do not diagnose a ViT training failure.

Figure archetype: quantitative grid with one hero validation-AUC panel and two supporting loss panels.

Target output: generic academic manuscript; Python/Matplotlib; 180-mm final width.

Panel map:
- a: all recorded validation ROC AUC values for the final ResNet-50 and ViT-B/16 runs, with saved checkpoints marked at epochs 6 and 11 and the selection rule shown separately.
- b: all recorded ResNet-50 training and validation loss values over 10 epochs.
- c: all recorded ViT-B/16 training and validation loss values over 16 epochs.

Evidence hierarchy:
- Hero evidence: recorded validation ROC AUC trajectories and selected checkpoint epochs.
- Supporting evidence: model-specific training and validation loss histories on a shared y-axis.
- Controls/robustness: none; each panel is one stored training run and carries no uncertainty estimate.

Statistics needed: none beyond the recorded per-epoch values. No smoothing, interpolation, resampling, confidence interval or significance test is applied.

Source data needed: complete training-history CSVs for the final ResNet-50 and ViT-B/16 runs.

Image-integrity notes: no scientific raster images are used; line plots are generated directly from the copied source CSVs.

Reviewer risk: a reader could mistake the histories for multiple-run aggregates, infer that the holdout selected the checkpoints, or label the ViT run a training failure. The figure states that each model contributes one run, validation ROC AUC controlled selection, and the holdout was not used.
