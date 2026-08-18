# Figure contract: Grad-CAM principle and architecture adaptation

- Core conclusion: ResNet Grad-CAM and ViT Grad-CAM apply one activation-gradient computation to different architecture-specific activation sources.
- Manuscript role: explain Grad-CAM once, then cross-reference the same principle from both implementation descriptions.
- Archetype: schematic-led two-panel figure.
- Panel a: the implemented ResNet final convolutional feature maps and ViT pre-attention patch-token activations, including removal of the classification token and 14 x 14 reshaping.
- Panel b: selected output class, class-score gradients, channel weighting, weighted activation sum, ReLU and class-targeted spatial ranking.
- Evidence basis: the confirmed local implementations and established Grad-CAM definition; no experimental results are plotted.
- Prohibited inference: the figure does not show explanation faithfulness, medical correctness, pathology localisation or comparative model performance.
- Export: 180 mm wide; SVG, PDF, 600-dpi TIFF and PNG preview; editable text; minimum 5 pt.

