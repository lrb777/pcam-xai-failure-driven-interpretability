# Figure contract: model architecture principles

- Core conclusion: ResNet-50 aggregates local convolutional features through residual stages, whereas ViT-B/16 aggregates patch-token information through self-attention.
- Manuscript role: background explanation immediately after the model-representation subsection.
- Archetype: two-lane schematic-led figure.
- Panel a: ResNet-50 convolutional stem, residual computation, late spatial feature grid, global average pooling and binary head.
- Panel b: ViT-B/16 patching, token and position embeddings, self-attention encoder, summary token and binary head.
- Evidence basis: the implemented torchvision model builders and canonical ResNet/ViT definitions; no experimental values are plotted.
- Prohibited inference: the figure does not compare predictive performance, explanation faithfulness or medical correctness, and attention is not presented as an explanation by itself.
- Export: 180 mm wide; SVG, PDF, 600-dpi TIFF and PNG preview; editable text; minimum 5 pt.

