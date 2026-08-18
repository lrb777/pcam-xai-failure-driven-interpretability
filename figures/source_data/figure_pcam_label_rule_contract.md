# Figure contract: PCam image patches and central-region labelling rule

- Core conclusion: PCam assigns a patch-level binary reference label from its central-region annotation rule; the label is not a full-patch tumour mask.
- Figure archetype: asymmetric mixed-modality figure (real image plate plus vector schematic).
- Target output: generic academic paper, 180 mm wide.
- Backend: Python/Matplotlib only.
- Panel a: two real training TIFs, one per dataset label, selected before viewing by stratified fixed-seed sampling.
- Panel b: vector explanation of the 96 x 96 patch, central 32 x 32 region, patch-level label and inference boundary.
- Hero evidence: unaltered RGB TIFs with a geometric centre-box overlay.
- Supporting evidence: the published PCam label rule represented without a fabricated regional annotation.
- Statistics: none; the figure explains the dataset task definition.
- Image-integrity rule: no crop, brightness/contrast/gamma adjustment, pseudo-colour, stitching or local editing.
- Reviewer risk: the centre box could be mistaken for a tumour boundary. Both the panel and legend must call it a label-generating region and state that it is not a tumour mask.

