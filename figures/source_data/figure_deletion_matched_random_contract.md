# Figure contract: deletion with a matched random control

Core conclusion: A deletion test evaluates whether one attribution ranking reduces a fixed class score faster than a matched random ordering under the same perturbation protocol.

Figure archetype: schematic-led methodological figure.

Target output: generic academic manuscript; Python/Matplotlib; 180-mm final width.

Panel map:
- Left: define the class-specific ranking over 196 non-overlapping input regions.
- Centre: apply the attribution-ranked and matched-random deletion orders to the same image with the same target, operator and deletion fractions.
- Right: form two deletion curves and define faithfulness gain as random-order deletion-curve AUC minus attribution-ranked deletion-curve AUC.

Evidence hierarchy:
- Hero evidence: the paired deletion paths differ only in region order.
- Supporting evidence: the schedule and Gaussian-blur operator are identical.
- Interpretation boundary: deletion-curve AUC is not classification ROC AUC; the test does not establish medical correctness or pathology localisation.

Statistics needed: none; this is a method schematic and contains no experimental estimates.

Source data needed: protocol specifications only.

Image-integrity notes: no scientific raster images are used. Every element is drawn as vector geometry. The curve coordinates are explicitly illustrative and are not observations.

Reviewer risk: a reader could confuse the schematic curves with measured results, treat the map as a tumour mask, or confuse deletion-curve AUC with ROC AUC. These risks are addressed directly in the figure and legend.
