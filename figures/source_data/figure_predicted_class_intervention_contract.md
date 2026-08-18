# Figure contract: predicted-class hotspot intervention

Core conclusion: The intervention tests whether suppressing regions highly ranked for ViT-B/16's fixed original erroneous class changes that class support more than suppressing equally many matched random regions.

Figure archetype: schematic-led methodological figure.

Target output: generic academic manuscript; Python/Matplotlib; 180-mm final width.

Panel map:
- Left: define the fixed ResNet-correct/ViT-wrong cohort and preserve the original ViT-predicted class as the target after intervention.
- Centre: create top-25%, 20 matched-random and bottom-25% image variants while keeping the model fixed; identify Gaussian blur as the primary operator and channel-mean replacement as a sensitivity operator.
- Right: re-evaluate each image copy with the same ViT-B/16, define signed predicted-class support, score drop and targeted advantage.

Evidence hierarchy:
- Hero evidence: the top-ranked and random interventions alter the same number of regions under the same operator.
- Supporting evidence: bottom-ranked control and channel-mean sensitivity analysis.
- Denominator accounting: the eligible cohort contains 153 errors; one constant Patch Occlusion map gives a method-specific valid n of 152.
- Interpretation boundary: this fixed-model perturbation is not retraining, improved holdout performance, clinical correction or pathology validation.

Statistics needed: none; this is a method schematic and contains no experimental estimates.

Source data needed: protocol specifications only.

Image-integrity notes: no scientific raster images are used. Every image and attribution element is a vector schematic; no patient image or model-generated heatmap is displayed.

Reviewer risk: a reader could mistake the intervention for model optimisation, treat prediction changes as clinical correction, overlook the fixed class target, or assume 152 is a separate selected cohort. The figure states each boundary explicitly.
