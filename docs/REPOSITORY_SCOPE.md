# Submission-repository scope

This repository is a curated submission artifact, not a complete copy of the
author's local research workspace.

| Included | Reason |
|---|---|
| Final training, explanation, diagnostic and intervention modules | They implement analyses reported in the final manuscript. |
| Final YAML configurations | They record the submitted experimental settings. |
| Tests | They allow inspection of key computational behaviour without data or weights. |
| Compact archived CSV/JSON/Markdown result records | They support the values and figures reported in the manuscript. |
| Figure scripts and panel-level source-data records | They document the visualisation path without re-estimating statistics. |

| Excluded | Reason |
|---|---|
| Original PCam TIF images | The dataset is obtained separately under its own terms. |
| Trained checkpoints | They are large artifacts distributed separately through the versioned GitHub Release. |
| Dense map caches and per-image rendered maps | They are generated artifacts; selected numerical source tables are retained. |
| Draft papers, supervisor feedback, internal notes and local-tool folders | They are not required to run or inspect the research code. |
| Historical exploratory workflows not used in the final manuscript | They would obscure the submitted evidence chain. |

The excluded material is not represented as absent experimental evidence. The
report and this repository state the same boundaries: predictive performance,
explanation faithfulness and medical correctness are distinct questions.
