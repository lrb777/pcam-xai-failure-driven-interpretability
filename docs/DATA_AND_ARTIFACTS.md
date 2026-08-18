# Data and model artifacts

## PCam data

The original PCam image data are not redistributed in this repository. Obtain
an authorised copy from the original dataset source and arrange it as:

```text
data/pcam/
├── train/
│   └── <image-id>.tif
└── train_labels.csv
```

The final configurations use `data/pcam` as the dataset root. The reported
split is image-level; it does not provide patient- or source-slide-level
independence.

## Model checkpoints

The final configurations expect the following paths when full reruns are
authorised:

```text
results/exp4_focal_weighted/checkpoints/resnet50_best.pt
results/exp5_vit_focal_weighted/checkpoints/vit_b16_best.pt
```

These files are intentionally absent from Git history and are published as
assets of the versioned `v1.0-submission` GitHub Release. Their expected file
names, byte sizes and SHA-256 checksums are recorded in
`MODEL_WEIGHTS_SHA256.txt`. Download the release assets into the paths above
before attempting a full rerun.
