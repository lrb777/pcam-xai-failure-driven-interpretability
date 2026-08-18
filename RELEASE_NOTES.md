# Release notes: v1.0-submission

This release freezes the code, configurations, tests, compact result tables and
figure-provenance records accompanying the MSc project report.

## Release assets

| Asset | Size (bytes) | SHA-256 |
|---|---:|---|
| `resnet50_best.pt` | 282,580,630 | `1524CE02BD1AB86346452265077524A43EDD359565C19BB464ACD03E5C0B3D34` |
| `vit_b16_best.pt` | 1,029,785,446 | `41805FD22AC7F344D18CCD150A891CF77E789D9FC3C76BFF96C18A243A955364` |

Download both release assets into the checkpoint paths specified in
`docs/DATA_AND_ARTIFACTS.md`. The PCam image dataset is not redistributed.

## Verification

```powershell
Get-FileHash .\resnet50_best.pt -Algorithm SHA256
Get-FileHash .\vit_b16_best.pt -Algorithm SHA256
```

The resulting hashes must match `MODEL_WEIGHTS_SHA256.txt`.
