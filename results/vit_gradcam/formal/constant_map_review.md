# ViT Grad-CAM Constant-Map Review

Review disposition: accepted and reported as a standard Grad-CAM degeneracy,
not treated as a valid spatial ranking.

| Image ID | Outcome | Logit | Signed CAM min | Signed CAM max | Positive patches | Negative patches |
|---|---|---:|---:|---:|---:|---:|
| `17706c18f8bb4a9c5de60ff08b23b20d12f730f9` | TN | -1.354214 | -0.00124201 | -0.00013259 | 0 | 196 |
| `6350240f8b20054b03756794b6735c048bbc7c0a` | TN | -1.114451 | -0.00180824 | -0.00178177 | 0 | 196 |
| `add53c19457fec73eb05603ea4b50c269fcc8e1f` | TN | -1.428471 | -0.00150223 | -0.00021391 | 0 | 196 |

The standard TorchCAM Grad-CAM implementation applies ReLU to the weighted
activation map. Every pre-ReLU patch value was negative in these three cases,
therefore every post-ReLU value was zero. Forward logits were unchanged and all
values were finite, ruling out hook interference and numerical failure.

Because an all-zero map has no defined patch ranking, its Spearman correlation,
top-k IoU, Grad-CAM deletion AUC, and faithfulness gain are stored as missing.
The original maps and sample records remain in the formal output for audit.
