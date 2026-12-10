# December — Week 2


## Overview

| # | Activity | Output | Hours |
|---|---|---|---|
| 1 | CervixFM embeddings of BMT and comparison with UniCAS | [CervixFM_BMT.ipynb](CervixFM_BMT.ipynb) · [UniCASvsCervixFM_BMT.ipynb](UniCASvsCervixFM_BMT.ipynb) | 10 h |

---

### 1. CervixFM vs. UniCAS on BMT — 10 h

#### 1.1 CervixFM embeddings of BMT

Embedding extraction of the [BMT](../../01-August/Week%203/Paper-BMT.md) dataset with the foundation model **CervixFM**. Each BMT image (`1920 × 1080`) is cut into `224 × 224` tiles at native resolution (ImageNet normalization) as the encoder input.

The UniCAS embeddings of BMT follow the same, and they were already extracted.

#### 1.2 UniCAS vs. CervixFM

Comparison of the two foundation models on BMT (`NIL` / `LSIL` / `HSIL`), with the same ABMIL trained over the embeddings of each one, repeated with **5 different seeds** for the split.

| | |
|---|---|
| Split (per class) | 120 train · 40 validation · 40 test (new split for each seed) |
| Seeds | `847291`, `192837`, `563019`, `729405`, `384621` |
| Aggregator | Gated ABMIL with top-k = 8 |
| Training | `CrossEntropyLoss`, Adam `lr = 1e-4`, batch size 1, 20 epochs, best validation loss checkpoint |

#### Results

| Test | CervixFM | UniCAS |
|---|---|---|
| Precision (macro) | **0.919** ± 0.024 | 0.914 ± 0.016 |
| Recall (macro) | **0.915** ± 0.025 | 0.912 ± 0.017 |
| F1-score (macro) | **0.915** ± 0.025 | 0.911 ± 0.017 |
| AUC NIL | **0.992** ± 0.003 | 0.990 ± 0.006 |
| AUC LSIL | 0.968 ± 0.013 | **0.980** ± 0.010 |
| AUC HSIL | 0.986 ± 0.006 | **0.995** ± 0.001 |


The difference in macro precision / recall / F1 is `~0.003–0.005`, much smaller than the std between seeds (`~0.02`), so neither model is better on the hard predictions.
