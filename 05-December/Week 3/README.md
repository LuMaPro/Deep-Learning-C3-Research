# December — Week 3


## Overview

| # | Activity | Output | Hours |
|---|---|---|---|
| 1 | UniCAS vs. CervixFM on BMT with less training data | [UniCASvsCervixFM_BMT_v2.ipynb](UniCASvsCervixFM_BMT_v2.ipynb) | 3 h |

---

### 1. UniCAS vs. CervixFM with less training data — 3 h

| | |
|---|---|
| Split (per class) | 1% · 5% · 10% · 20% · 50% train |
| Seeds | `847291`, `192837`, `563019`, `729405`, `384621` |
| Aggregator | Gated ABMIL with top-k = 8 |
| Training | `CrossEntropyLoss`, Adam `lr = 1e-4`, batch size 1, 20 epochs, best validation loss checkpoint |

#### Results

| Train (per class) | F1-score (macro) CervixFM | F1-score (macro) UniCAS |
|---|---|---|
| 1% (2) | **0.556** ± 0.045 | 0.533 ± 0.086 |
| 5% (10) | **0.645** ± 0.035 | 0.641 ± 0.056 |
| 10% (20) | 0.698 ± 0.032 | **0.760** ± 0.042 |
| 20% (40) | 0.789 ± 0.047 | **0.832** ± 0.077 |
| 50% (100) | 0.888 ± 0.020 | **0.923** ± 0.019 |


| Train (per class) | AUC NIL CervixFM | AUC NIL UniCAS | AUC LSIL CervixFM | AUC LSIL UniCAS | AUC HSIL CervixFM | AUC HSIL UniCAS |
|---|---|---|---|---|---|---|
| 1% (2) | **0.860** ± 0.035 | 0.774 ± 0.139 | **0.642** ± 0.067 | 0.641 ± 0.062 | **0.778** ± 0.047 | 0.706 ± 0.081 |
| 5% (10) | 0.853 ± 0.030 | **0.871** ± 0.027 | **0.749** ± 0.025 | 0.741 ± 0.046 | 0.849 ± 0.080 | **0.899** ± 0.032 |
| 10% (20) | 0.905 ± 0.018 | **0.911** ± 0.016 | 0.805 ± 0.041 | **0.850** ± 0.022 | 0.883 ± 0.025 | **0.935** ± 0.041 |
| 20% (40) | 0.949 ± 0.029 | **0.950** ± 0.033 | 0.880 ± 0.029 | **0.902** ± 0.064 | 0.956 ± 0.024 | **0.958** ± 0.052 |
| 50% (100) | 0.982 ± 0.007 | **0.989** ± 0.003 | 0.959 ± 0.016 | **0.982** ± 0.006 | 0.988 ± 0.006 | **0.995** ± 0.003 |

With 1% and 5% of the training data the differences in F1-score and AUC are within the std between seeds (tie). From 10% on, UniCAS is slightly ahead (`~0.04–0.06` in F1). 

So on BMT the encoders perform practically the same, with a small advantage for UniCAS when there is more training data, and CervixFM shows no better label efficiency.
