# Paper Notes — CervixFM: A General Foundation Model for Cervical Cytology Image Analysis

> Ye, H.; Liu, S.; Pei, L.; Bai, J.; Lu, Q.; Hu, J.; Chen, L.; Cai, J.; Feng, X.; Xiao, Y.; Zeng, S.; Liu, X.; Cheng, S.
> *Research Square* preprint (under review, not peer reviewed), posted February 11, 2026. DOI: [10.21203/rs.3.rs-8629620/v1](https://doi.org/10.21203/rs.3.rs-8629620/v1)
> Southern Medical University (Guangzhou) · Huazhong University of Science and Technology and affiliated hospitals (Wuhan)
> Code and weights: <https://github.com/yehua201826/CervixFM> (MIT) · Data: private

## 1. Pretraining data

| Item | Value |
|---|---|
| Collected | **20,954 WSIs** from 7 centers in China |
| Pretraining | **18,375 WSIs** from 4 centers (TJ1, TJ2, MCH, WU), split into **38 batches** with different slide preparation, scanners and imaging parameters |
| External validation | 3 other centers (LD, HC, KM), never used in pretraining |
| Resolution | All WSIs resampled (bilinear) to **0.48 µm/px** |
| Foreground | HSV thresholding, with thresholds adjusted per batch |
| Tiles | **512 × 512**, non-overlapping (stride 512), kept if **> 10% foreground** |
| Total | **64,388,634 tiles** |

## 2. Pretraining

| Item | Value |
|---|---|
| Method | **DINOv2** (self-distillation, teacher–student) |
| Architecture | **ViT-L/16**, teacher and student |
| Input | Random **128 × 128** crops from the 512 × 512 tiles, then DINOv2 global and local crops |
| Losses | [CLS] token + patch token alignment (cross-entropy between teacher and student) + **KoLeo** regularizer |
| Teacher update | EMA of the student weights |
| Hardware | 6 × RTX 4090 (24 GB) |
| Downstream | Only the **teacher** weights are used: the **[CLS] token (1024-d)** for classification |

The pretraining hyperparameters are only in Supplementary Table 49, which is not part of the main PDF.

All downstream tasks use the encoder **frozen**, compared against 6 encoders: ResNet50 (ImageNet), DINOv2 (ViT-L/14), UNI, Phikon, CTransPath and HIPT.

## 3. Weakly supervised WSI classification

#### 3.1 Data

Binary task (**positive / negative** slide), on private data only.

| Set | Slides | Positive · Negative |
|---|---|---|
| Internal (20% of each batch of the 4 pretraining centers) | 3,660 | 1,460 · 2,200 |
| External (LD + HC + KM) | 2,579 | 897 · 1,682 |

#### 3.2 Pipeline

```text
WSI → 0.48 µm/px → HSV foreground → tiles 512 × 512 (> 10% foreground)
→ resize to 224 × 224 + ImageNet normalization → frozen encoder → [N × D]
→ gated ABMIL → positive / negative
```

#### 3.3 ABMIL

- `fc` → `Linear(D, 512)` + ReLU + dropout 0.10
- `attention_a` → `Linear(512, 384)` + tanh + dropout 0.25
- `attention_b` → `Linear(512, 384)` + sigmoid + dropout 0.25
- `attention_c` → `Linear(384, 1)` over `a ⊙ b`, with dropout 0.25 → one attention score per tile
- Training → AdamW, lr `5e-4`, weight decay `1e-4`, cosine annealing, cross-entropy, up to **20 epochs** with early stopping on validation

#### 3.4 Results (AUC)

| Encoder | Internal | External | 
|---|---|---|
| **CervixFM** | **0.9098** | **0.7409** | 
| UNI | 0.8879 | 0.6677 | 
| Phikon | 0.8771 | 0.4743 | 
| CTransPath | 0.8309 | 0.7152 |
| HIPT | 0.8248 | 0.5462 | 
| DINOv2 | 0.7726 | 0.6837 | 
| ResNet50 | 0.7075 | 0.6729 | 

## 4. Patch-level image classification

#### 4.1 Protocol

- **Linear probing:** frozen encoder + a single linear layer
- **Single-cell images:** resized to 224 × 224
- **Multi-cell images (LBC, BMT, CERVIX93):** simple MIL instead of resizing

#### 4.2 Results (Balanced accuracy)

| Dataset (c) | CervixFM | ResNet50 | DINOv2 | UNI | Phikon | CTransPath | HIPT |
|---|---|---|---|---|---|---|---|
| CDetector (11) | **0.7448** | 0.6440 | 0.7031 | 0.7037 | 0.6742 | 0.6737 | 0.2559 |
| HiCervix_4 (4) | **0.7683** | 0.7212 | 0.7588 | 0.7679 | 0.7228 | 0.6976 | 0.2382 |
| SIPaKMeD (5) | **0.9671** | 0.9328 | 0.9405 | 0.9525 | 0.9544 | 0.9511 | 0.4452 |
| LBC (4) | 0.9803 | 0.9627 | 0.9824 | **0.9903** | 0.9709 | 0.9521 | 0.8780 |
| BMT (3) | **0.8667** | **0.8667** | 0.8200 | 0.8300 | 0.8233 | 0.8250 | 0.5917 |
| **Mean (all 11 tasks)** | **0.8238** | 0.7682 | 0.7772 | 0.7987 | 0.7736 | 0.7590 | 0.4533 |

## 5. Important comments

- **Internal vs external drop:** the internal and external datasets have visibly different distributions. In cytology WSIs, positive cells are a tiny, scattered fraction of the slide, unlike histology, where lesions cover large areas. So slide-level models lose the discriminative patterns more easily under distribution shift, and the external drop is larger.
- **Geographic bias:** all pretraining data comes from China. Slide preparation can differ across regions, and cell morphology may differ slightly between populations.
- **Images only:** screening usually combines cytology with HPV testing, age and medical history. Integrating the visual model with this multimodal clinical data may lead to better results.
