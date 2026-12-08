# HAM10000 Skin Lesion Classification & Retrieval Pipeline

**University M'Hamed Bougara of Boumerdes (UMBB) — Faculty of Sciences**  
**Program:** Master 2 I2A — **Module:** Pattern Recognition (Module Project)

---

## 1. Overview & Objectives

This repository implements a complete, reproducible pattern recognition pipeline for automated dermoscopic skin lesion classification and content-based image retrieval (CBIR) on the **HAM10000** dataset.

The project covers the end-to-end course workflow:
1. **Exploratory Data Analysis & Leakage-Free Data Preparation:** Lesion-grouped stratified splitting (`train` / `val` / `test`) and out-of-fold cross-validation (`folds_v1.csv`).
2. **Classical Descriptors Baseline:** Hand-crafted color, texture, and shape descriptors evaluated with classical classifiers (SVM, Random Forest).
3. **Learned Representations & Self-Supervised Learning:** Feature extraction, linear probing, fine-tuning with pretrained backbones (ResNet, ViT/DINO), latent space visualization (PCA / t-SNE), and Content-Based Image Retrieval (CBIR).
4. **Ensemble Methods:** Bagging (with OOB error), gradient boosting (XGBoost), and out-of-fold stacking across diverse base models.
5. **Rigorous Evaluation & Error Analysis:** Macro-F1, per-class recall/precision, confusion matrices, probability calibration, qualitative error gallery, and discussion of clinical/methodological limitations.

---

## 2. Dataset & Licensing

* **Dataset:** HAM10000 (*"Human Against Machine with 10000 training images"*)
* **Citation:** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.
* **License:** CC BY-NC 4.0 (authorized for academic/non-commercial research).
* **Classes (7 diagnostic categories):**
  * `nv`: Melanocytic nevi
  * `mel`: Melanoma
  * `bkl`: Benign keratosis-like lesions
  * `bcc`: Basal cell carcinoma
  * `akiec`: Actinic keratoses / intraepithelial carcinoma
  * `vasc`: Vascular lesions
  * `df`: Dermatofibroma

> **Note:** Raw images, `.zip` archives, and trained checkpoints are excluded from Git tracking and stored externally (e.g., Google Drive / local runtime storage).

---

## 3. Repository Structure

```text
├── README.md                  # Project documentation and setup instructions
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes datasets, checkpoints, and cache artifacts
├── data/                      # Data preparation, EDA, splitting, and DataLoader pipeline
│   └── HAM10000_data_pipeline.ipynb
├── baseline/                  # Classical feature extraction (color, texture, shape) & classifiers
├── models/                    # Pretrained encoders, SSL/linear probe, fine-tuning & CBIR
├── ensembles/                 # Bagging (OOB), XGBoost, and out-of-fold stacking
├── eval/                      # Shared evaluation metrics, calibration, plots & error analysis
└── report/                    # Figures, tables, slides, and technical report assets
```

---

## 4. Data Splitting & Imbalance Strategy

* **Leakage Prevention:** Because HAM10000 contains multiple dermoscopic images for the same physical lesion, all splits (`split_v1.csv`) and 5-fold cross-validation partitions (`folds_v1.csv`) are constructed with `StratifiedGroupKFold` grouped by `lesion_id` and stratified by `dx`. No `lesion_id` overlaps across `train` (7,116 images), `val` (1,458 images), and `test` (1,441 images).
* **Imbalance Handling (`train` only):**
  * `val` and `test` preserve the natural class distribution without augmentation.
  * On `train`, experiments compare inverse-frequency sampling (`WeightedRandomSampler`), class-weighted loss, and post-hoc logit adjustment alongside controlled medical-preserving augmentations (`A0`–`A3` ablations, avoiding hue distortion and border artifacts).

---

## 5. Setup & Reproducibility

### Installation
```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
pip install -r requirements.txt
```

### Running in Google Colab
1. Mount Google Drive containing `Project_PR/archive.zip` and saved split artifacts (`Project_PR/splits/`).
2. Run `data/HAM10000_data_pipeline.ipynb` (Sections 1 → 5 → 7 → 8) to extract images to local disk (`/content/data/images`), verify split integrity, and export `config_v1.json`.
3. Execute modules in `baseline/`, `models/`, `ensembles/`, and `eval/` using the shared `split_v1.csv` and `folds_v1.csv` files (`SEED = 42`).

---

## 6. Team Roles

| Member | Primary Responsibilities |
|---|---|
| **Member 1 (Data & Baseline)** | EDA, leakage-free splitting & OOF folds, DataLoaders/augmentations, classical descriptors baseline (SVM, Random Forest), repository & report assembly |
| **Member 2 (Learned Representations)** | Pretrained & self-supervised encoders (ResNet, ViT/DINO), linear probing, fine-tuning, imbalance ablations, latent space visualization, CBIR (`Recall@k` / `mAP`) |
| **Member 3 (Ensembles & Evaluation)** | Shared evaluation & calibration module, bagging (OOB), boosting (XGBoost), OOF stacking, final benchmark comparison, error analysis & demo |

---

## 7. References

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
3. Caron, M., et al. (2021). *Emerging Properties in Self-Supervised Vision Transformers (DINO).* ICCV.