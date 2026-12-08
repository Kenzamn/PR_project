# HAM10000 Skin Lesion Classification & Retrieval Pipeline

**University M'Hamed Bougara of Boumerdes (UMBB) — Faculty of Sciences**  
**Program:** Master 2 I2A  
**Module:** Pattern Recognition — Module Project

---

## 1. Overview & Objectives

This repository implements a reproducible pattern recognition pipeline for automated dermoscopic skin lesion classification and content-based image retrieval (CBIR) using the **HAM10000 dataset**.

The project explores and compares three main approaches:

1. **Classical Machine Learning:** Handcrafted color, texture, and shape descriptors combined with traditional classifiers such as Support Vector Machines (SVM) and Random Forest.
2. **Learned Representations:** Feature extraction using pretrained deep learning architectures, linear probing, fine-tuning, representation visualization, and content-based image retrieval.
3. **Ensemble Learning:** Bagging, gradient boosting, and stacking to investigate whether combining different models improves classification performance.

The project follows an end-to-end workflow covering:

- Exploratory Data Analysis (EDA).
- Data preparation and leakage-free splitting.
- Class imbalance handling.
- Classical and deep learning approaches.
- Ensemble learning.
- Classification and retrieval evaluation.
- Error analysis and visualization.

**Main objective:** Compare handcrafted features, learned representations, and ensemble approaches to investigate their effectiveness in skin lesion classification and image retrieval.

---

## 2. Dataset & Licensing

- **Dataset:** HAM10000 (*Human Against Machine with 10000 training images*).
- **Original publication:** Tschandl, P., Rosendahl, C., & Kittler, H. (2018).
- **Paper:** *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.*
- **Journal:** Scientific Data, 5, 180161.
- **License:** CC BY-NC 4.0.

### Diagnostic Classes

The dataset contains seven diagnostic categories:

| Label | Diagnosis |
|---|---|
| `nv` | Melanocytic nevi |
| `mel` | Melanoma |
| `bkl` | Benign keratosis-like lesions |
| `bcc` | Basal cell carcinoma |
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `vasc` | Vascular lesions |
| `df` | Dermatofibroma |

The dataset contains 10,015 dermoscopic images.

**Data management:** Raw images, ZIP archives, and large trained checkpoints are excluded from Git tracking and stored externally (e.g., Google Drive or local storage).

---

## 3. Repository Structure

```text
HAM10000-Project/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_data_preparation_and_classical_baseline.ipynb
│   ├── 02_learned_representations.ipynb
│   └── 03_ensembles_and_evaluation.ipynb
│
├── data/
│   ├── splits/
│   │   ├── split_v1.csv
│   │   └── folds_v1.csv
│   └── config_v1.json
│
├── features/
│   ├── handcrafted/
│   └── embeddings/
│
├── models/
│   ├── classical/
│   ├── pretrained/
│   └── ensembles/
│
├── predictions/
│   ├── validation/
│   ├── test/
│   └── oof/
│
├── eval/
│   ├── metrics/
│   ├── confusion_matrices/
│   ├── calibration/
│   └── error_analysis/
│
├── retrieval/
│   ├── embeddings/
│   └── results/
│
└── report/
    ├── figures/
    ├── tables/
    ├── slides/
    └── technical_report/
```

*Note: This is the proposed logical organization. Directories and files can be added as the implementation progresses.*

---

## 4. Data Preparation, Splitting & Imbalance Strategy

### 4.1 Exploratory Data Analysis

The initial data analysis includes:

- Class distribution and imbalance ratio.
- Number of unique lesions and images per lesion.
- Missing values and metadata inspection.
- Diagnosis confirmation types (`dx_type`).
- Age, sex, and anatomical localization distributions.
- Image dimensions and visual samples from each class.

EDA figures and statistical summaries are saved for the final report.

### 4.2 Data Splitting & Leakage Prevention

HAM10000 contains multiple images that may correspond to the same physical lesion.

To avoid data leakage, images are grouped by `lesion_id` when constructing the training, validation, and test partitions.

The intended splitting strategy uses group-aware stratification based on `dx`.

The shared dataset partitions are:

| Partition | Number of images |
|---|---:|
| Training | 7,116 |
| Validation | 1,458 |
| Test | 1,441 |
| **Total** | **10,015** |

Five-fold cross-validation partitions are also maintained in `folds_v1.csv`.

All notebooks must use the same shared split and fold definitions.

### 4.3 Class Imbalance Handling

Because the dataset has an imbalanced class distribution, different balancing strategies are investigated.

The initial training pipeline uses:

- **WeightedRandomSampler:** Assigns higher sampling probabilities to minority classes.
- **Data Augmentation:** Uses separate light and strong augmentation pipelines depending on the class.
- **Weighted Loss:** An alternative strategy to be evaluated against balanced sampling.
- **Logit Adjustment:** An additional imbalance-handling approach to be investigated.

All balancing and augmentation operations are restricted to training data.

Validation and test sets retain their original class distributions and are evaluated without random augmentation.

Different augmentation and balancing configurations may be compared through controlled ablation experiments.

---

## 5. Classical Machine Learning Baseline

The classical baseline establishes a reference point for comparing traditional machine learning with learned deep representations.

### 5.1 Handcrafted Feature Extraction

The proposed descriptors include:

- **Color Features:** RGB and HSV color histograms.
- **Texture Features:** Local Binary Patterns (LBP) and Gray-Level Co-occurrence Matrix (GLCM).
- **Shape Features:** Geometric and morphological descriptors.

The extracted features are organized into feature matrices, with one row per image.

### 5.2 Classical Classifiers

The baseline evaluates:

- Support Vector Machine (SVM).
- Random Forest (RF).

Feature extraction and classifier configurations will be evaluated using the shared data partitions.

The classical baseline serves as the reference for subsequent experiments.

---

## 6. Learned Representations & Content-Based Image Retrieval

This stage investigates feature representations learned by pretrained deep learning architectures.

### 6.1 Pretrained Feature Extractors

The proposed architectures include:

- ResNet.
- Vision Transformer (ViT).
- DINO / self-supervised vision representations.

Pretrained models are initially used as frozen feature extractors.

### 6.2 Linear Probing

Extracted embeddings are evaluated using lightweight classifiers, such as a linear classification layer.

This allows comparison of the quality of different learned representations without initially fine-tuning the entire backbone.

### 6.3 Fine-Tuning

The best-performing encoder is selected using validation results and further fine-tuned for the classification task.

### 6.4 Imbalance Ablation

Different imbalance strategies are compared, including:

- Balanced sampling.
- Class-weighted loss.
- Different augmentation configurations.

### 6.5 Latent Space Visualization

Learned representations are visualized using:

- Principal Component Analysis (PCA).
- t-distributed Stochastic Neighbor Embedding (t-SNE).

These visualizations help investigate how different diagnostic classes are distributed in the learned feature space.

### 6.6 Content-Based Image Retrieval (CBIR)

The learned embeddings are also used for image retrieval.

The system retrieves visually similar images using nearest-neighbor search in the embedding space.

Retrieval performance is evaluated using:

- Recall@k.
- Mean Average Precision (mAP).

---

## 7. Ensemble Learning

This stage investigates whether combining different classifiers and representations improves classification performance.

### 7.1 Bagging

Bagging methods are evaluated using handcrafted features and learned embeddings.

Out-of-bag (OOB) error is used where supported by the selected estimator.

### 7.2 Boosting

Gradient boosting is investigated using XGBoost.

Experiments include both:

- Handcrafted feature matrices.
- Learned embedding matrices.

### 7.3 Stacking

Stacking combines predictions from multiple base models through a meta-classifier.

To avoid information leakage:

- Base models generate out-of-fold (OOF) predictions on training data.
- The meta-classifier is trained using these OOF predictions.
- Validation data is used for model selection.
- Test data is reserved for final evaluation.

The shared `folds_v1.csv` defines the cross-validation partitions.

---

## 8. Evaluation Metrics & Error Analysis

All classification approaches use a shared evaluation protocol.

### 8.1 Classification Metrics

The evaluation includes:

- Accuracy.
- Macro-F1 score.
- Per-class Precision.
- Per-class Recall.
- Balanced Accuracy.
- Confusion Matrix.
- Probability Calibration.

Macro-F1 and per-class recall receive particular attention because of the dataset's class imbalance.

### 8.2 Retrieval Metrics

Content-based image retrieval is evaluated using:

- Recall@k.
- Mean Average Precision (mAP).

### 8.3 Error Analysis

The final evaluation includes:

- Qualitative error galleries.
- Misclassified image inspection.
- Per-class performance analysis.
- Comparison of model strengths and weaknesses.
- Discussion of methodological limitations.

A final comparison table summarizes the performance of the different approaches.

---

## 9. Shared Artifacts & Integration Protocol

To ensure compatibility between the three notebooks, all team members follow common data and prediction conventions.

### 9.1 Data Alignment

- Every feature matrix must contain one row per image.
- Image ordering must follow the shared image ID ordering defined by the project artifacts.
- Image IDs must be retained to verify row alignment.
- All models must use the same class ordering defined in `config_v1.json`.

### 9.2 Prediction Outputs

Each model must export:

- Predicted probabilities for validation images.
- Predicted probabilities for test images.
- Class ordering information.

Models participating in stacking must additionally export their out-of-fold predictions for training images.

### 9.3 Model Selection Protocol

- Training data is used for fitting models.
- Validation data is used for hyperparameter tuning and model selection.
- Test data is reserved for the final evaluation.
- Test results must not influence model selection.

### 9.4 Shared Configuration

The project uses shared configuration files:

- `split_v1.csv`: Defines the train/validation/test partitions.
- `folds_v1.csv`: Defines cross-validation partitions.
- `config_v1.json`: Defines shared configuration, including class ordering and reproducibility settings.

---

## 10. Setup & Reproducibility

### 10.1 Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 10.2 Google Colab Execution

1. Mount Google Drive containing the HAM10000 archive and shared project artifacts.
2. Extract the dataset into the designated local runtime directory.
3. Execute the data preparation and classical baseline notebook.
4. Verify the shared split, folds, and configuration files.
5. Execute the learned representations notebook.
6. Execute the ensembles and evaluation notebook using the exported features and predictions.

### 10.3 Reproducibility

The project uses a shared random seed:

```python
SEED = 42
```

Random seeds should be controlled across Python, NumPy, and PyTorch wherever applicable.

Important experiment configurations, model parameters, and preprocessing settings should be documented and saved alongside the generated artifacts.

---

## 11. Team Responsibilities

| Member | Responsibilities |
|---|---|
| **Member 1 — Data & Classical Baseline** | EDA, dataset preparation, leakage-free splitting, cross-validation folds, DataLoaders, augmentation, handcrafted descriptors, SVM, Random Forest, repository management, report and slides assembly. |
| **Member 2 — Learned Representations** | Pretrained encoders, feature extraction, linear probing, fine-tuning, imbalance ablations, PCA/t-SNE, CBIR and retrieval evaluation. |
| **Member 3 — Ensembles & Evaluation** | Shared evaluation module, calibration, bagging, XGBoost, OOF stacking, final comparison, error gallery, error analysis, limitations and demo. |

---

## 12. Limitations

This project is an academic research prototype and is not intended to replace professional medical diagnosis.

Potential limitations include:

- Imbalanced diagnostic categories.
- Dataset-specific characteristics and acquisition differences.
- Limited generalization beyond HAM10000.
- Potential sensitivity to preprocessing and augmentation choices.
- Differences between image-level and lesion-level evaluation.
- Limitations of learned representations and handcrafted descriptors.
- The need for external validation before considering real-world clinical applications.

---

## 13. References

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.

2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* Proceedings of CVPR.

3. Caron, M., et al. (2021). *Emerging Properties in Self-Supervised Vision Transformers.* Proceedings of ICCV.

4. Additional references for handcrafted descriptors, ensemble methods, image retrieval, and medical image classification will be included in the final technical report.

---

**Project:** HAM10000 Skin Lesion Classification & Retrieval Pipeline  
**Institution:** University M'Hamed Bougara of Boumerdes  
**Academic Year:** 2026–2027