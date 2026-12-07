# Brain Tumor MRI Classification: Radiomics, Deep Learning, and Explainable AI (v3)

**Course:** Multimedia Analytics (DSAI 413) — Final Project (Fall 2026)  
**Institution:** Zewail City of Science, Technology, and Innovation — School of Computational Sciences and Artificial Intelligence  

---

## 1. Overview
This project implements a reproducible, multimodal AI pipeline for three-class brain tumor classification (**glioma**, **meningioma**, **pituitary**) from T1-weighted contrast-enhanced MRI slices. It compares handcrafted **PyRadiomics** features with six classical machine learning classifiers, three fine-tuned **CNN** architectures (`EfficientNet-B3`, `DenseNet121`, `RegNetY-3.2GF`), **deep-feature + SVM** and **radiomics + deep feature fusion** hybrids, and **soft-voting** and **stacking** ensembles, alongside quantitative and visual explainability (**Grad-CAM**, **LIME**, **SHAP**, and **Random Forest** feature importance).

---

## 2. Dataset & Quality Control
- **Source:** Brain Tumor MRI Dataset (`masoudnickparvar/brain-tumor-mri-dataset`, incorporating the Cheng et al. 2015 Figshare dataset), using the three tumor classes (`glioma`, `meningioma`, `pituitary`).
- **Quality Control (`outputs/results/quality_control.csv`):**
  - Total indexed images: **5,400**
  - Unreadable images: **0**
  - Duplicate images removed (SHA-256 hash deduplication): **179**
  - Hashes with conflicting labels: **0**
  - Valid unique images after QC: **5,221** (`glioma`: 1,779 | `meningioma`: 1,684 | `pituitary`: 1,758)
- **Data Split (`outputs/results/data_split.csv`):** Stratified 70% / 15% / 15% split after duplicate removal (`train`: 3,654 | `val`: 783 | `test`: 784).

---

## 3. Pipeline Summary
1. **Preprocessing:** Brain-foreground cropping, resizing (`224×224` for radiomics; `288×288` for CNNs), median denoising, CLAHE + min-max normalization, approximate skull-stripping brain mask, and training augmentations.
2. **Feature Extraction:**
   - **PyRadiomics (`565` features):** `binWidth=8` across `Original`, `LoG(1,3,5)`, and `Wavelet` images (`shape2D`, `firstorder`, `glcm`, `glrlm`, `glszm`, `gldm`, `ngtdm`).
   - **Deep Features:** Extracted from the best validation CNN (`RegNetY-3.2GF` / `EfficientNet-B3` feature extractor).
3. **Models Trained (`13` total):**
   - *Classical ML (Radiomics):* `LogReg`, `SVM`, `RandomForest`, `ExtraTrees`, `XGBoost`, `LightGBM` (tuned via 5-fold stratified CV).
   - *Deep Learning (288×288):* `EfficientNet-B3`, `DenseNet121`, `RegNetY-3.2GF` (AdamW, One-Cycle LR, AMP, label smoothing `0.1`, MixUp/CutMix, EMA `0.998`, horizontal-flip TTA).
   - *Hybrids & Ensembles:* `RegNetY-3.2GF features + SVM`, `Fusion (radiomics + deep)`, `Ensemble (3 CNNs, TTA soft voting)`, `Stacking ensemble`.
4. **Evaluation & Statistics:** Accuracy, Precision, Recall, Macro F1, ROC-AUC, per-class Sensitivity/Specificity, 5-fold CV, 1,000-sample bootstrap 95% CIs, McNemar pairwise significance tests, and Expected Calibration Error (ECE).
5. **Explainability:** Grad-CAM (with quantitative `% CAM energy inside brain mask`: mean **85.63%**), LIME superpixel explanations, and SHAP (`log-sigma-1-0-mm-3D_firstorder_Median`, `wavelet-H_glcm_Correlation`, etc.).

---

## 4. Key Test-Set Results
| Model | Val Acc | Test Acc | Macro F1 | ROC-AUC | 95% Acc CI |
|---|---:|---:|---:|---:|---|
| **Ensemble (3 CNNs, TTA soft voting)** | **0.9885** | **0.9872** | **0.9871** | **0.9991** | **[0.9796, 0.9949]** |
| EfficientNet-B3 | 0.9872 | 0.9860 | 0.9858 | 0.9983 | [0.9770, 0.9936] |
| Stacking ensemble | 0.9872 | 0.9847 | 0.9845 | 0.9982 | [0.9758, 0.9923] |
| DenseNet121 | 0.9808 | 0.9847 | 0.9845 | 0.9992 | [0.9758, 0.9923] |
| RegNetY-3.2GF | 0.9872 | 0.9834 | 0.9833 | 0.9967 | [0.9745, 0.9911] |
| Fusion (radiomics + deep) | 0.9872 | 0.9834 | 0.9833 | 0.9953 | [0.9745, 0.9911] |
| RegNetY-3.2GF features + SVM | 0.9808 | 0.9809 | 0.9807 | 0.9976 | [0.9707, 0.9898] |
| XGBoost (best radiomics) | 0.9361 | 0.9413 | 0.9409 | 0.9856 | [0.9247, 0.9566] |
| LightGBM | 0.9400 | 0.9349 | 0.9345 | 0.9864 | [0.9171, 0.9515] |
| SVM | 0.9349 | 0.9273 | 0.9270 | 0.9877 | [0.9082, 0.9452] |
| ExtraTrees | 0.9170 | 0.9222 | 0.9218 | 0.9872 | [0.9031, 0.9401] |
| RandomForest | 0.9106 | 0.9171 | 0.9167 | 0.9823 | [0.8954, 0.9362] |
| LogReg | 0.8825 | 0.8673 | 0.8670 | 0.9671 | [0.8444, 0.8903] |

---

## 5. Repository Structure
```text
multimedia-proj/
├── project2-braintumor-v3-advanced.ipynb   # Executed end-to-end pipeline notebook
├── brain_tumor_ai_project_description.tex  # Course project specification
├── requirements.txt                        # Local .venv Python dependencies
├── README.md                               # Project documentation
├── brain_tumor_project.zip                 # Packaged outputs archive
├── docs/                                   # LaTeX sources & compiled PDF deliverables
│   ├── proposal.tex / proposal.pdf
│   ├── literature_review.tex / literature_review.pdf
│   ├── final_report.tex / final_report.pdf
│   └── presentation.tex / presentation.pdf
└── outputs/
    ├── config.json
    ├── README.md
    ├── requirements.txt
    ├── figures/                            # 21 generated figures (EDA, QC, ROC, Grad-CAM, LIME, SHAP)
    ├── models/                             # 12 saved models (.pth, .joblib)
    └── results/                            # 17 CSV/NPY/TXT result tables & summary
```

---

## 6. How to Reproduce
1. Activate or create the Python environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run all cells in `project2-braintumor-v3-advanced.ipynb` (seed `42` is fixed in `outputs/config.json`). When running locally outside Kaggle, the notebook automatically downloads `masoudnickparvar/brain-tumor-mri-dataset` via `kagglehub` into `./kagglehub_cache` and writes all artifacts to `./outputs`.

---

## 7. Ethical Considerations & Limitations
- Uses only public, de-identified MRI data (`masoudnickparvar/brain-tumor-mri-dataset` / Cheng et al., 2015).
- Images are 2D slices without patient identifiers, so strict patient-level splitting is not possible (duplicate slices are removed via SHA-256 hashing prior to splitting).
- Models are for academic research and educational evaluation only and are **not** clinically validated or intended for diagnostic use.
