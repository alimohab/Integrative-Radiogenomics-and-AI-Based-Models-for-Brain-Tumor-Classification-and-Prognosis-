# Integrative Radiogenomics and AI-Based Models for Brain Tumor Classification and Prognosis

**Course:** Multimedia Analytics (DSAI 413), Final Project, Fall 2026
**Institution:** Zewail City of Science, Technology and Innovation, School of Computational Sciences and Artificial Intelligence
**Instructor:** Dr. Saeed Mohsen

**Team**

| Name | Student ID |
|---|---|
| Ali Mohab | 202300786 |
| Mostafa Nashaat | 202202075 |
| Mohamed Hatem | 202301610 |
| Mohamed Osama | 202201273 |

A reproducible AI pipeline that classifies brain MRI slices into **glioma**, **meningioma** and **pituitary tumor**. It compares handcrafted PyRadiomics features with classical machine learning, three fine-tuned CNNs, hybrid and fusion models, and ensembles, and explains the predictions with Grad-CAM, LIME and SHAP.

**Best model:** a soft-voting ensemble of three CNNs reaches **98.72% test accuracy** (95% CI 97.96–99.49%), macro F1 0.9871 and ROC-AUC 0.9991 on 784 held-out images.

> **Scope.** The project brief asks for at least one primary classification task, and survival prediction is optional. We chose the brief's first task (glioma vs. meningioma vs. pituitary) on the Figshare dataset. That dataset has no genomic or clinical data, so this repository covers **MRI-based classification only**: there is no IDH or radiogenomic prediction and no survival model. Extending to BraTS for grading and prognosis is listed under future work.

---

## 1. How this repository meets the project brief

| Brief requirement | Where it is |
|---|---|
| Task 1: Literature review (8–10 papers, 5+ recent) | `docs/literature_review.pdf`, notebook section 2 |
| Task 2: Data collection, quality control, preprocessing, 70/15/15 split | Notebook sections 4–5, `outputs/results/quality_control.csv`, `outputs/results/data_split.csv`, `outputs/figures/data_overview.png`, `preprocessing_steps.png`, `augmentation.png` |
| Task 3: Feature extraction (PyRadiomics and deep features) | Notebook section 6, `outputs/results/radiomic_features.csv`, `outputs/results/RegNetY-3.2GF_deep_features.npy` |
| Task 4: At least two models, including at least one deep learning model | 13 models: 6 classical, 3 CNNs, 2 hybrids, 2 ensembles (notebook sections 6.2, 8, 9) |
| Task 5: Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, sensitivity, specificity, cross-validation | Notebook section 10, `outputs/results/test_results.csv`, `per_class_metrics.csv`, `cross_validation.csv`, `outputs/figures/confusion_matrices.png`, `roc_curves.png` |
| Task 6: Explainability | Notebook section 11, Grad-CAM, LIME, SHAP and feature-importance figures in `outputs/figures/` |
| Task 7: Repository, README, requirements, reproducible code, trained models, figures | This README, `requirements.txt`, the notebook, `outputs/models/`, `outputs/figures/`, `outputs/results/` |
| Deliverables: proposal, report, presentation | `docs/proposal.pdf`, `docs/final_report.pdf`, `docs/presentation.pdf` (LaTeX sources next to each PDF) |

---

## 2. Dataset

**Dataset used:** the **Figshare Brain Tumor MRI Dataset** option from the brief (Cheng et al., 2015), downloaded through the Kaggle *Brain Tumor MRI Dataset* by Masoud Nickparvar (`masoudnickparvar/brain-tumor-mri-dataset`, version 2).

- **What the Kaggle version contains:** it combines the Figshare dataset (3,064 T1-weighted contrast-enhanced slices from 233 patients) with images from the SARTAJ dataset, and adds a *no tumor* class from Br35H. According to the dataset's documentation, the glioma images come from Figshare because SARTAJ's glioma labels were found to be unreliable.
- **What we used:** only the three tumor classes (`glioma`, `meningioma`, `pituitary`), 1,800 images each, 5,400 in total. The *no tumor* class is not used. Kaggle's own Training/Testing folders are pooled and split again (see below).
- **Sources:**
  - Figshare dataset: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427 (Cheng et al., 2015)
  - Kaggle compilation: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset (see the page for its licence)
  - The images are de-identified 2D slices. No patient information is used or shared.

### Quality control (`outputs/results/quality_control.csv`)

| Check | Result |
|---|---:|
| Images indexed | 5,400 |
| Unreadable images | 0 |
| Exact duplicates removed (MD5 hash of the image pixels) | 179 |
| Duplicate hashes with conflicting labels | 0 |
| **Images after QC** | **5,221** (glioma 1,779, meningioma 1,684, pituitary 1,758) |

### Split (`outputs/results/data_split.csv`)
Stratified 70% / 15% / 15% split, made **after** duplicate removal, seed 42: train 3,654, validation 783, test 784. The radiomics models are tuned with 3-fold cross-validation on the training set, then assessed with 5-fold stratified cross-validation on the training and validation sets together.

---

## 3. Pipeline

1. **Preprocessing.** Crop to the brain (Otsu threshold and largest contour), resize to 224×224 for radiomics and 288×288 for the CNNs, median denoising, CLAHE and min-max intensity normalization, and an approximate skull-stripping brain mask (largest head contour eroded to remove the skull rim). Registration is not needed because the data are single 2D slices. CNN training augmentation: random resized crop, horizontal flip, rotation (±15°), small translation, brightness/contrast jitter, random erasing, and MixUp/CutMix.
2. **Feature extraction.**
   - **PyRadiomics, 565 features** inside the brain mask: `shape2D`, `firstorder`, `glcm`, `glrlm`, `glszm`, `gldm` and `ngtdm` features from the original image, LoG-filtered images (σ = 1, 3, 5 mm) and wavelet images, with `binWidth=8`.
   - **Deep features** from the penultimate layer of the fine-tuned RegNetY-3.2GF.
3. **Models (13).**
   - *Classical ML on radiomics:* Logistic Regression, SVM, Random Forest, ExtraTrees, XGBoost and LightGBM, each tuned by grid search with 3-fold CV.
   - *Deep learning (transfer learning, 288 px):* EfficientNet-B3, DenseNet121 and RegNetY-3.2GF. Training uses AdamW (weight decay 0.05), One-Cycle learning rate, mixed precision, gradient clipping 2.0, label smoothing 0.1, MixUp/CutMix (p = 0.5), EMA weights (decay 0.998), 18 epochs, and horizontal-flip test-time augmentation.
   - *Hybrids and ensembles:* RegNetY deep features + SVM; fusion of radiomic and deep features with logistic regression; soft-voting ensemble of the 3 CNNs; stacking ensemble.
4. **Evaluation.** Accuracy, precision, recall, macro F1, ROC-AUC, per-class sensitivity and specificity, confusion matrices, ROC curves, 5-fold CV, bootstrap 95% confidence intervals (2,000 resamples of the test set for accuracy, 500 for macro F1), McNemar tests between models, and expected calibration error (ECE).
5. **Explainability.** Grad-CAM for all three CNNs, including misclassified cases, and a quantitative check of how much of the Grad-CAM energy falls inside the brain mask; LIME superpixel explanations; SHAP for the radiomics model; Random Forest feature importance.
6. **Demonstration.** Notebook section 12 runs the trained models on new images (`outputs/figures/demo_predictions.png`).

---

## 4. Results (held-out test set, 784 images)

| Model | Val Acc | Test Acc | Macro F1 | ROC-AUC | Sensitivity | Specificity | 95% CI (Acc) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Ensemble (3 CNNs, TTA soft voting)** | **0.9885** | **0.9872** | **0.9871** | **0.9991** | **0.9871** | **0.9936** | **[0.9796, 0.9949]** |
| EfficientNet-B3 | 0.9872 | 0.9860 | 0.9858 | 0.9983 | 0.9858 | 0.9930 | [0.9770, 0.9936] |
| Stacking ensemble | 0.9872 | 0.9847 | 0.9845 | 0.9982 | 0.9845 | 0.9924 | [0.9758, 0.9923] |
| DenseNet121 | 0.9808 | 0.9847 | 0.9845 | 0.9992 | 0.9845 | 0.9923 | [0.9758, 0.9923] |
| RegNetY-3.2GF | 0.9872 | 0.9834 | 0.9833 | 0.9967 | 0.9833 | 0.9918 | [0.9745, 0.9911] |
| Fusion (radiomics + deep) | 0.9872 | 0.9834 | 0.9833 | 0.9953 | 0.9833 | 0.9917 | [0.9745, 0.9911] |
| RegNetY-3.2GF features + SVM | 0.9808 | 0.9809 | 0.9807 | 0.9976 | 0.9806 | 0.9904 | [0.9707, 0.9898] |
| XGBoost (best radiomics) | 0.9361 | 0.9413 | 0.9409 | 0.9856 | 0.9413 | 0.9708 | [0.9247, 0.9566] |
| LightGBM | 0.9400 | 0.9349 | 0.9345 | 0.9864 | 0.9348 | 0.9677 | [0.9171, 0.9515] |
| SVM | 0.9349 | 0.9273 | 0.9270 | 0.9877 | 0.9272 | 0.9639 | [0.9082, 0.9452] |
| ExtraTrees | 0.9170 | 0.9222 | 0.9218 | 0.9872 | 0.9223 | 0.9613 | [0.9031, 0.9401] |
| RandomForest | 0.9106 | 0.9171 | 0.9167 | 0.9823 | 0.9173 | 0.9587 | [0.8954, 0.9362] |
| LogReg | 0.8825 | 0.8673 | 0.8670 | 0.9671 | 0.8669 | 0.9340 | [0.8444, 0.8903] |

Precision, recall and the full per-class tables are in `outputs/results/test_results.csv` and `per_class_metrics.csv`.

**Main findings**
- **Deep learning vs. radiomics.** The best CNN beats the best radiomics model by 4.5 points of macro F1 (0.9858 vs. 0.9409). McNemar tests show that the ensemble is significantly better than every radiomics model (p < 1e-7), but **not** significantly better than the individual CNNs, the hybrids or the stacking ensemble (p ≥ 0.07). The top deep models are statistically tied.
- **Hardest class:** meningioma (ensemble sensitivity 0.976, specificity 0.993).
- **Calibration:** the label-smoothed CNNs are less well calibrated than XGBoost (ECE about 0.098 vs. 0.033), so their probabilities would need temperature scaling before any thresholding.
- **Explainability:** on average, 85.6% of Grad-CAM energy falls inside the brain mask (`outputs/results/gradcam_brain_focus.csv`), so the CNNs mostly look at brain tissue rather than background or skull. SHAP shows that LoG-filtered first-order features and wavelet texture features drive the radiomics model. The top features are `log-sigma-1-0-mm-3D_firstorder_Median`, `wavelet-H_glcm_Correlation` and `log-sigma-3-0-mm-3D_firstorder_Median`.

---

## 5. Repository structure

```text
.
├── project2-braintumor-v3-advanced.ipynb   # Full pipeline, executed end to end (all outputs saved)
├── requirements.txt                        # Python dependencies
├── brain_tumor_ai_project_description.tex  # Project brief (LaTeX copy)
├── README.md
├── docs/                                   # Written deliverables (LaTeX source + PDF)
│   ├── proposal.tex / proposal.pdf
│   ├── literature_review.tex / literature_review.pdf
│   ├── final_report.tex / final_report.pdf
│   └── presentation.tex / presentation.pdf
└── outputs/
    ├── README.md                           # Short description of the outputs
    ├── config.json                         # Seed and hyperparameters
    ├── figures/                            # 21 figures: EDA, QC, preprocessing, learning curves, ROC, confusion matrices, Grad-CAM, LIME, SHAP
    ├── models/                             # 12 trained models (.pth CNN weights, .joblib scikit-learn pipelines)
    └── results/                            # Metrics tables, CV, bootstrap CIs, McNemar, ECE, data split, radiomic and deep features, summary
```

The `.zip`/`.rar` archive for Moodle is built locally and is not stored in Git, because of GitHub's file-size limit.

---

## 6. How to reproduce

**Environment used:** Python 3.10 on Windows with an NVIDIA GPU. The notebook also runs on Kaggle with a GPU.

1. Install the dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Install the PyTorch build that matches your CUDA version from https://pytorch.org if the default one does not see your GPU. PyRadiomics has no official wheels for recent Python versions; on Windows with Python 3.10, `requirements.txt` installs the prebuilt wheel we used.
2. Set up Kaggle API credentials (`~/.kaggle/kaggle.json`) so that `kagglehub` can download the dataset.
3. Open `project2-braintumor-v3-advanced.ipynb` and choose **Run All**. Locally, the notebook downloads `masoudnickparvar/brain-tumor-mri-dataset` into `./kagglehub_cache` and writes everything to `./outputs`. On Kaggle, it reads `/kaggle/input` and writes to `/kaggle/working/outputs`.
4. The seed (42) and all hyperparameters are in `outputs/config.json`. GPU nondeterminism can change the last decimal places of the CNN results.

### Using the trained models without retraining
```python
import torch, torchvision, joblib

model = torchvision.models.efficientnet_b3()
model.classifier[1] = torch.nn.Linear(1536, 3)
model.load_state_dict(torch.load("outputs/models/EfficientNet-B3.pth", map_location="cpu"))
model.eval()   # input: 288x288 slice, preprocessed as in notebook section 5

xgb = joblib.load("outputs/models/XGBoost.joblib")   # input: the 565 PyRadiomics features
```
Class order: `["glioma", "meningioma", "pituitary"]`.

---

## 7. Ethics and limitations

- **Public, de-identified data only.** No attempt is made to identify patients, and no private information is used.
- **Possible patient overlap between splits.** The Kaggle images carry no patient IDs, and Figshare has several slices per patient. Hashing removes exact duplicates, but different slices of the same patient can still end up in both training and test sets. This probably makes the test scores **optimistic**. A patient-level split using the patient IDs in the original Figshare `.mat` files would give a stricter estimate.
- **Mixed sources.** The Kaggle dataset combines Figshare and SARTAJ images, which differ in acquisition and preprocessing. The models may partly learn source-specific differences.
- **2D, single sequence.** Only T1 contrast-enhanced slices are used. There are no 3D volumes, no multi-parametric MRI (FLAIR, T2) and no clinical or genomic variables.
- **No external validation.** All results come from one internal held-out split. These models are for research and teaching only and are **not** clinically validated.

---

## 8. Future work
- Patient-level splitting on the original Figshare data.
- External validation on another dataset.
- BraTS 3D multi-parametric MRI for segmentation, LGG vs. HGG grading and survival prediction (the "prognosis" part of the project title).
- Temperature scaling to calibrate the CNNs.

---

## 9. Main references
1. Cheng J. et al. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE* 10(10): e0140381.
2. van Griethuysen J.J.M. et al. (2017). Computational radiomics system to decode the radiographic phenotype. *Cancer Research* 77(21): e104–e107.
3. Selvaraju R.R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
4. Lundberg S.M., Lee S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
5. Ribeiro M.T., Singh S., Guestrin C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD*.

The full list is in `docs/literature_review.pdf` and `docs/final_report.pdf`.
