# Integrative Radiogenomics and AI-Based Models for Brain Tumor Classification and Prognosis

**Final Project, Multimedia Analytics (DSAI 413), Fall 2026**<br>
Zewail City of Science, Technology and Innovation, School of Computational Sciences and Artificial Intelligence<br>
Instructor: Dr. Saeed Mohsen

| Team member | Student ID |
|---|---|
| Ali Mohab | 202300786 |
| Mostafa Nashaat | 202202075 |
| Mohamed Hatem | 202301610 |
| Mohamed Osama | 202201273 |

This project is a reproducible AI pipeline that classifies brain MRI slices as **glioma**, **meningioma** or **pituitary tumor**. It compares 13 models (radiomics with classical machine learning, fine-tuned CNNs, hybrids and ensembles) and explains their predictions with Grad-CAM, LIME, SHAP and feature importance.

**Main result:** on 450 test slices from **35 patients the models never saw in training**, a soft-voting ensemble of three CNNs reaches **95.78% accuracy** (95% CI 91.6–98.7%), macro F1 0.9535 and ROC-AUC 0.9940. It classifies 34 of the 35 patients correctly.

The full pipeline is in [project2-braintumor-v4-patient-split.ipynb](project2-braintumor-v4-patient-split.ipynb), and its figures, tables and trained models are in [outputs_patient_split](outputs_patient_split).

## Contents

1. [Problem and objectives](#1-problem-and-objectives)
2. [Project requirements and where to find them](#2-project-requirements-and-where-to-find-them)
3. [Dataset](#3-dataset)
4. [Method](#4-method)
5. [Results](#5-results)
6. [Explainability](#6-explainability)
7. [How to run](#7-how-to-run)
8. [Repository structure](#8-repository-structure)
9. [Ethics and limitations](#9-ethics-and-limitations)
10. [Conclusion and future work](#10-conclusion-and-future-work)
11. [References](#11-references)

---

## 1. Problem and objectives

Glioma, meningioma and pituitary tumors need different treatment, and reading MRI scans by hand takes time and expertise. The question here is how well AI models can tell the three types apart from a single contrast-enhanced MRI slice, and what the models base their decision on.

The objectives are to:

- build a reproducible preprocessing and quality-control pipeline for brain MRI;
- extract radiomic features (PyRadiomics) and deep features (CNNs);
- train and compare classical, deep learning, hybrid and ensemble models on the same split;
- evaluate them with standard metrics, cross-validation and statistical tests;
- explain the predictions and state the clinical limitations.

**Scope.** The brief asks for at least one primary classification task and makes survival prediction optional. We chose its first task, glioma vs. meningioma vs. pituitary tumor. The dataset has no genomic, clinical or survival data, so this project covers **MRI-based classification only**: it does not predict IDH status or prognosis.

---

## 2. Project requirements and where to find them

### Required tasks

| Task | What we did | Where |
|---|---|---|
| 1. Literature review | 19 studies (10 from 2021–2026) and the research gaps | [literature_review.pdf](docs/literature_review.pdf), notebook section 2 |
| 2. Data collection and preprocessing | Quality control, duplicate check, cropping, resizing, denoising, normalization, approximate skull stripping, augmentation, 70/15/15 split by patient | Notebook sections 4–5, [quality_control.csv](outputs_patient_split/results/quality_control.csv), [data_split.csv](outputs_patient_split/results/data_split.csv) |
| 3. Feature extraction | 567 PyRadiomics features (shape, first-order, texture, LoG, wavelet) and CNN deep features | Notebook sections 6 and 9 |
| 4. Model development | 13 models: 6 classical, 3 CNNs, 2 hybrid/fusion, 2 ensembles | Notebook sections 6.2, 8 and 9 |
| 5. Model evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrices, sensitivity, specificity, 5-fold cross-validation, per-patient accuracy | Notebook section 10, [test_results.csv](outputs_patient_split/results/test_results.csv), [cross_validation.csv](outputs_patient_split/results/cross_validation.csv) |
| 6. Explainability | Grad-CAM, LIME, SHAP and feature importance | Notebook section 11, [figures](outputs_patient_split/figures) |
| 7. Documentation and reproducibility | README, requirements file, executed notebook, trained models, figures and tables | This repository |

Dice, IoU and Hausdorff distance do not apply, because this is a classification task and not a segmentation task.

### Deliverables

| Deliverable | Weight | File |
|---|---:|---|
| Project proposal | 10% | [docs/proposal.pdf](docs/proposal.pdf) |
| Literature review | 10% | [docs/literature_review.pdf](docs/literature_review.pdf) |
| Working code | 25% | [project2-braintumor-v4-patient-split.ipynb](project2-braintumor-v4-patient-split.ipynb), [predict.py](predict.py) |
| Experimental results | 20% | [results](outputs_patient_split/results), [figures](outputs_patient_split/figures) |
| Final report | 25% | [docs/final_report.pdf](docs/final_report.pdf) |
| Presentation and demonstration | 10% | [docs/presentation.pdf](docs/presentation.pdf), demo with [predict.py](predict.py) |

---

## 3. Dataset

We used the **Figshare Brain Tumor MRI Dataset** from the brief: 3,064 T1-weighted contrast-enhanced slices from 233 patients, with the tumor type, a patient code and a hand-drawn tumor outline for each slice.

| Source | Used for | Licence |
|---|---|---|
| [Figshare: brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) (Cheng et al., 2015) | Training and all results in this README | CC BY 4.0 |
| [Kaggle: Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), version 2: Figshare and SARTAJ images | JPEG copies of 15 Figshare test slices in `samples/`, for the `predict.py` demo | CC BY 4.0 |

**Why not BraTS?** The brief recommends BraTS but allows Figshare when time or computing resources are limited. Figshare also has labels for all three tumor types in our task, while BraTS is mainly a glioma dataset.

**Quality control**

| Check | Result |
|---|---:|
| Images | 3,064 |
| Unreadable images | 0 |
| Duplicate images | 0 |
| Patients with more than one tumor type | 0 |
| **Images and patients after quality control** | **3,064 from 233 patients** |

**Split** (70/15/15 by patient, stratified by tumor type, seed 42). Each cell shows slices, with patients in brackets. No patient is in more than one set.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Glioma | 933 (62) | 261 (13) | 232 (14) | 1,426 (89) |
| Meningioma | 510 (57) | 99 (13) | 99 (12) | 708 (82) |
| Pituitary | 662 (44) | 149 (9) | 119 (9) | 930 (62) |
| **Total** | **2,105 (163)** | **509 (35)** | **450 (35)** | **3,064 (233)** |

![Class distribution and data overview](outputs_patient_split/figures/data_overview.png)

---

## 4. Method

```mermaid
flowchart LR
    A[MRI slices] --> B[Quality control<br>and split by patient]
    B --> C[Preprocessing]
    C --> D[PyRadiomics<br>567 features]
    C --> E[3 fine-tuned CNNs]
    D --> F[6 classical models]
    E --> G[Hybrid and fusion]
    D --> G
    E --> H[Ensembles]
    F --> H
    F --> I[Evaluation and<br>explainability]
    E --> I
    G --> I
    H --> I
```

### Preprocessing

1. Crop to the brain (Otsu threshold and largest contour).
2. Resize to 224×224 for radiomics and 288×288 for the CNNs.
3. Median denoising, CLAHE contrast enhancement and min-max normalization.
4. Approximate skull stripping: the head outline is eroded to make a brain mask, which the radiomic features use.
5. Augmentation, CNN training only: random crop, flip, rotation, translation, brightness/contrast, random erasing, MixUp and CutMix.

Registration is not needed, because the data are separate 2D slices.

![Preprocessing steps](outputs_patient_split/figures/preprocessing_steps.png)

### Feature extraction

- **Radiomic features:** 567 PyRadiomics features inside the brain mask: shape, first-order intensity and texture (GLCM, GLRLM, GLSZM, GLDM, NGTDM), from the original, LoG-filtered (σ = 1, 3, 5) and wavelet images.
- **Deep features:** the last layer before the classifier of the fine-tuned EfficientNet-B3, the best CNN on the validation set.

### Models

| Type | Models | Training |
|---|---|---|
| Classical ML | Logistic Regression, SVM, Random Forest, ExtraTrees, XGBoost, LightGBM | Radiomic features, grid search with 3-fold cross-validation grouped by patient |
| Deep learning | EfficientNet-B3, DenseNet121, RegNetY-3.2GF | ImageNet weights, 18 epochs, AdamW, One-Cycle learning rate, label smoothing, EMA weights, flip test-time augmentation (TTA) |
| Hybrid and fusion | EfficientNet-B3 features + SVM; radiomic + deep features with logistic regression | Trained on the training set |
| Ensembles | Soft voting of the 3 CNNs; stacking | Stacking is trained on the validation set |

The CNN settings are in [config.json](outputs_patient_split/config.json), and the tuned settings of the classical models are in [cross_validation.csv](outputs_patient_split/results/cross_validation.csv).

### Tools

Python, NumPy, Pandas, scikit-learn, OpenCV, SimpleITK, PyRadiomics, PyTorch, XGBoost, LightGBM, SHAP, LIME, Matplotlib, Seaborn, Jupyter, LaTeX and GitHub.

---

## 5. Results

### Test set (450 slices from 35 patients)

Precision, recall and F1 are macro averages. Macro recall is the same as mean sensitivity. The confidence intervals resample whole patients, because slices of one patient are not independent.

| Model | Accuracy | 95% CI | Per-patient accuracy | Precision | Recall / Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| **Ensemble (3 CNNs, soft voting)** | **0.9578** | 0.916–0.987 | 34/35 | 0.9526 | 0.9545 | 0.9773 | **0.9535** | 0.9940 |
| Fusion (radiomics + deep) | 0.9533 | 0.904–0.988 | 34/35 | 0.9466 | 0.9530 | 0.9754 | 0.9496 | 0.9938 |
| Stacking ensemble | 0.9533 | 0.902–0.990 | 33/35 | 0.9447 | 0.9555 | 0.9765 | 0.9496 | 0.9896 |
| EfficientNet-B3 | 0.9533 | 0.904–0.987 | 34/35 | 0.9465 | 0.9511 | 0.9753 | 0.9487 | 0.9955 |
| EfficientNet-B3 features + SVM | 0.9511 | 0.902–0.985 | 33/35 | 0.9449 | 0.9483 | 0.9739 | 0.9464 | 0.9926 |
| RegNetY-3.2GF | 0.9511 | 0.910–0.981 | 33/35 | 0.9475 | 0.9425 | 0.9726 | 0.9449 | 0.9859 |
| DenseNet121 | 0.9467 | 0.890–0.985 | 33/35 | 0.9378 | 0.9454 | 0.9725 | 0.9414 | 0.9889 |
| Logistic Regression | 0.8556 | 0.773–0.919 | 32/35 | 0.8404 | 0.8557 | 0.9250 | 0.8468 | 0.9643 |
| SVM | 0.8511 | 0.743–0.926 | 30/35 | 0.8410 | 0.8567 | 0.9251 | 0.8447 | 0.9557 |
| ExtraTrees | 0.8511 | 0.754–0.919 | 30/35 | 0.8353 | 0.8509 | 0.9243 | 0.8410 | 0.9584 |
| Random Forest | 0.8489 | 0.760–0.911 | 29/35 | 0.8340 | 0.8462 | 0.9216 | 0.8386 | 0.9596 |
| LightGBM (best radiomics on validation) | 0.8422 | 0.739–0.914 | 30/35 | 0.8265 | 0.8350 | 0.9184 | 0.8293 | 0.9528 |
| XGBoost | 0.8400 | 0.738–0.913 | 29/35 | 0.8242 | 0.8297 | 0.9157 | 0.8262 | 0.9525 |

The best model was chosen on the validation set, where the ensemble also has the highest accuracy (0.9823). The test set was not used for training or for choosing a model.

### Best model, by class

| Class | Sensitivity | Specificity | Precision | AUC |
|---|---:|---:|---:|---:|
| Glioma | 0.9612 | 0.9633 | 0.9654 | 0.9935 |
| Meningioma | 0.9192 | 0.9715 | 0.9010 | 0.9895 |
| Pituitary | 0.9832 | 0.9970 | 0.9915 | 0.9990 |

![Confusion matrices](outputs_patient_split/figures/confusion_matrices.png)

![ROC curves](outputs_patient_split/figures/roc_curves.png)

### 5-fold cross-validation (radiomics models, grouped by patient)

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|:---:|:---:|:---:|
| SVM | 0.8402 ± 0.0515 | 0.8197 ± 0.0536 | 0.9445 ± 0.0271 |
| Logistic Regression | 0.8379 ± 0.0526 | 0.8169 ± 0.0542 | 0.9470 ± 0.0298 |
| LightGBM | 0.8259 ± 0.0477 | 0.8021 ± 0.0528 | 0.9428 ± 0.0260 |
| XGBoost | 0.8217 ± 0.0482 | 0.7981 ± 0.0529 | 0.9419 ± 0.0273 |
| Random Forest | 0.8122 ± 0.0405 | 0.7871 ± 0.0431 | 0.9362 ± 0.0237 |
| ExtraTrees | 0.8116 ± 0.0474 | 0.7867 ± 0.0499 | 0.9364 ± 0.0235 |

The CNNs were not cross-validated because of training time. They are assessed on the validation and test sets, with bootstrap confidence intervals.

### What the results show

- **CNNs beat radiomics.** The ensemble is 10 to 12 points more accurate than every radiomics model, and the confidence interval of each difference stays above 0.
- **The top models are tied.** The ensemble is at most 1.1 points better than the single CNNs, the hybrids and stacking, and those intervals include 0. EfficientNet-B3 alone (95.33%) is a simpler choice with almost the same accuracy.
- **Meningioma is the hardest class** (sensitivity 0.919). Of the ensemble's 19 errors, 16 are confusions between glioma and meningioma.
- **The confidence interval is wide**, because the test set has only 35 patients and most errors come from a few of them.
- **The probabilities are not well calibrated.** The expected calibration error is 0.102 for the ensemble, so its probabilities should not be read as exact.

---

## 6. Explainability

| Method | Used on | What it shows |
|---|---|---|
| Grad-CAM | The 3 CNNs, including wrong predictions | Image regions that drive each prediction |
| LIME | EfficientNet-B3 | Image patches that support the predicted class |
| SHAP | XGBoost | Contribution of each radiomic feature |
| Feature importance | Random Forest | Overall ranking of radiomic features |

### Do the CNNs look at the tumor?

The tumor outlines let us check this. We compared the Grad-CAM heatmaps of all test slices with two simple heatmaps that know nothing about the image.

| Heatmap | Energy inside the brain | Energy inside the tumor | Peak inside the tumor |
|---|---:|---:|---:|
| Baseline: evenly spread | 73.7% | 2.7% | 2.7% |
| Baseline: blob in the image centre | 96.1% | 6.6% | 15.8% |
| EfficientNet-B3 | 81.2% | 6.5% | 12.4% |
| DenseNet121 | 87.4% | 6.2% | 20.0% |
| RegNetY-3.2GF | 92.9% | 12.8% | 32.7% |

- **Only RegNetY-3.2GF clearly beats both baselines** for energy inside the tumor. On that measure, EfficientNet-B3 and DenseNet121 do no better than a blob in the image centre.
- **Most of the energy is outside the tumor**, even for RegNetY-3.2GF. Grad-CAM is coarse, so part of this is blur around the tumor, but the results do not show that the CNNs rely mainly on the tumor itself.

![Grad-CAM for RegNetY-3.2GF, with the tumor outlined in white](outputs_patient_split/figures/gradcam_RegNetY-3.2GF.png)

### Which radiomic features matter?

SHAP ranks the median intensity after LoG filtering and wavelet texture highest: `log-sigma-1-0-mm-3D_firstorder_Median`, `wavelet-H_glcm_Correlation` and `log-sigma-3-0-mm-3D_firstorder_Median`.

![SHAP feature importance](outputs_patient_split/figures/shap_bar.png)

---

## 7. How to run

Run every command from the project folder. `requirements.txt` was made for Python 3.10 on Windows. The results come from a Kaggle run with a T4 GPU, and its package versions are in [outputs_patient_split/requirements.txt](outputs_patient_split/requirements.txt).

### Install

```bash
git clone https://github.com/alimohab/Integrative-Radiogenomics-and-AI-Based-Models-for-Brain-Tumor-Classification-and-Prognosis-.git
cd Integrative-Radiogenomics-and-AI-Based-Models-for-Brain-Tumor-Classification-and-Prognosis-
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`. For GPU training, install the PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org).

### Demo: predict with the trained models

The trained models are included, so no training is needed, and a CPU is enough.

```bash
python predict.py                  # one random sample from each class
python predict.py path/to/scan.jpg # your own image
```

The script prints the predicted class and the probability of each class, using the ensemble of the three CNNs saved in `outputs_patient_split/models`. Without an image path, it uses `samples/`: five slices of each tumor type, each from a different test patient, chosen at random. The file names are the slice numbers in the Figshare dataset. One of the 15, glioma `828.jpg`, is misclassified as meningioma.

As a check, we ran the script on JPEG copies of 445 of the 450 test slices (the other five could not be matched). It classified 427 slices (95.96%) and 34 of 35 patients correctly, in line with the notebook. It always answers with one of the three tumor types, so do not use it on healthy scans or on images that are not brain MRI.

### Retrain everything

1. Import `project2-braintumor-v4-patient-split.ipynb` into Kaggle and turn on **GPU T4** and **Internet**.
2. Optional: set `QUICK_TEST = True` in the setup cell for a short check that everything runs. Its scores mean nothing.
3. With `QUICK_TEST = False`, choose **Save Version → Save & Run All**. The run takes about 2.5 hours.
4. The notebook downloads the data from Figshare (about 880 MB), trains the 13 models and saves everything to `/kaggle/working/outputs_patient_split`, plus a zip file.

It also runs locally in Jupyter with an NVIDIA GPU and writes to `./outputs_patient_split`, which replaces the files in the repository. The seed is fixed (42), but GPU training can still change the results slightly.

---

## 8. Repository structure

```text
.
├── README.md
├── requirements.txt                             # Python dependencies
├── project2-braintumor-v4-patient-split.ipynb   # Full pipeline, with all outputs saved
├── project2-braintumor-v3-advanced.ipynb        # Pipeline on the Kaggle dataset
├── predict.py                                   # Demo: predict a tumor type from an image
├── samples/                                     # 15 test slices for the demo
├── docs/
│   ├── proposal.pdf
│   ├── literature_review.pdf
│   ├── final_report.pdf
│   └── presentation.pdf
├── outputs_patient_split/                       # Results described in this README
│   ├── config.json                              # Seed and hyperparameters
│   ├── figures/                                 # 21 figures
│   ├── models/                                  # 12 trained model files
│   └── results/                                 # Metrics, cross-validation, tests, data split, features
└── outputs/                                     # Kaggle dataset results and models, same layout
```

Soft voting has no file of its own, because it averages the three CNNs. That is why there are 13 models but 12 model files.

---

## 9. Ethics and limitations

**Ethics**
- We use only public, de-identified images, and their sources and licences are listed in [section 3](#3-dataset).
- The patient codes are used only to keep the slices of a patient together. We made no attempt to identify anyone, and the repository contains no private patient information.
- **This is a course project, not a medical device.** It has had no external or clinical validation and must not be used for diagnosis.

**Limitations**
- **Small test set.** 35 test patients give wide confidence intervals, and we used a single split. Repeating it over several patient splits would be more reliable.
- **Validation scores are optimistic.** The validation set is used to pick the best epoch and the best model, and to train the stacking model. The test set is not used for any of these.
- **Limited input.** Each prediction uses a single 2D slice, with no 3D volume, other MRI sequences or clinical data.
- **Radiomics on the whole brain.** The features describe the whole brain and not the tumor, which may explain part of the gap to the CNNs.
- **Generalizability and bias.** There is no external test set and no information on age, sex or scanner, so we cannot check how well the models work for other hospitals or patient groups.

---

## 10. Conclusion and future work

With a strict split by patient, fine-tuned CNNs classify the three tumor types with about 96% accuracy and clearly beat whole-brain radiomics. Combining models adds little over the best single CNN. The Grad-CAM check also shows that high accuracy does not prove that a model looks at the tumor.

Next steps:

1. Cross-validate the CNNs by patient, as already done for the radiomics models, and test on an external dataset.
2. Extract radiomic features from the tumor region, using the tumor outlines.
3. Calibrate the CNN probabilities, for example with temperature scaling.
4. Use BraTS or UCSF-PDGM for tumor grading, IDH prediction and survival analysis, which would cover the radiogenomics and prognosis parts of the project title.

---

## 11. References

1. Cheng J. et al. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE* 10(10): e0140381.
2. van Griethuysen J.J.M. et al. (2017). Computational radiomics system to decode the radiographic phenotype. *Cancer Research* 77(21): e104–e107.
3. Selvaraju R.R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
4. Lundberg S.M., Lee S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
5. Ribeiro M.T., Singh S., Guestrin C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD*.

The full list is in the [literature review](docs/literature_review.pdf) and the [final report](docs/final_report.pdf).
