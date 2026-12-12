# Brain Tumor Classification on MRI: Radiomics vs. Deep Learning, with Explanations

**Multimedia Analytics (DSAI 413) · Final project · Fall 2026**<br>
Zewail City of Science, Technology and Innovation, School of Computational Sciences and Artificial Intelligence<br>
Instructor: Dr. Saeed Mohsen

| Team member | Student ID |
|---|---|
| Ali Mohab | 202300786 |
| Mostafa Nashaat | 202202075 |
| Mohamed Hatem | 202301610 |
| Mohamed Osama | 202201273 |

---

## In one paragraph

We built a reproducible pipeline that sorts brain MRI slices into **glioma**, **meningioma** or **pituitary tumor**. It compares two approaches on the same data: handcrafted **PyRadiomics** features with classical machine learning, and **fine-tuned CNNs** (EfficientNet-B3, DenseNet121, RegNetY-3.2GF). It also tests hybrids and ensembles of the two, and examines the models with **Grad-CAM**, **LIME** and **SHAP**. The data are split **by patient**, so every test result is on patients the models never saw in training.

| | |
|---|---|
| **Best model** | Soft-voting ensemble of the 3 CNNs (with flip test-time augmentation) |
| **Test accuracy** | **95.78%** (95% CI 91.6–98.7%) on 450 slices from 35 unseen patients |
| **Patients classified correctly** | 34 of 35 |
| **Macro F1 / ROC-AUC** | 0.9535 / 0.9940 |
| **Best radiomics model on the test set** | Logistic regression, 85.56% accuracy, macro F1 0.8468 |
| **Hardest class** | Meningioma (ensemble sensitivity 91.9%) |

> **About the title.** The course title mentions radiogenomics and prognosis. The Figshare dataset has no genomic, molecular or survival data, so this repository covers **MRI-based tumor-type classification only**. Survival prediction is optional in the brief. We discuss it in the literature review and list it under future work.

---

## Quick start

**Classify one image with the trained ensemble (no retraining, no GPU needed):**

```bash
pip install -r requirements.txt
python predict.py samples/glioma/2175.jpg
```

```text
Image:      2175.jpg
Prediction: glioma
   glioma      89.0%
   meningioma  4.2%
   pituitary   6.8%
```

Running `python predict.py` with no argument classifies one random image of each class from `samples/`. That folder holds 15 test slices, five per class, each from a different test patient. The script uses the same preprocessing as the notebook and averages the three CNNs over each image and its mirror image. One of the 15 samples, glioma `828.jpg`, is misclassified as meningioma.

The script always answers with one of the three tumor types, so do not use it on healthy scans or on images that are not brain MRI.

**Re-run the full pipeline:** open `project2-braintumor-v4-patient-split.ipynb` and choose *Run All* (details in [How to reproduce](#how-to-reproduce)).

---

## The data

**Source.** The [Figshare Brain Tumor Dataset](https://doi.org/10.6084/m9.figshare.1512427) from the brief (Cheng et al., 2015, CC BY 4.0): 3,064 T1-weighted contrast-enhanced slices from 233 patients. Each slice comes with its tumor type, a patient code and a hand-drawn tumor outline. The images in `samples/` are JPEG copies of 15 Figshare test slices, taken from the Kaggle [*Brain Tumor MRI Dataset*](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

**Quality control** (`outputs_patient_split/results/quality_control.csv`)

| Check | Result |
|---|---:|
| Images indexed | 3,064 |
| Unreadable files | 0 |
| Exact duplicates (MD5 hash of decoded pixels) | 0 |
| Patients with more than one tumor type | 0 |
| **Images kept** | **3,064** (glioma 1,426 · meningioma 708 · pituitary 930) |

**Split** (`outputs_patient_split/results/data_split.csv`). The split is 70 / 15 / 15 by patient, stratified by tumor type, with seed 42. All slices of a patient stay in the same set. The test set was not used for any tuning or model selection.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Glioma | 933 slices (62 patients) | 261 (13) | 232 (14) |
| Meningioma | 510 (57) | 99 (13) | 99 (12) |
| Pituitary | 662 (44) | 149 (9) | 119 (9) |
| **Total** | **2,105 (163)** | **509 (35)** | **450 (35)** |

---

## The pipeline

```text
 3,064 slices ─► quality control ─► 70/15/15 split by patient (163 / 35 / 35 patients)
                                              │
             ┌────────────────────────────────┼─────────────────────────────┐
             ▼                                ▼                             ▼
   Radiomics branch                   Deep learning branch            Combined models
   224 px, brain mask                 288 px, augmentation            EfficientNet-B3 features + SVM
   567 PyRadiomics features           EfficientNet-B3                 Radiomics + deep fusion
   SelectKBest (k = 250)              DenseNet121                     Stacking ensemble
   6 classifiers, 3-fold grid         RegNetY-3.2GF                   3-CNN soft-voting ensemble
             └────────────────────────────────┼─────────────────────────────┘
                                              ▼
       Evaluation: test metrics · 5-fold CV · patient bootstrap CIs · McNemar · ECE
                                              ▼
       Explainability: Grad-CAM (+ tumor overlap) · LIME · SHAP · feature importance
```

**1. Preprocessing.** Crop to the head (Otsu threshold and largest contour). Resize to 224 px for radiomics and 288 px for the CNNs. Then apply a 3×3 median filter, CLAHE and min–max normalization. An approximate skull-stripping mask is made from the largest head contour, eroded to remove the skull rim. The images are single 2D slices, so no registration is needed.

**2. Radiomic features.** PyRadiomics computes **567 features** inside the brain mask with `binWidth=8`. They cover shape2D, first-order, GLCM, GLRLM, GLSZM, GLDM and NGTDM features on the original image, LoG-filtered images (σ = 1, 3, 5) and wavelet images. The wavelet images are low and high bands only, because the slices are 2D. Inside each model pipeline, `SelectKBest` keeps the 250 most informative features.

**3. Models (13 in total).**

| Family | Models | Notes |
|---|---|---|
| Classical ML on radiomics | Logistic Regression, SVM, Random Forest, ExtraTrees, XGBoost, LightGBM | Grid search with 3-fold CV, then 5-fold CV for reporting, all grouped by patient |
| CNNs (transfer learning) | EfficientNet-B3, DenseNet121, RegNetY-3.2GF | 288 px, 18 epochs, AdamW (wd 0.05), One-Cycle LR, AMP, label smoothing 0.1, MixUp/CutMix (p = 0.5), EMA (0.998), grad-clip 2.0, flip TTA |
| Hybrids | EfficientNet-B3 deep features + SVM; radiomics + deep feature fusion (logistic regression) | EfficientNet-B3 was the best CNN on the validation set |
| Ensembles | Soft voting of the 3 CNNs; stacking meta-learner | Stacking is trained on the validation set |

**4. Evaluation.**
- Test metrics: accuracy, precision, recall, macro F1, ROC-AUC, per-class sensitivity and specificity, and per-patient accuracy.
- Confusion matrices and ROC curves.
- 5-fold CV grouped by patient for the radiomics models.
- Bootstrap 95% CIs that resample whole patients, because slices of one patient are not independent.
- The same bootstrap for the accuracy difference between the best model and each other model, plus McNemar tests.
- Expected calibration error (ECE).

Dice, IoU and Hausdorff distance do not apply, because this is a classification task and not a segmentation task.

**5. Explainability.**
- Grad-CAM for all three CNNs, including misclassified images.
- A **tumor-overlap check**: the share of Grad-CAM energy inside the brain and inside the hand-drawn tumor outline, compared with two simple baselines.
- LIME superpixels for EfficientNet-B3.
- SHAP on XGBoost, and Random Forest feature importance.

---

## Results (450 test slices from 35 unseen patients)

| Model | Test Acc | 95% CI (Acc) | Patients | Macro F1 | ROC-AUC | Precision | Sensitivity | Specificity |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| **Ensemble (3 CNNs, TTA soft voting)** | **0.9578** | **[0.916, 0.987]** | **34/35** | **0.9535** | **0.9940** | **0.9526** | **0.9545** | **0.9773** |
| Fusion (radiomics + deep) | 0.9533 | [0.904, 0.988] | 34/35 | 0.9496 | 0.9938 | 0.9466 | 0.9530 | 0.9754 |
| Stacking ensemble | 0.9533 | [0.902, 0.990] | 33/35 | 0.9496 | 0.9896 | 0.9447 | 0.9555 | 0.9765 |
| EfficientNet-B3 | 0.9533 | [0.904, 0.987] | 34/35 | 0.9487 | 0.9955 | 0.9465 | 0.9511 | 0.9753 |
| EfficientNet-B3 features + SVM | 0.9511 | [0.902, 0.985] | 33/35 | 0.9464 | 0.9926 | 0.9449 | 0.9483 | 0.9739 |
| RegNetY-3.2GF | 0.9511 | [0.910, 0.981] | 33/35 | 0.9449 | 0.9859 | 0.9475 | 0.9425 | 0.9726 |
| DenseNet121 | 0.9467 | [0.890, 0.985] | 33/35 | 0.9414 | 0.9889 | 0.9378 | 0.9454 | 0.9725 |
| Logistic Regression | 0.8556 | [0.773, 0.919] | 32/35 | 0.8468 | 0.9643 | 0.8404 | 0.8557 | 0.9250 |
| SVM | 0.8511 | [0.743, 0.926] | 30/35 | 0.8447 | 0.9557 | 0.8410 | 0.8567 | 0.9251 |
| ExtraTrees | 0.8511 | [0.754, 0.919] | 30/35 | 0.8410 | 0.9584 | 0.8353 | 0.8509 | 0.9243 |
| Random Forest | 0.8489 | [0.760, 0.911] | 29/35 | 0.8386 | 0.9596 | 0.8340 | 0.8462 | 0.9216 |
| LightGBM (best radiomics on validation) | 0.8422 | [0.739, 0.914] | 30/35 | 0.8293 | 0.9528 | 0.8265 | 0.8350 | 0.9184 |
| XGBoost | 0.8400 | [0.738, 0.913] | 29/35 | 0.8262 | 0.9525 | 0.8242 | 0.8297 | 0.9157 |

Precision, sensitivity (recall) and specificity are averaged over the three classes. The best model was chosen on the validation set, where the ensemble also has the highest accuracy (98.23%).

**Best model, by class**

| Class | Sensitivity | Specificity | Precision | AUC |
|---|---:|---:|---:|---:|
| Glioma | 0.9612 | 0.9633 | 0.9654 | 0.9935 |
| Meningioma | 0.9192 | 0.9715 | 0.9010 | 0.9895 |
| Pituitary | 0.9832 | 0.9970 | 0.9915 | 0.9990 |

Full tables are in `outputs_patient_split/results/`: `test_results.csv`, `per_class_metrics.csv`, `cross_validation.csv`, `bootstrap_ci.csv`, `mcnemar.csv`, `calibration_ece.csv`.

### What the numbers say

- **The CNNs beat the radiomics models by a clear margin.** The ensemble is 10 to 12 points more accurate than every radiomics model, and the 95% CI of each difference stays above 0. In plain counts, the ensemble makes 19 errors out of 450, EfficientNet-B3 alone makes 21, and logistic regression makes 65.
- **The top models are tied.** The ensemble is at most 1.1 points ahead of the single CNNs, the hybrids and stacking, and the 95% CIs of these differences include 0. EfficientNet-B3 alone (95.33%) is a simpler choice with almost the same accuracy.
- **Meningioma is the hardest class.** Of the ensemble's 19 errors, 16 are confusions between glioma and meningioma. Ensemble confusion matrix (rows = true; columns = glioma, meningioma, pituitary): `[[223, 8, 1], [8, 91, 0], [0, 2, 117]]`.
- **The confidence intervals are wide.** The test set has only 35 patients, and most errors come from a few of them.
- **The ensemble is mostly underconfident.** Its ECE is 0.102, which fits label smoothing and MixUp/CutMix, because both pull probabilities toward the middle. Its probabilities should not be read as exact.
- **Radiomics relies on smoothed intensity and texture.** SHAP ranks a LoG-filtered first-order feature first (`log-sigma-1-0-mm-3D_firstorder_Median`), followed by wavelet texture (`wavelet-H_glcm_Correlation`) and `log-sigma-3-0-mm-3D_firstorder_Median`.

### Do the CNNs look at the tumor?

The tumor outlines let us check this on all 450 test slices. The outlines were never used for training.

| Heatmap | Energy inside the brain | Energy inside the tumor | Peak inside the tumor |
|---|---:|---:|---:|
| Baseline: evenly spread | 73.7% | 2.7% | 2.7% |
| Baseline: blob in the image centre | 96.1% | 6.6% | 15.8% |
| EfficientNet-B3 | 81.2% | 6.5% | 12.4% |
| DenseNet121 | 87.4% | 6.2% | 20.0% |
| RegNetY-3.2GF | 92.9% | 12.8% | 32.7% |

Only RegNetY-3.2GF clearly beats both baselines for energy inside the tumor. Even there, most of the energy is outside the tumor. Grad-CAM is coarse, so part of this is blur, but the results do not show that the CNNs rely mainly on the tumor itself.

---

## Repository layout

```text
.
├── project2-braintumor-v4-patient-split.ipynb   # Full pipeline, executed end to end with outputs saved
├── project2-braintumor-v3-advanced.ipynb        # Pipeline on the Kaggle dataset, split by image
├── predict.py                                   # Classify new images with the trained 3-CNN ensemble
├── samples/                                     # 15 test slices for the demo
├── requirements.txt                             # Python dependencies
├── docs/                                        # Proposal, literature review, final report, presentation
├── outputs_patient_split/                       # All results in this README
│   ├── config.json                              # Seed and main hyperparameters
│   ├── figures/                                 # 21 figures: data, preprocessing, augmentation, learning curves,
│   │                                            # ROC, confusion matrices, Grad-CAM (incl. errors), LIME, SHAP, demo
│   ├── models/                                  # 3 CNN weights (.pth) + 9 scikit-learn pipelines (.joblib)
│   └── results/                                 # Metrics, CV, bootstrap CIs, McNemar, ECE, Grad-CAM overlap,
│                                                # SHAP importance, data split, radiomic + deep features, summary.txt
└── outputs/                                     # Output of the Kaggle-dataset notebook, not used in this README
```

Soft voting has no file of its own, because it averages the three CNNs. That is why there are 13 models but 12 model files.

### How the brief maps to the repository

Result files and figures are in `outputs_patient_split/results/` and `outputs_patient_split/figures/`. Notebook sections refer to `project2-braintumor-v4-patient-split.ipynb`.

| Brief requirement | Where to find it |
|---|---|
| Project proposal | [docs/proposal.pdf](docs/proposal.pdf) |
| Task 1: Literature review | [docs/literature_review.pdf](docs/literature_review.pdf) |
| Task 2: Data, QC, preprocessing, 70/15/15 split | Notebook §4–5 · `quality_control.csv` · `data_split.csv` · `data_overview.png` · `preprocessing_steps.png` · `augmentation.png` |
| Task 3: Feature extraction | Notebook §6 and §9 · `radiomic_features.csv` · `EfficientNet-B3_deep_features.npy` |
| Task 4: At least two models, one deep | 13 models · notebook §6.2, §8, §9 · `outputs_patient_split/models/` |
| Task 5: Evaluation | Notebook §10 · `test_results.csv` · `per_class_metrics.csv` · `cross_validation.csv` · `confusion_matrices.png` · `roc_curves.png` |
| Task 6: Explainability | Notebook §11 · `gradcam_*.png` · `lime_explanations.png` · `shap_*.png` · `gradcam_focus_summary.csv` |
| Task 7: Reproducible repository | This README · `requirements.txt` · `config.json` · `predict.py` |
| Final report | [docs/final_report.pdf](docs/final_report.pdf) |
| Presentation and demonstration | [docs/braintumor_present.pptx](docs/braintumor_present.pptx) · notebook §12 · `demo_predictions.png` · `predict.py` |

---

## How to reproduce

`requirements.txt` was made for Python 3.10 on Windows. The results come from a Kaggle run with a T4 GPU, and its package versions are in `outputs_patient_split/requirements.txt`.

1. **Create an environment and install the dependencies.**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   If PyTorch doesn't see your GPU, install the build that matches your CUDA version from https://pytorch.org first.
2. **Run the notebook** `project2-braintumor-v4-patient-split.ipynb`.
   - **On Kaggle:** import it, turn on **GPU T4** and **Internet**, then choose *Save Version → Save & Run All*. The run takes about 2.5 hours and writes to `/kaggle/working/outputs_patient_split`.
   - **Locally:** choose *Run All* on a computer with an NVIDIA GPU. It writes to `./outputs_patient_split` and replaces the files there.

   The notebook downloads the data from Figshare (about 880 MB), so no Kaggle credentials are needed.
3. **Optional quick check.** Set `QUICK_TEST = True` in the setup cell to check that every cell runs. Its scores mean nothing.
4. **Expect small differences.** The seed (42) is fixed, but GPU training can still change the CNN results slightly.

**Loading single models in your own code**

```python
import torch, torchvision, joblib

net = torchvision.models.efficientnet_b3()
net.classifier[1] = torch.nn.Linear(1536, 3)
net.load_state_dict(torch.load("outputs_patient_split/models/EfficientNet-B3.pth", map_location="cpu"))
net.eval()   # expects a 288x288 slice preprocessed as in predict.py

logreg = joblib.load("outputs_patient_split/models/LogReg.joblib")   # expects the 567 PyRadiomics features;
                                                                     # the pipeline does its own scaling and SelectKBest
```
Class order everywhere: `["glioma", "meningioma", "pituitary"]`. Use the `.joblib` files with the scikit-learn version in `requirements.txt` (1.7.2). They do not work with version 1.9.

---

## Limitations: read before trusting the numbers

- **Small test set.** 35 test patients give wide confidence intervals, and we used a single split. Repeating it over several patient splits would be more reliable.
- **Validation scores are optimistic.** The validation set is used to pick the best epoch and the best model, and to train the stacking model. The test set is not used for any of these.
- **No external validation.** All images come from one dataset, with no information on age, sex or scanner. We cannot tell how well the models work for other hospitals or patient groups. In Akdam et al. (2026), accuracy fell from 98.7% on internal data to 87.3% on external data.
- **2D, one sequence.** Only T1 contrast-enhanced slices are used. There is no 3D, no FLAIR or T2, and no clinical or genomic data.
- **Radiomics on the whole brain.** The features describe the brain region and not the tumor. This likely dilutes the tumor signal and may explain part of the gap with the CNNs.
- **Not a medical device.** These models are for research and teaching only and are **not** clinically validated.
- **Ethics.** Only public, de-identified data is used. The patient codes serve only to keep the slices of a patient together, and no attempt is made to identify anyone.

## Future work

1. External validation on an independent dataset.
2. Cross-validation of the CNNs by patient, as already done for the radiomics models.
3. Radiomics inside the Figshare tumor outlines instead of the whole brain.
4. Temperature scaling to calibrate the CNNs.
5. BraTS or UCSF-PDGM 3D MRI for tumor grading, IDH prediction and survival analysis, the "radiogenomics" and "prognosis" parts of the title.
6. A vision transformer branch for comparison.

---

## Key references

1. Cheng, J. et al. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE*, 10(10), e0140381.
2. van Griethuysen, J. J. M. et al. (2017). Computational radiomics system to decode the radiographic phenotype. *Cancer Research*, 77(21), e104–e107.
3. Akdam, N., Eryesil, Y., & Koklu, M. (2026). Explainable transfer learning for brain tumor MRI classification: Leakage-aware evaluation… *Diagnostics*, 16(22), 3753.
4. Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
6. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD*.
7. Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
8. Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7).

More references are in the [literature review](docs/literature_review.pdf) and the [final report](docs/final_report.pdf).
