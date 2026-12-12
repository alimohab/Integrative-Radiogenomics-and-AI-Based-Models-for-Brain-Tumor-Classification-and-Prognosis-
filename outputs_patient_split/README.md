# Brain Tumor MRI Classification: Radiomics, Deep Learning and Explainable AI (patient-level split)

Multimedia Analytics (DSAI 413) final project. Three-class classification of glioma, meningioma and pituitary tumors from T1-weighted contrast-enhanced MRI.

## Dataset
Original Figshare brain tumor dataset of Cheng et al. (2015), https://doi.org/10.6084/m9.figshare.1512427: 3,064 T1-weighted contrast-enhanced slices of 233 patients. The patients are split 70/15/15 into train/validation/test, stratified by tumor type, so no patient is in two splits (see results/data_split.csv).

## Pipeline
1. Quality control: unreadable files, duplicates, label conflicts, size and intensity statistics.
2. Preprocessing: brain cropping, resizing to 224x224, median denoising, CLAHE + min-max normalization, approximate skull stripping (brain mask), augmentation.
3. Features: PyRadiomics (shape2D, first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM on original, LoG and wavelet images) and deep features of the best CNN.
4. Models: Logistic Regression, SVM, Random Forest, ExtraTrees, XGBoost, LightGBM (radiomics); EfficientNet-B3, DenseNet121, RegNetY-3.2GF at 288 px (transfer learning with AMP, label smoothing, One-Cycle LR, MixUp/CutMix, EMA, TTA); deep features + SVM; radiomics + deep feature fusion; 3-CNN soft-voting ensemble; stacking ensemble.
5. Evaluation: accuracy, precision, recall, F1, ROC-AUC, sensitivity, specificity, confusion matrices, ROC curves, per-patient accuracy, patient-grouped 5-fold cross-validation, patient-level bootstrap 95% CIs, McNemar tests, calibration (ECE).
6. Explainability: Grad-CAM (with a check against the tumor masks), LIME, SHAP, Random Forest feature importance.

## Test results
| Model | Val_Accuracy | Accuracy | Patient_Accuracy | Precision | Recall | F1 | ROC_AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|---|---|
| Ensemble (3 CNNs, TTA soft voting) | 0.9823 | 0.9578 | 0.9714 | 0.9526 | 0.9545 | 0.9535 | 0.9940 | 0.9545 | 0.9773 |
| Fusion (radiomics + deep) | 0.9646 | 0.9533 | 0.9714 | 0.9466 | 0.9530 | 0.9496 | 0.9938 | 0.9530 | 0.9754 |
| Stacking ensemble | 0.9686 | 0.9533 | 0.9429 | 0.9447 | 0.9555 | 0.9496 | 0.9896 | 0.9555 | 0.9765 |
| EfficientNet-B3 | 0.9804 | 0.9533 | 0.9714 | 0.9465 | 0.9511 | 0.9487 | 0.9955 | 0.9511 | 0.9753 |
| EfficientNet-B3 features + SVM | 0.9509 | 0.9511 | 0.9429 | 0.9449 | 0.9483 | 0.9464 | 0.9926 | 0.9483 | 0.9739 |
| RegNetY-3.2GF | 0.9627 | 0.9511 | 0.9429 | 0.9475 | 0.9425 | 0.9449 | 0.9859 | 0.9425 | 0.9726 |
| DenseNet121 | 0.9784 | 0.9467 | 0.9429 | 0.9378 | 0.9454 | 0.9414 | 0.9889 | 0.9454 | 0.9725 |
| LogReg | 0.8861 | 0.8556 | 0.9143 | 0.8404 | 0.8557 | 0.8468 | 0.9643 | 0.8557 | 0.9250 |
| SVM | 0.8782 | 0.8511 | 0.8571 | 0.8410 | 0.8567 | 0.8447 | 0.9557 | 0.8567 | 0.9251 |
| ExtraTrees | 0.8507 | 0.8511 | 0.8571 | 0.8353 | 0.8509 | 0.8410 | 0.9584 | 0.8509 | 0.9243 |
| RandomForest | 0.8487 | 0.8489 | 0.8286 | 0.8340 | 0.8462 | 0.8386 | 0.9596 | 0.8462 | 0.9216 |
| LightGBM | 0.8841 | 0.8422 | 0.8571 | 0.8265 | 0.8350 | 0.8293 | 0.9528 | 0.8350 | 0.9184 |
| XGBoost | 0.8782 | 0.8400 | 0.8286 | 0.8242 | 0.8297 | 0.8262 | 0.9525 | 0.8297 | 0.9157 |

## How to run
1. Upload project2-braintumor-v4-patient-split.ipynb to Kaggle, enable GPU T4 and Internet, and run all cells. The notebook downloads the dataset from Figshare.
2. To run locally, use Python with a CUDA build of PyTorch and run the notebook. It writes to ./outputs_patient_split.
3. Retraining uses the same seed (42) and configuration (config.json).

## Folder structure
- models/: trained models (*.pth for CNNs, *.joblib for scikit-learn pipelines)
- results/: metrics tables, cross-validation, per-class metrics, radiomic features, data split, SHAP importance, summary
- figures/: all plots (data overview, preprocessing, learning curves, confusion matrices, ROC, Grad-CAM, SHAP)

## Loading a trained model
    model = torchvision.models.efficientnet_b3(); model.classifier[1] = torch.nn.Linear(1536, 3)
    model.load_state_dict(torch.load("models/EfficientNet-B3.pth"))  # input: 288x288 preprocessed slice
    xgb = joblib.load("models/XGBoost.joblib")

## Ethics and limitations
Public, de-identified data only; no attempt is made to identify patients. The data are 2D slices from two hospitals, and the test set has few patients. Results are not externally validated and the models are not intended for clinical use.
