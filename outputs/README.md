# Brain Tumor MRI Classification: Radiomics, Deep Learning and Explainable AI (v3)

Multimedia Analytics (DSAI 413) final project. Three-class classification of glioma, meningioma and pituitary tumors from T1-weighted contrast-enhanced MRI.

## Dataset
Brain Tumor MRI Dataset (Kaggle: masoudnickparvar/brain-tumor-mri-dataset), which includes the Figshare dataset of Cheng et al. (2015). Only the glioma, meningioma and pituitary classes are used. Duplicate images are removed before a stratified 70/15/15 train/validation/test split (see results/data_split.csv).

## Pipeline
1. Quality control: unreadable files, duplicates, label conflicts, size and intensity statistics.
2. Preprocessing: brain cropping, resizing to 224x224, median denoising, CLAHE + min-max normalization, approximate skull stripping (brain mask), augmentation.
3. Features: PyRadiomics (shape2D, first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM on original, LoG and wavelet images) and deep features of the best CNN.
4. Models: Logistic Regression, SVM, Random Forest, ExtraTrees, XGBoost, LightGBM (radiomics); EfficientNet-B3, DenseNet121, RegNetY-3.2GF at 288 px (transfer learning with AMP, label smoothing, One-Cycle LR, MixUp/CutMix, EMA, TTA); deep features + SVM; radiomics + deep feature fusion; 3-CNN soft-voting ensemble; stacking ensemble.
5. Evaluation: accuracy, precision, recall, F1, ROC-AUC, sensitivity, specificity, confusion matrices, ROC curves, 5-fold cross-validation, bootstrap 95% CIs, McNemar tests, calibration (ECE).
6. Explainability: Grad-CAM, LIME, SHAP, Random Forest feature importance.

## Test results
| Model | Val_Accuracy | Accuracy | Precision | Recall | F1 | ROC_AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|---|
| Ensemble (3 CNNs, TTA soft voting) | 0.9885 | 0.9872 | 0.9872 | 0.9871 | 0.9871 | 0.9991 | 0.9871 | 0.9936 |
| EfficientNet-B3 | 0.9872 | 0.9860 | 0.9859 | 0.9858 | 0.9858 | 0.9983 | 0.9858 | 0.9930 |
| Stacking ensemble | 0.9872 | 0.9847 | 0.9846 | 0.9845 | 0.9845 | 0.9982 | 0.9845 | 0.9924 |
| DenseNet121 | 0.9808 | 0.9847 | 0.9847 | 0.9845 | 0.9845 | 0.9992 | 0.9845 | 0.9923 |
| RegNetY-3.2GF | 0.9872 | 0.9834 | 0.9833 | 0.9833 | 0.9833 | 0.9967 | 0.9833 | 0.9918 |
| Fusion (radiomics + deep) | 0.9872 | 0.9834 | 0.9834 | 0.9833 | 0.9833 | 0.9953 | 0.9833 | 0.9917 |
| RegNetY-3.2GF features + SVM | 0.9808 | 0.9809 | 0.9809 | 0.9806 | 0.9807 | 0.9976 | 0.9806 | 0.9904 |
| XGBoost | 0.9361 | 0.9413 | 0.9419 | 0.9413 | 0.9409 | 0.9856 | 0.9413 | 0.9708 |
| LightGBM | 0.9400 | 0.9349 | 0.9353 | 0.9348 | 0.9345 | 0.9864 | 0.9348 | 0.9677 |
| SVM | 0.9349 | 0.9273 | 0.9277 | 0.9272 | 0.9270 | 0.9877 | 0.9272 | 0.9639 |
| ExtraTrees | 0.9170 | 0.9222 | 0.9230 | 0.9223 | 0.9218 | 0.9872 | 0.9223 | 0.9613 |
| RandomForest | 0.9106 | 0.9171 | 0.9188 | 0.9173 | 0.9167 | 0.9823 | 0.9173 | 0.9587 |
| LogReg | 0.8825 | 0.8673 | 0.8680 | 0.8669 | 0.8670 | 0.9671 | 0.8669 | 0.9340 |

## How to run
1. Create a Kaggle notebook, add the dataset above, enable GPU and Internet.
2. Upload project2-braintumor-v3-advanced.ipynb and choose Run All. To run locally, use pip install -r requirements.txt from the repository root and run the notebook: it downloads the dataset with kagglehub into ./kagglehub_cache and writes to ./outputs.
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
Public, de-identified data only; no attempt is made to identify patients. Images are 2D slices without patient IDs, so patient-level splitting is not possible. Results are not externally validated and the models are not intended for clinical use.
