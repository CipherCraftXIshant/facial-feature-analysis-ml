# Facial Feature Analysis and Age Prediction

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV YuNet](https://img.shields.io/badge/OpenCV-YuNet_ONNX-5C3EE8?logo=opencv&logoColor=white)](https://github.com/opencv/opencv_zoo)
[![Dataset](https://img.shields.io/badge/Dataset-UTKFace_(23%2C708)-0d6efd)](#dataset--ce1-pipeline)
[![Web UI](https://img.shields.io/badge/Explorer-Local_Web_UI-15803d)](#interactive-web-ui)

> **End-to-end classical machine learning study (CE1 & CE2)** investigating how well 2D facial landmark geometry and demographic attributes predict chronological age on the **UTKFace** dataset — complete with a **19-notebook pipeline**, **31 diagnostic figures**, **subgroup fairness audit**, and a **zero-dependency local web explorer**.

[Quick Start (Web UI)](#-interactive-web-ui) •
[Architecture](#-pipeline-overview) •
[CE2 Benchmarks](#-ce2-modeling--key-results) •
[Fairness & Ethics](#-subgroup-fairness--ethics) •
[Visual Gallery](#-visualizations-showcase) •
[Repository Map](#-complete-project-structure)

---

## ⚡ Interactive Web UI

Launch the local explorer and YuNet landmark sandbox without installing any extra UI frameworks:

```bash
./venv/bin/python app.py
```

Open **`http://127.0.0.1:8501`** in your browser *(override the port with `PORT=8502 ./venv/bin/python app.py`)*.

| Tab | What You Can Do | Source Data / Models |
| :--- | :--- | :--- |
| **Landmark & Prediction Sandbox** | Upload a face photo for live YuNet landmark extraction + annotated bounding box, load holdout samples from `X_test.csv`, or adjust geometric sliders with a **Geometry-Only vs. Full Model** ablation toggle | [`app.py`](app.py), [`face_detection_yunet_2023mar.onnx`](models/face_detection_yunet_2023mar.onnx) |
| **Model Benchmarks** | Inspect responsive tables for Regression, 5-Fold CV, Feature Ablation, Bias-Variance, Life-Stage Classification, and Clustering/PCA | `data/processed/ce2_*.csv` |
| **Fairness & Ethics** | Compare subgroup MAE, baseline gain, signed bias, and 95% bootstrap CIs alongside deployment boundaries | [`ce2_subgroup_results.csv`](data/processed/ce2_subgroup_results.csv) |
| **Visualizations Gallery** | Filter all 31 CE1/CE2 plots by phase and inspect high-resolution charts in an accessible lightbox dialog | [`visualizations/`](visualizations/) |

> [!WARNING]
> **Research Prototype — Not for Deployment:** Across 600 holdout test faces, the selected model achieves a **Test MAE of 14.72 years** ($R^2 = 0.1719$). As documented in [Notebook 19](notebooks/19_fairness_ethics_and_final_comparison.ipynb), 2D geometric ratios alone are insufficient for real-world age verification, profiling, or automated decision-making.

---

## 🧭 Pipeline Overview

```mermaid
flowchart LR
    A["Raw UTKFace<br/>23,708 JPGs"] --> B["CE1 Cleaning & OHE<br/>23,707 rows"]
    B --> C["YuNet Landmarks<br/>3,000 sample → 2,998 valid"]
    C --> D["3 Scale-Invariant Ratios<br/>14 Features (X, y)"]
    D --> E["80/20 Split & Scaling<br/>2,398 Train / 600 Test"]
    E --> F["CE2 Modeling<br/>Reg · Clf · PCA · Fairness"]
    F --> G["Local Web UI<br/>app.py + ui/"]
```

---

## 📊 CE2 Modeling & Key Results

**Final Model Selection (1-SE Rule):** **Multiple Linear Regression** (`Test MAE = 14.72 yrs`, `Test R² = 0.1719`) is selected over Degree-2 Polynomial Regression (`Test MAE = 14.65 yrs`, `Test R² = 0.1785`) because Polynomial Degree 2 offers no statistically distinct CV gain (`CV Mean R² = 0.1427 ± 0.0365` vs. Multiple LR `0.1637 ± 0.0139`, 1-SE threshold `0.1498`) while adding parameter complexity.

<details>
<summary><strong>1. Regression & Feature Ablation Benchmarks</strong> (click to expand)</summary>

| Model | Train MAE | Test MAE | Train RMSE | Test RMSE | Train $R^2$ | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Mean) | 15.50 | 16.58 | 20.06 | 21.10 | 0.0000 | -0.0021 |
| Simple LR (`face_aspect_ratio`) | 15.25 | 16.11 | 19.38 | 20.34 | 0.0668 | 0.0689 |
| **Multiple Linear Regression (1-SE)** | **13.86** | **14.72** | **18.20** | **19.18** | **0.1768** | **0.1719** |
| Polynomial Regression (degree 2) | 13.68 | 14.65 | 17.99 | 19.10 | 0.1955 | 0.1785 |

**Feature Ablation (`ce2_ablation_results.csv`):**

| Feature Set | Train $R^2$ | Test $R^2$ | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Demographics Only | 0.0764 | 0.0744 | 15.65 | 20.28 |
| Geometry Only | 0.1212 | 0.1152 | 15.53 | 19.83 |
| **Both (Demographics + Geometry)** | **0.1768** | **0.1719** | **14.72** | **19.18** |

</details>

<details>
<summary><strong>2. Bias-Variance Decomposition & 5-Fold Cross-Validation</strong> (click to expand)</summary>

| Polynomial Degree | $\text{Bias}^2$ | Variance | Avg Test MSE |
| :---: | :---: | :---: | :---: |
| 1 | 368.23 | 1.59 | 369.82 |
| 2 | 365.33 | 5.08 | 370.41 |
| 3 | 386.66 | 23.58 | 410.24 |
| 4 | 549.68 | 404.77 | 954.45 |

High $\text{Bias}^2$ dominates across degrees 1–3 (confirming underfitting from limited 2D geometric signal), while degree 4 triggers variance explosion (`404.77`).

</details>

<details>
<summary><strong>3. Life-Stage Classification (5 Age Cohorts) & Unsupervised Clustering</strong> (click to expand)</summary>

Age groups discretized into `0-12`, `13-19`, `20-39`, `40-59`, and `60+` ([`ce2_classification_results.csv`](data/processed/ce2_classification_results.csv)):

| Model | Test Accuracy | Balanced Acc | Macro F1 | Adjacent Acc ($\pm 1$) |
| :--- | :---: | :---: | :---: | :---: |
| **SVM (RBF, balanced)** | 41.33% | **37.41%** | **0.3486** | 72.17% |
| Logistic Regression (balanced) | 41.00% | 35.70% | 0.3451 | 71.17% |
| Naive Bayes (Gaussian) | 43.50% | 36.41% | 0.3419 | 70.67% |
| **Random Forest** | **52.50%** | 33.95% | 0.3246 | 76.17% |
| Multiple LR $\rightarrow$ binned | 46.17% | 26.97% | 0.2442 | **77.50%** |
| Baseline (Most Frequent) | 46.33% | 20.00% | 0.1267 | 70.00% |

**Unsupervised Clustering (`ce2_clustering_results.csv`):** K-Means ($k=3$, Silhouette `0.3095`, ARI vs. age group `0.0649`), Ward Hierarchical ($k=2$, Silhouette `0.2616`, ARI `0.0055`), and DBSCAN (Silhouette `0.2229`, 5.87% noise, ARI `-0.0006`) show that unsupervised geometric structure does not naturally separate chronological age cohorts.

</details>

---

## ⚖️ Subgroup Fairness & Ethics

Holdout test-set error parity across `Gender` and `Race` ([`ce2_subgroup_results.csv`](data/processed/ce2_subgroup_results.csv)):

| Attribute | Subgroup | $N$ | Mean Actual Age | Baseline MAE | Model MAE | MAE Gain | Mean Signed Error | 95% Bootstrap CI | Small Group |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gender | Female (1) | 293 | 32.1 | 16.52 | 14.28 | +2.24 | -0.60 | [12.91, 15.72] | No |
| Gender | Male (0) | 307 | 36.1 | 16.64 | 15.14 | +1.50 | -1.59 | [13.89, 16.44] | No |
| Race | `Race_0` | 269 | 40.1 | 19.99 | 18.63 | +1.36 | -2.20 | [17.06, 20.15] | No |
| Race | `Race_1` | 107 | 31.6 | 10.68 | 11.42 | **-0.73** | +1.26 | [9.59, 13.37] | No |
| Race | `Race_2` | 89 | 26.4 | 17.66 | 12.56 | +5.11 | -1.70 | [9.82, 15.60] | No |
| Race | `Race_3` | 98 | 31.8 | 14.40 | 12.74 | +1.66 | -0.11 | [11.02, 14.63] | No |
| Race | `Race_4` | 37 | 23.7 | 12.00 | 6.30 | +5.70 | -1.21 | [4.84, 8.09] | **Yes ($N<50$)** |

<details>
<summary><strong>Key Ethical Takeaways (Notebook 19)</strong></summary>

- **Biometric privacy:** Raw images are excluded from Git (`.gitignore`); processed datasets retain only derived geometric measurements.
- **Representation imbalance:** `Race_0` comprises ~43.6% of the extracted sample (`Race_4` only 7.5% overall / $N=37$ in test), race codes are coarse, and gender is recorded as binary.
- **Negative subgroup gain:** On `Race_1`, the full linear model performs slightly worse than the mean baseline (`-0.73` yr MAE gain).
- **Sensitive attributes:** While demographic features raise test $R^2$ from `0.1152` to `0.1719`, using protected attributes in predictive tools carries legal and fairness risks.

</details>

---

## 🔬 Dataset & CE1 Pipeline

<details>
<summary><strong>Expand CE1 Data Cleaning, YuNet Feature Engineering & Correlations</strong></summary>

1. **Collection & Validation (`01`–`04`):** Parsed `23,705` raw UTKFace filenames (`[age]_[gender]_[race]_[timestamp].jpg`) plus `10` synthetic dirty records (`23,715` baseline rows). Removed `8` invalid rows (duplicates, out-of-range age/codes, broken disk paths) $\rightarrow$ `23,707` rows, then imputed `2` missing categorical values via mode imputation.
2. **Categorical Encoding (`05`):** One-Hot Encoded `gender` (`gender_0`, `gender_1`) and `race` (`race_0`–`race_4`).
3. **YuNet Landmark Extraction (`06`–`07`):** Extracted 5 keypoints + bounding box via `cv2.FaceDetectorYN` on a reproducible `3,000`-image sample (`random_state=42`): **2,998 / 3,000 (99.9%)** succeeded; `2` failed rows were dropped before feature engineering.
4. **Scale-Invariant Ratios (`08`–`11`):** Constructed `face_aspect_ratio = face_height / face_width`, `eye_to_face_ratio = eye_distance / face_width`, and `mouth_to_face_ratio = mouth_width / face_width`, yielding **14 predictor features** (`X_features.csv`) and `age` (`y_target.csv`) across `2,998` complete rows (`utkface_final_preprocessed.csv`).
5. **Pearson Correlation with Age ($|r|$):** `face_aspect_ratio` (`+0.254`), `mouth_to_face_ratio` (`+0.241`), `eye_to_face_ratio` (`+0.212`), `face_width` (`-0.186`), `face_height` (`+0.168`), `mouth_width` (`+0.111`), `eye_distance` (`-0.011`).

</details>

---

## 🖼️ Visualizations Showcase

| CE2 Headline Results | Subgroup Error Parity | Bias-Variance Trade-off |
| :---: | :---: | :---: |
| ![CE2 Headline Results](visualizations/31_ce2_headline_results.png) | ![Subgroup MAE](visualizations/28_subgroup_mae.png) | ![Bias-Variance Decomposition](visualizations/16_bias_variance_decomposition.png) |

<details>
<summary><strong>Browse All 31 Saved Figures (<code>visualizations/</code>)</strong></summary>

- **CE1 · EDA (`01`–`05`):** `01_age_distribution.png`, `02_gender_distribution.png`, `03_race_distribution.png`, `04_age_vs_features_scatter.png`, `05_feature_distributions.png`
- **CE2 · Regression & Polynomial (`06`–`10`):** `06_simple_regression_fit.png`, `07_actual_vs_predicted_linear.png`, `08_polynomial_single_feature_curves.png`, `09_polynomial_degree_sweep.png`, `10_actual_vs_predicted_polynomial.png`
- **CE2 · Evaluation & Bias-Variance (`11`–`16`):** `11_residual_analysis.png`, `12_error_by_age_group.png`, `13_cross_validation_comparison.png`, `14_learning_curves.png`, `15_complexity_curve.png`, `16_bias_variance_decomposition.png`
- **CE2 · Classification (`17`–`20`):** `17_class_distribution.png`, `18_confusion_matrix_best.png`, `19_classification_comparison.png`, `20_rf_feature_importance.png`
- **CE2 · Clustering & PCA (`21`–`27`):** `21_pca_scree.png`, `22_pca_projection.png`, `23_kmeans_selection.png`, `24_kmeans_silhouette.png`, `25_dendrogram.png`, `26_dbscan_kdistance.png`, `27_clustering_comparison.png`
- **CE2 · Fairness & Summary (`28`–`31`):** `28_subgroup_mae.png`, `29_subgroup_signed_error.png`, `30_subgroup_full_vs_geometry_only.png`, `31_ce2_headline_results.png`

</details>

---

## 📁 Complete Project Structure

<details>
<summary><strong>Expand Repository Tree (Notebooks 01–19, Data, Models, Web UI)</strong></summary>

```text
AIML-Project/
├── app.py                                      # Local HTTP server & ML inference API
├── ui/                                         # Accessible 4-tab web frontend
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── models/
│   └── face_detection_yunet_2023mar.onnx       # OpenCV YuNet face & landmark detector
├── data/
│   ├── raw/                                    # Raw UTKFace images (git-ignored)
│   └── processed/                              # Preprocessed splits & CE2 CSV summaries
│       ├── utkface_final_preprocessed.csv
│       ├── X_train.csv / X_test.csv / *_scaled.csv
│       ├── y_train.csv / y_test.csv
│       └── ce2_*.csv & ce2_final_summary.txt
├── notebooks/
│   ├── 01_setup_and_environment.ipynb          # CE1: Directory & dependency setup
│   ├── 02_dataset_collection_and_description.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_missing_value_handling.ipynb
│   ├── 05_categorical_encoding.ipynb
│   ├── 06_landmark_extraction_test.ipynb
│   ├── 07_feature_extraction.ipynb
│   ├── 08_feature_engineering.ipynb
│   ├── 09_feature_selection.ipynb
│   ├── 10_eda_and_visualization.ipynb
│   ├── 11_final_preprocessing.ipynb
│   ├── 12_train_test_split_and_scaling.ipynb   # CE2: 80/20 split & StandardScaler
│   ├── 13_linear_regression_models.ipynb       # Baseline, Simple LR, Multiple LR
│   ├── 14_polynomial_regression.ipynb          # Degree sweep (1-4)
│   ├── 15_model_evaluation_and_cross_validation.ipynb
│   ├── 16_bias_variance_analysis.ipynb
│   ├── 17_classification_models.ipynb          # 5 life-stage cohorts
│   ├── 18_clustering_and_pca.ipynb             # PCA, K-Means, Ward, DBSCAN
│   └── 19_fairness_ethics_and_final_comparison.ipynb
├── visualizations/                             # 31 saved PNG charts (01_ to 31_)
├── requirements.txt
└── README.md
```

</details>

---

## 🛠️ Technologies Used

- **Python 3.9+** (`http.server`, `json`, `base64`)
- **NumPy & Pandas** — Vectorized computations, tabular preprocessing, CSV pipelines
- **OpenCV (`cv2.FaceDetectorYN` / YuNet)** — Deep-learning face detection & 5-point facial landmarks
- **Scikit-Learn** — `StandardScaler`, `ColumnTransformer`, `PolynomialFeatures`, `LinearRegression`, `SVC`, `RandomForestClassifier`, `KMeans`, `DBSCAN`, `PCA`
- **Matplotlib** — Exploratory, diagnostic, clustering, and fairness visualizations
