# Activity Classification from Wearable Sensor Data

Predicting physical activity type from minute-by-minute Apple Watch and Fitbit signals using five supervised learning models. Best model achieves **87% accuracy** on a 6-class classification task.

## Overview

Commercial wearables record continuous physiological signals (heart rate, steps, distance, calories) that encode meaningful activity patterns. This project builds and compares a suite of ML classifiers to predict activity intensity from those signals — a core problem in scalable population-level health monitoring.

**Dataset**: [Apple Watch and Fitbit Data](https://www.kaggle.com/datasets/aleespinosa/apple-watch-and-fitbit-data) — 6,264 minute-level records from 46 participants across 6 activity classes.

**Activity classes**: Lying · Sitting · Self-Paced Walk · Running 3 METs · Running 5 METs · Running 7 METs

## Results

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression (baseline) | 38% | 0.34 |
| K-Nearest Neighbors (k=1, CV-tuned) | 79% | 0.79 |
| Neural Network (MLP, 2-layer) | 72% | 0.72 |
| Random Forest (800 trees) | 85% | 0.85 |
| **HistGradientBoosting** | **87%** | **0.87** |

Key finding: tree-based ensembles substantially outperform linear and instance-based methods, reflecting the nonlinear interactions between physiological signals and activity intensity.

## Project Structure

```
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis, missing data, visualizations
│   └── 02_modeling.ipynb      # Feature engineering, preprocessing pipeline, 5 models
├── data/
│   ├── aw_fb_data.csv         # Combined Apple Watch + Fitbit dataset (6,264 rows)
│   ├── data_for_weka_aw.csv   # Apple Watch subset (WEKA format, 3,656 rows)
│   └── data_for_weka_fb.csv   # Fitbit subset (WEKA format, 2,608 rows)
├── reports/
│   └── Final_Project_Writeup.docx
├── requirements.txt
└── README.md
```

## Methodology

### Feature Engineering
Three feature groups were added on top of the raw wearable signals:
- **Cadence features** (`cadence`, `cadence_sq`, `cadence_sqrt`) — step rhythm and intensity
- **Movement magnitude** (`movement_mag`, `movement_ratio`) — vector combination of steps and distance
- **Energy efficiency** (`cal_per_move`) — separates high-effort low-movement from easy movement

### Preprocessing Pipeline
- Log1p transform for right-skewed features (steps, distance, calories, etc.)
- `StandardScaler` for models sensitive to scale (Logistic Regression, KNN, MLP)
- `OneHotEncoder` for device type (Apple Watch vs. Fitbit)
- All transforms applied inside `sklearn.Pipeline` to prevent data leakage
- 80/20 stratified train-test split; 5-fold `StratifiedKFold` for KNN hyperparameter tuning

### Models
- **Logistic Regression** — multinomial baseline; reveals strong nonlinearity in the problem
- **KNN** — `GridSearchCV` over k ∈ {1…50} and weighting; best k=1 highlights tight local clusters
- **Random Forest** — 800 trees with `balanced_subsample` class weighting; used for feature importance and partial dependence analysis
- **MLP Neural Network** — 2 hidden layers (128→64), ReLU, early stopping; oversampled training set
- **HistGradientBoosting** — sequential boosting; best overall performance, beyond course curriculum

### Feature Importance (Random Forest)
Top predictors: `calories`, `norm_heart`, `hear_rate`, `intensity_karvonen`, `movement_ratio`. Heart-rate intensity and movement features dominate; demographics contribute minimally.

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Launch notebooks
jupyter notebook
```

Open `notebooks/01_eda.ipynb` for data exploration, then `notebooks/02_modeling.ipynb` for the full modeling pipeline.

> **Note**: Notebooks were originally developed in Google Colab. File paths have been updated to use local relative paths (`../data/`). No additional configuration is required.

## Limitations & Future Work

- **Subject leakage**: The dataset has no participant identifiers, so minutes from the same person can appear in both train and test sets. Reported accuracy is likely optimistic relative to deployment on unseen individuals. A future version of this study with participant IDs could use subject-level cross-validation to get a more realistic performance estimate.
- **Class imbalance**: Mild imbalance (Lying ~22%, Self-Paced Walk ~14%) handled via class weighting or oversampling depending on the model.

## Tech Stack

Python 3 · pandas · NumPy · scikit-learn · Matplotlib · Seaborn
