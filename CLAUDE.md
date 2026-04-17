# ML 2 Project — Activity Classification

## Project Overview

Machine learning classification project for a university ML course. The goal is to predict human physical activity type from minute-by-minute physiological signals recorded by Apple Watch and Fitbit wearables.

## Task

**Multi-class classification** — predict one of 6 activity classes:
1. Lying
2. Sitting
3. Self-Paced Walk
4. Running at 3 METs
5. Running at 5 METs
6. Running at 7 METs

## Dataset

- **Source**: Kaggle — "Apple Watch and Fitbit Data" (controlled lab study, 46 participants)
- **Files**:
  - `data/aw_fb_data.csv` — combined dataset (6,264 records)
  - `data/data_for_weka_aw.csv` — Apple Watch only (3,656 records)
  - `data/data_for_weka_fb.csv` — Fitbit only (2,608 records)
- **Known limitation**: No participant IDs, so the same person may appear in both train and test splits, potentially inflating performance estimates.
- **Class imbalance**: present; handled via class weighting and oversampling depending on model.

## Features (20 columns)

**Demographics**: age, gender, height, weight

**Raw wearable signals**: steps, heart_rate, calories, distance

**Derived physiological**: entropy_heart, entropy_steps, resting_heart, corr_heart_steps, norm_heart, intensity_karvonen, sd_norm_heart, steps_times_distance

**Engineered** (added in notebook): cadence, cadence_sq, cadence_sqrt, movement_mag, movement_ratio, cal_per_move

**Categorical**: device (Apple Watch vs. Fitbit), activity (target label)

## Models & Results

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 38% | 0.34 |
| KNN (k=1) | 79% | 0.79 |
| Neural Network (MLP) | 72% | 0.72 |
| Random Forest | 85% | 0.85 |
| HistGradientBoosting | **87%** | **0.87** |

## Preprocessing Pipeline

- Log1p transform for skewed features (steps, distance, calories, etc.)
- RobustScaler for numerical features
- One-hot encoding for device
- All transforms wrapped in scikit-learn `Pipeline` to prevent data leakage
- 80/20 stratified train-test split; 5-fold StratifiedKFold for tuning

## Key Files

- `notebooks/02_modeling.ipynb` — main modeling notebook (feature engineering → 5 models)
- `notebooks/01_eda.ipynb` — EDA, missing data, distributions, correlation analysis
- `reports/Final_Project_Writeup.docx` — final report

## Tech Stack

Python 3, pandas, numpy, scikit-learn, matplotlib, seaborn. Notebooks run in Google Colab.
