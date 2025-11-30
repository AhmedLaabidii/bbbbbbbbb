# Stroke model training script
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import shap

import joblib
from preprocessing import load_csv, clean_categorical_whitespace, fill_missing, drop_dupes, fix_column_types, split_train_test
from utils import compute_optimal_threshold
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import os

DATA_PATH = 'hackathon/data/train_cleaned.csv'
MODEL_PATH = 'model/pipeline.joblib'
TARGET = 'stroke'
NUM_COLS = ['age', 'avg_glucose_level', 'bmi']
CAT_COLS = ['gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

print('Loading data...')
df = load_csv(DATA_PATH)
# Drop 'id' column immediately after loading
if 'id' in df.columns:
    df = df.drop(columns=['id'])
if df.empty:
    raise RuntimeError('Loaded empty dataset!')
df = clean_categorical_whitespace(df, CAT_COLS)
df = fill_missing(df, NUM_COLS, CAT_COLS)
df = drop_dupes(df)
df = fix_column_types(df, NUM_COLS, CAT_COLS)
df['hypertension'] = pd.to_numeric(df['hypertension'], errors='coerce').fillna(0).astype(int)

def bmi_category(bmi):
    if bmi < 18.5:
        return 'underweight'
    elif bmi < 25:
        return 'normal'
    elif bmi < 30:
        return 'overweight'
    else:
        return 'obese'
df['bmi_category'] = df['bmi'].apply(bmi_category)

# Remove 'id' column from the dataframe before any feature engineering or splitting
if 'id' in df.columns:
    df = df.drop(columns=['id'])

# Feature engineering
df['age_bin'] = pd.cut(df['age'], bins=[0, 18, 40, 60, 120], labels=['child', 'young_adult', 'middle_aged', 'senior'])
df['glucose_bin'] = pd.cut(df['avg_glucose_level'], bins=[0, 90, 140, 200, 300], labels=['low', 'normal', 'high', 'very_high'])
df['age_bmi'] = df['age'] * df['bmi']
df['glucose_hypertension'] = df['avg_glucose_level'] * df['hypertension']
rare_work_types = df['work_type'].value_counts()[df['work_type'].value_counts() < 100].index
df['work_type_grouped'] = df['work_type'].apply(lambda x: 'rare' if x in rare_work_types else x)
CAT_COLS_FE = CAT_COLS + ['bmi_category', 'age_bin', 'glucose_bin', 'work_type_grouped']

print('Splitting train/test...')


# Use engineered categorical columns for split
X_train, X_test, y_train, y_test = split_train_test(df, TARGET)
if len(X_train) == 0 or len(X_test) == 0:
    raise RuntimeError('Train/test split failed: no data')
# Drop 'id' from train and test sets after splitting
if 'id' in X_train.columns:
    X_train = X_train.drop(columns=['id'])
if 'id' in X_test.columns:
    X_test = X_test.drop(columns=['id'])

# When creating feature_names, exclude 'id'
feature_names = [col for col in X_train.columns if col != 'id']

df = clean_categorical_whitespace(df, CAT_COLS)
df = fill_missing(df, NUM_COLS, CAT_COLS)
df = drop_dupes(df)
df = fix_column_types(df, NUM_COLS, CAT_COLS)
# Ensure hypertension is numeric for feature engineering
df['hypertension'] = pd.to_numeric(df['hypertension'], errors='coerce').fillna(0).astype(int)

def bmi_category(bmi):
    if bmi < 18.5:
        return 'underweight'
    elif bmi < 25:
        return 'normal'
    elif bmi < 30:
        return 'overweight'
    else:
        return 'obese'
df['bmi_category'] = df['bmi'].apply(bmi_category)



neg, pos = np.bincount(y_train)
if pos == 0:
    print('Warning: no positive samples in training set')
scale_pos_weight = neg / pos if pos > 0 else 1
print(f'scale_pos_weight: {scale_pos_weight:.2f}')

print('Ready to train model...')


# Hyperparameter grid for XGBoost

# Expanded hyperparameter grid for XGBoost
param_grid = {
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.05],
    'n_estimators': [200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0, 0.1],
    'reg_lambda': [1]
}

# Hyperparameter grid for LightGBM
param_grid_lgbm = {
    'clf__max_depth': [3, 5, 7, 9],
    'clf__learning_rate': [0.005, 0.01, 0.05, 0.1, 0.2],
    'clf__n_estimators': [100, 200, 300],
    'clf__subsample': [0.7, 0.8, 0.9, 1.0],
    'clf__colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'clf__reg_alpha': [0, 0.01, 0.1, 1],
    'clf__reg_lambda': [0.5, 1, 2]
}

# Hyperparameter grid for RandomForest

param_grid_rf = {
    'clf__max_depth': [3, 5, 7, 9, None],
    'clf__n_estimators': [100, 200, 300],
    'clf__min_samples_split': [2, 5, 10],
    'clf__min_samples_leaf': [1, 2, 4],
    'clf__max_features': ['auto', 'sqrt', 'log2']
}

# --- In plot_and_save ---
def plot_and_save(y_true, y_proba, y_pred, model, feature_names):
    # ...existing code...
    # SHAP feature importance
    tree_model = model if not hasattr(model, 'steps') else model.steps[-1][1]
    explainer = shap.TreeExplainer(tree_model)
    X_shap = X_test[feature_names] if 'X_test' in globals() else None
    if X_shap is not None and 'id' not in X_shap.columns:
        shap_vals = explainer.shap_values(X_shap)
        plt.figure()
        shap.summary_plot(shap_vals, X_shap, feature_names=feature_names, show=False)
        plt.savefig(os.path.join(RESULTS_DIR, 'shap_summary.png'))
        plt.close()
    # ...existing code...

# === Model training, evaluation, and saving ===
def save_model_bundle(preprocessor, model, feature_names, threshold, target):
    print("Attempting to save model bundle...")
    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "feature_names": feature_names,
        "threshold": threshold,
        "target": target
    }
    joblib.dump(bundle, "hackathon/model_bundle.joblib")
    print("Saved hackathon/model_bundle.joblib successfully.")


