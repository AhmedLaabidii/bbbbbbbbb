"""
tuning.py
Optimized model tuning for the Stroke Prediction hackathon.
Trains XGBoost, LightGBM, and RandomForest using FAST intelligent hyperparameter tuning.
Selects the best model based on AUC-ROC and saves it as 'best_model.joblib'.
"""

import warnings
warnings.filterwarnings("ignore")

import joblib
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

# ============================================================
# 1) LOAD & CLEAN DATA
# ============================================================

def load_data(path="data/stroke.csv"):
    df = pd.read_csv(path)
    # drop ID column if it exists
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    # trim string columns
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].astype(str).str.strip()
    return df

# ============================================================
# 2) PREPARE PREPROCESSING PIPELINE
# ============================================================

def make_preprocessor(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "stroke"]
    categorical_cols = [c for c in df.columns if c not in numeric_cols + ["stroke"]]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols)
    ])
    return preprocessor, numeric_cols, categorical_cols

# ============================================================
# 3) MODEL DEFINITIONS
# ============================================================

def get_models(preprocessor, scale_pos_weight):
    """
    Return pipelines for XGBoost, LightGBM, RandomForest.
    """

    # XGBoost
    model_xgb = ImbPipeline([
        ("pre", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("clf", XGBClassifier(
            eval_metric="auc",
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=42
        ))
    ])

    # LightGBM
    model_lgbm = ImbPipeline([
        ("pre", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("clf", LGBMClassifier(
            n_jobs=-1,
            random_state=42
        ))
    ])

    # RandomForest
    model_rf = ImbPipeline([
        ("pre", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("clf", RandomForestClassifier(
            n_jobs=-1,
            random_state=42
        ))
    ])

    return model_xgb, model_lgbm, model_rf

# ============================================================
# 4) SMART OPTIMIZED GRIDS (FAST)
# ============================================================

def get_grids():

    # XGBoost FAST GRID
    grid_xgb = {
        "clf__max_depth": [3, 5],
        "clf__learning_rate": [0.01, 0.05],
        "clf__n_estimators": [200, 300],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0],
        "clf__reg_alpha": [0, 0.1],
        "clf__reg_lambda": [1]
    }

    # LIGHTGBM FAST GRID
    grid_lgbm = {
        "clf__num_leaves": [15, 31],
        "clf__learning_rate": [0.01, 0.05],
        "clf__n_estimators": [150, 300],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0]
    }

    # RANDOM FOREST FAST GRID
    grid_rf = {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [5, 10, None],
        "clf__min_samples_split": [2, 5],
        "clf__max_features": ["sqrt"]
    }

    return grid_xgb, grid_lgbm, grid_rf

# ============================================================
# 5) TRAIN USING GRIDSEARCH (FAST)
# ============================================================

def tune(model, grid, X_train, y_train, cv=5, name="MODEL"):
    print(f"\n🔍 Tuning {name}...")
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=grid,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        random_state=42
    )
    search.fit(X_train, y_train)
    print(f"Best AUC for {name}: {search.best_score_:.4f}")
    print(f"Best Params for {name}: {search.best_params_}")
    return search.best_estimator_, search.best_score_

# ============================================================
# 6) MAIN TUNING LOGIC
# ============================================================

def run_tuning():

    # load data
    df = load_data()
    X = df.drop(columns=["stroke"])
    y = df["stroke"]

    # compute class imbalance weight
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    scale_pos_weight = neg / pos

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )

    # preprocessing
    preprocessor, num_cols, cat_cols = make_preprocessor(df)

    # models
    model_xgb, model_lgbm, model_rf = get_models(preprocessor, scale_pos_weight)

    # grids
    grid_xgb, grid_lgbm, grid_rf = get_grids()

    # tune models
    best_xgb, auc_xgb = tune(model_xgb, grid_xgb, X_train, y_train, name="XGBoost")
    best_lgbm, auc_lgbm = tune(model_lgbm, grid_lgbm, X_train, y_train, name="LightGBM")
    best_rf, auc_rf = tune(model_rf, grid_rf, X_train, y_train, name="RandomForest")

    # pick best model
    all_models = [
        ("XGBoost", best_xgb, auc_xgb),
        ("LightGBM", best_lgbm, auc_lgbm),
        ("RandomForest", best_rf, auc_rf)
    ]

    best_name, best_model, best_auc = max(all_models, key=lambda x: x[2])

    print(f"\n🏆 BEST MODEL: {best_name} with AUC={best_auc:.4f}")

    # save
    joblib.dump(best_model, "best_model.joblib")
    print("💾 Saved best model to best_model.joblib")

    return best_model

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    run_tuning()
