"""
train_tune_predict.py
Optimized model tuning and prediction for the actual hackathon dataset:
train.csv, test.csv, sample_submission.csv
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import StackingClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# Load Data
# ============================================================

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
sample_sub = pd.read_csv("data/sample_submission.csv")

# Remove outliers
def remove_outliers(df, cols):
    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df
numeric_cols = ["age", "avg_glucose_level", "bmi"]
train = remove_outliers(train, numeric_cols)

def engineer_features(df):
    df['age_bin'] = pd.cut(df['age'], bins=[0, 18, 40, 60, 120], labels=['child', 'young', 'adult', 'senior'])
    df['bmi_cat'] = pd.cut(df['bmi'], bins=[0, 18.5, 25, 30, 100], labels=['underweight', 'normal', 'overweight', 'obese'])
    df['glucose_bin'] = pd.cut(df['avg_glucose_level'], bins=[0, 90, 140, 300], labels=['low', 'normal', 'high'])
    df['age_x_bmi'] = df['age'] * df['bmi']
    df['hypertension_x_heart'] = df['hypertension'] * df['heart_disease']
    return df
train = engineer_features(train)
test = engineer_features(test)

target = "stroke"
X = train.drop(columns=[target])
y = train[target]
numeric_cols = ["age", "avg_glucose_level", "bmi", "age_x_bmi"]
categorical_cols = [
    "gender", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "smoking_status",
    "age_bin", "bmi_cat", "glucose_bin"
]
X = X[numeric_cols + categorical_cols]
test = test[numeric_cols + categorical_cols]

neg = (y == 0).sum()
pos = (y == 1).sum()
scale_pos_weight = neg / pos
print("scale_pos_weight =", scale_pos_weight)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)

def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols)
    ])

def build_pipeline(model):
    return ImbPipeline([
        ("preprocessor", build_preprocessor()),
        ("smote", SMOTE(random_state=42)),
        ("clf", model)
    ])

xgb = XGBClassifier(eval_metric="auc", scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=-1)
lgbm = LGBMClassifier(random_state=42, n_jobs=-1)
rf = RandomForestClassifier(random_state=42, n_jobs=-1)

grid_xgb = {
    "clf__max_depth": [2, 3],
    "clf__learning_rate": [0.05],
    "clf__n_estimators": [200],
    "clf__subsample": [1.0],
    "clf__colsample_bytree": [1.0],
    "clf__reg_alpha": [0],
    "clf__reg_lambda": [1]
}

grid_lgbm = {
    "clf__num_leaves": [10, 15],
    "clf__learning_rate": [0.05],
    "clf__n_estimators": [150],
    "clf__subsample": [1.0],
    "clf__colsample_bytree": [1.0]
}

grid_rf = {
    "clf__n_estimators": [200],
    "clf__max_depth": [3, 5],
    "clf__min_samples_split": [2],
    "clf__max_features": ["sqrt"]
}

cv = StratifiedKFold(n_splits=7, shuffle=True, random_state=42)

def tune_model(model, grid, name):
    print(f"\n🔍 Tuning {name}...")
    pipe = build_pipeline(model)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=grid,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        random_state=42
    )
    search.fit(X_train, y_train)
    print(f"Best AUC for {name}: {search.best_score_:.4f}")
    print("Best params:", search.best_params_)
    return search.best_estimator_, search.best_score_

best_xgb, auc_xgb = tune_model(xgb, grid_xgb, "XGBoost")
best_lgbm, auc_lgbm = tune_model(lgbm, grid_lgbm, "LightGBM")
best_rf, auc_rf = tune_model(rf, grid_rf, "RandomForest")

stacking_estimators = [
    ("xgb", best_xgb),
    ("lgbm", best_lgbm),
    ("rf", best_rf)
]
stacking_model = StackingClassifier(
    estimators=stacking_estimators,
    final_estimator=XGBClassifier(random_state=42, n_jobs=-1),
    cv=3,
    n_jobs=-1
)
stacking_model.fit(X_train, y_train)
val_pred = stacking_model.predict_proba(X_val)[:, 1]
auc_stack = roc_auc_score(y_val, val_pred)
print(f"Stacking Ensemble AUC: {auc_stack:.4f}")

models = [
    ("XGBoost", best_xgb, auc_xgb),
    ("LightGBM", best_lgbm, auc_lgbm),
    ("RandomForest", best_rf, auc_rf),
    ("StackingEnsemble", stacking_model, auc_stack)
]
best_name, best_model, best_auc = max(models, key=lambda x: x[2])
print(f"\n🏆 Best model: {best_name} (AUC={best_auc:.4f})")
train_pred = best_model.predict_proba(X_train)[:, 1]
train_auc = roc_auc_score(y_train, train_pred)
print(f"Training AUC for {best_name}: {train_auc:.4f}")
joblib.dump(best_model, "best_model.joblib")
print("💾 Saved best_model.joblib")

print("\n🔮 Generating final predictions...")
test_predictions = best_model.predict_proba(test)[:, 1]
sample_sub["stroke"] = test_predictions
sample_sub.to_csv("final_submission.csv", index=False)
print("📁 Saved final_submission.csv")
