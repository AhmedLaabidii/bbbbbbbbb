from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
        ]), cat_cols)
    ])

def build_pipeline(model, num_cols, cat_cols):
    return ImbPipeline([
        ('preprocessor', build_preprocessor(num_cols, cat_cols)),
        ('smote', SMOTE(random_state=42)),
        ('clf', model)
    ])

# Preprocessing for stroke dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_csv(path):
    # Just load the CSV, basic check
    if not path or not isinstance(path, str):
        raise ValueError("CSV path must be a non-empty string")
    df = pd.read_csv(path)
    if df.empty:
        print("Warning: loaded empty dataframe")
    return df

def clean_categorical_whitespace(df, cat_cols):
    # Remove leading/trailing spaces in categoricals
    for col in cat_cols:
        if col in df:
            df[col] = df[col].astype(str).str.strip()
    return df

def fill_missing(df, num_cols, cat_cols):
    # Fill missing: median for numbers, 'Unknown' for categoricals
    for col in num_cols:
        if col in df:
            median = df[col].median()
            df[col] = df[col].fillna(median)
    for col in cat_cols:
        if col in df:
            df[col] = df[col].fillna('Unknown')
    return df

def drop_dupes(df):
    # Drop duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"Dropped {before-after} duplicates")
    return df

def fix_column_types(df, num_cols, cat_cols):
    # Make sure dtypes are right
    for col in num_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    for col in cat_cols:
        if col in df:
            df[col] = df[col].astype(str)
    return df

def split_train_test(df, target, test_size=0.2, seed=42):
    # Split with stratification, basic guard
    if target not in df:
        raise KeyError(f"Target column '{target}' not found in dataframe")
    X = df.drop(columns=[target])
    y = df[target]
    if y.nunique() < 2:
        print("Warning: target column has <2 unique values")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_train, X_test, y_train, y_test
