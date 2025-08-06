import os

from sklearn.model_selection import train_test_split

import src.data.load_data

import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler
from sklearn.compose import ColumnTransformer

from src.utils.logger import get_logger

logger = get_logger(__name__)


def handle_missing_valued(df: pd.DataFrame) -> pd.DataFrame:
    """
    populate missing values in dataframe
    """
    num_cols = df.select_dtypes(include='number').columns
    cat_cols = df.select_dtypes(include='object').columns

    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

    return df


def get_binary_and_multi_categorical_features(df: pd.DataFrame):
    """
    return list of values that have binary or multi categorical features
    """
    binary_features = []
    multi_features = []
    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) == 2:
            binary_features.append(col)
        elif df[col].dtype == 'object' or str(df[col].dtype).startswith('category'):
            if len(unique_vals) > 2:
                multi_features.append(col)
    return binary_features, multi_features


def get_robust_scaling_features(df: pd.DataFrame, threshold: float = 0.05):
    """Return list of numeric features where > threshold proportion of values are outliers."""
    outlier_features = []
    numeric_cols = df.select_dtypes(include='number').columns

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        if len(outliers) / len(df) > threshold:
            outlier_features.append(col)

    return outlier_features


def get_standard_scaling_features(df: pd.DataFrame, robust_features: list) -> pd.DataFrame:
    """
    return list of numeric features where standard scaling should be applied
    """
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    standard_features = [col for col in numeric_cols if col not in robust_features]
    return standard_features


def build_linear_preprocessing_pipeline(df: pd.DataFrame) -> ColumnTransformer:
    df = handle_missing_valued(df)
    binary_features, multi_features = get_binary_and_multi_categorical_features(df)
    robust_features = get_robust_scaling_features(df)
    standard_features = get_standard_scaling_features(df, robust_features)

    # pipeline to encode binary-valued categorical features using One Hot Encoding
    binary_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    # pipeline to encode multi-valued categorical features using One Hot Encoding
    multi_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    # pipeline to scale numerical features using RobustScaler and handle missing values
    robust_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
    # pipeline to scale numerical features using StandardScaler and handle missing values
    standard_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    # apply the scaling and encoding to the applicable features
    transformers = []
    if binary_features:
        transformers.append(('binary_cat', binary_pipeline, binary_features))
    if multi_features:
        transformers.append(('multi_cat', multi_pipeline, multi_features))
    if robust_features:
        transformers.append(('robust_num', robust_pipeline, robust_features))
    if standard_features:
        transformers.append(('standard_num', standard_pipeline, standard_features))

    preprocessor = ColumnTransformer(transformers)

    logger.info("Preprocessing pipeline built successfully.")
    # Return preprocessor and feature lists so caller can access them
    return preprocessor, binary_features, multi_features, robust_features, standard_features


def build_tree_preprocessing_pipeline(df: pd.DataFrame) -> ColumnTransformer:
    """
    build pipeline for preprocessing (decision tree)
    """
    df = handle_missing_valued(df)
    binary_features, multi_features = get_binary_and_multi_categorical_features(df)
    robust_features = get_robust_scaling_features(df)
    standard_features = get_standard_scaling_features(df, robust_features)

    all_cat_features = binary_features + multi_features

    ordinal_cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    # For tree models, numeric features usually do not need scaling but can impute missing values
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
        # Optional scaler can be added here if desired
    ])

    transformers = []
    if all_cat_features:
        transformers.append(('cat', ordinal_cat_pipeline, all_cat_features))
    if robust_features:
        transformers.append(('robust_num', numeric_pipeline, robust_features))
    if standard_features:
        transformers.append(('standard_num', numeric_pipeline, standard_features))

    preprocessor = ColumnTransformer(transformers)
    return preprocessor, all_cat_features, robust_features, standard_features


def preprocess_and_transform(df: pd.DataFrame, target_column: str = None, model_type='tree'):
    """
    process and transform data to for tree or linear models
    """
    df = df.copy()

    if target_column:
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        X = df
        y = None

    if model_type == 'linear':
        preprocessor, binary_features, multi_features, robust_features, standard_features = build_linear_preprocessing_pipeline(
            X)
        X_transformed = preprocessor.fit_transform(X)

        if binary_features:
            binary_names = preprocessor.named_transformers_['binary_cat']['encoder'].get_feature_names_out(
                binary_features).tolist()

        if multi_features:
            multi_names = preprocessor.named_transformers_['multi_cat']['encoder'].get_feature_names_out(
                multi_features).tolist()

        feature_names = binary_names + multi_names + robust_features + standard_features

    elif model_type == 'tree':
        preprocessor, cat_features, robust_features, standard_features = build_tree_preprocessing_pipeline(X)
        X_transformed = preprocessor.fit_transform(X)
        # Ordinal encoder outputs 1 column per categorical feature (no get_feature_names_out)
        feature_names = cat_features + robust_features + standard_features

    else:
        raise ValueError("Unsupported model_type, choose 'linear' or 'tree'")

    df_transformed = pd.DataFrame(X_transformed, columns=feature_names)

    if y is not None:
        df_transformed[target_column] = y.values

    logger.info("Data preprocessing and transformation complete.")
    return df_transformed, y, preprocessor


def save_processed_data(df: pd.DataFrame, filename: str):
    """
    save new DataFrame as a csv file
    """
    processed_dir = os.path.join(os.path.dirname(__file__), "processed")
    os.makedirs(processed_dir, exist_ok=True)  # Create folder if it doesn't exist

    file_path = os.path.join(processed_dir, filename)
    df.to_csv(file_path, index=False)


def split_data(df, target_column="G3", test_size=0.2, random_state=8):
    """
    Split the DataFrame into training and testing sets.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")

    X, y = get_X_y(df, target_column)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def get_X_y(df: pd.DataFrame, target_column="G3"):
    """
    Return the X and y for a DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")

    y = df[target_column]
    X = df.drop(columns=[target_column])

    return X, y

    print(e)
