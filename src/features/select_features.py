# src/features/select_features.py
from xml.sax.handler import all_features

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA

from src.data.load_data import load_csv
from src.data.preprocess_data import preprocess_and_transform, save_processed_data
from src.features import build_features


def select_k_best_features(X, y, k=10):
    """
    Select top k features using univariate linear regression test.
    """
    selector = SelectKBest(score_func=f_regression, k=k)
    selector.fit(X, y)
    selected_features = X.columns[selector.get_support()].tolist()
    return selected_features


def select_features_via_importance(X, y, n=10):
    """
    Select top n features based on feature importance from a RandomForestRegressor.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    importance = pd.Series(model.feature_importances_, index=X.columns)
    selected_features = importance.nlargest(n).index.tolist()
    return selected_features


def apply_pca(X, n_components=5):
    """
    Reduce dimensionality of X using PCA.
    """
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X)
    return pd.DataFrame(components, columns=[f'pca_{i + 1}' for i in range(n_components)])


def drop_unwanted_columns(df, drop_cols):
    """
    Drop manually unwanted or irrelevant columns (e.g., IDs).
    """
    return df.drop(columns=drop_cols, errors="ignore")


def remove_highly_correlated(df: pd.DataFrame, threshold: float = 0.9, target_column="G3") -> pd.DataFrame:
    """
    Removes features that are highly correlated with others (above threshold).
    """
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(
        pd.DataFrame(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool),
                     columns=corr_matrix.columns, index=corr_matrix.index)
    )
    to_drop = [column for column in upper.columns if any(upper[column] > threshold) and column != target_column]
    return df.drop(columns=to_drop)
