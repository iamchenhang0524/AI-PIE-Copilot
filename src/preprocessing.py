"""
Preprocessing pipeline for the SECOM dataset.

Steps:
  1. Drop columns with > threshold fraction of missing values
  2. Remove zero-variance (constant) features via VarianceThreshold
  3. Feature selection via SelectKBest (reduce dimensionality before SMOTE)
  4. KNN imputation for remaining missing values
  5. Stratified train/test split
  6. SMOTE oversampling of the minority class (training data only)

Key design decision: SMOTE on high-dimensional data with few minority samples
creates poor synthetic samples. We reduce to ~50 features via univariate selection
before SMOTE, ensuring synthetic samples are realistic.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.impute import KNNImputer
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: Drop high-NaN columns
# ---------------------------------------------------------------------------

def drop_high_nan_columns(
    df: pd.DataFrame, threshold: float = 0.5, label_col: str = "label"
) -> Tuple[pd.DataFrame, list[str]]:
    """Drop feature columns where the fraction of NaN values exceeds `threshold`.

    Args:
        df: DataFrame with feature columns and a label column.
        threshold: Maximum allowed fraction of missing values (0.0 to 1.0).
        label_col: Name of the label column (never dropped).

    Returns:
        (filtered_df, list_of_dropped_column_names)
    """
    feature_cols = [c for c in df.columns if c != label_col]
    nan_frac = df[feature_cols].isna().mean()

    dropped = nan_frac[nan_frac > threshold].index.tolist()
    keep = nan_frac[nan_frac <= threshold].index.tolist()

    logger.info(
        "NaN threshold=%.0f%%: dropping %d columns, keeping %d",
        threshold * 100, len(dropped), len(keep),
    )
    if dropped:
        logger.info("Dropped columns (first 10): %s", dropped[:10])

    result = df[keep + [label_col]].copy()
    return result, dropped


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def prepare_data(
    df: pd.DataFrame,
    config: dict,
    label_col: str = "label",
    use_smote: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Run the full preprocessing workflow and return train/test arrays.

    Steps:
      1. VarianceThreshold: remove constant (zero-variance) features
      2. SelectKBest: keep top-k features (univariate f_classif) to reduce dimensionality
      3. KNNImputer: impute remaining missing values
      4. Stratified train/test split
      5. SMOTE: oversample minority class on training data only (optional)

    Args:
        df: Merged DataFrame with feature columns and label column.
        config: Project configuration dictionary.
        label_col: Name of the label column.
        use_smote: Whether to apply SMOTE to training data.

    Returns:
        (X_train_smote, X_train_original, X_test, y_train_smote, y_train_original, y_test, kept_feature_names)
        - X_train_smote: SMOTE-resampled training features (or same as original if use_smote=False)
        - X_train_original: Original (pre-SMOTE) training features for honest CV
        - Both are numpy arrays; feature_names preserves the column order after selection.
    """
    pp = config["preprocessing"]
    smote_cfg = config["smote"]
    # Feature selection k — reduce to this many features before SMOTE
    feature_k = config.get("preprocessing", {}).get("feature_select_k", 50)

    feature_cols = [c for c in df.columns if c != label_col]
    X = df[feature_cols]
    y = df[label_col]

    logger.info("Starting data preparation: %d features, %d samples", X.shape[1], X.shape[0])

    # ---- Step 1: VarianceThreshold ----
    vt = VarianceThreshold(threshold=pp["variance_threshold"])
    X_vt = vt.fit_transform(X)
    vt_indices = vt.get_support(indices=True)
    vt_names = [feature_cols[i] for i in vt_indices]
    logger.info("VarianceThreshold: %d → %d features (%d constant removed)",
                X.shape[1], len(vt_names), X.shape[1] - len(vt_names))

    # ---- Step 2: KNN Imputation (before feature selection, so selection sees clean data) ----
    knn = KNNImputer(n_neighbors=pp["knn_imputer_n_neighbors"])
    X_imp = knn.fit_transform(X_vt)
    logger.info("KNN imputation complete (k=%d)", pp["knn_imputer_n_neighbors"])

    # ---- Step 3: Feature Selection (SelectKBest) ----
    # Use at most feature_k features, or all if we have fewer
    k_actual = min(feature_k, X_imp.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_actual)
    X_selected = selector.fit_transform(X_imp, y)
    selected_indices = selector.get_support(indices=True)
    kept_names = [vt_names[i] for i in selected_indices]
    logger.info("SelectKBest: %d → %d features (k=%d)", X_imp.shape[1], X_selected.shape[1], k_actual)

    # ---- Step 4: Stratified train/test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y,
        test_size=pp["test_size"],
        random_state=pp["random_state"],
        stratify=y,
    )
    logger.info("Train/test split: %d train, %d test (stratified)", len(X_train), len(X_test))
    logger.info("Original train distribution: pass=%d, fail=%d",
                (y_train == 0).sum(), (y_train == 1).sum())

    # ---- Step 5: SMOTE (optional) ----
    y_train_original = y_train.values.copy()
    X_train_original = X_train.copy()

    if use_smote and smote_cfg.get("k_neighbors", 5) <= (y_train == 1).sum():
        smote = SMOTE(
            k_neighbors=min(smote_cfg["k_neighbors"], (y_train == 1).sum() - 1),
            random_state=smote_cfg["random_state"],
        )
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        logger.info("After SMOTE — train: pass=%d, fail=%d",
                    (y_train_smote == 0).sum(), (y_train_smote == 1).sum())
    else:
        if use_smote:
            logger.warning("SMOTE skipped: not enough minority samples (k=%d > n_fail=%d)",
                         smote_cfg["k_neighbors"], (y_train == 1).sum())
        X_train_smote = X_train.copy()
        y_train_smote = y_train_original.copy()

    return (
        X_train_smote,
        X_train_original,
        X_test,
        y_train_smote,
        y_train_original,
        y_test.values,
        kept_names,
    )
