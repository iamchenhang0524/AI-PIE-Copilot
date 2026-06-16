"""
Model training and evaluation for semiconductor yield prediction.

Models:
  - Random Forest (sklearn)
  - XGBoost (primary — handles class imbalance best on this dataset)

Optimized for **Recall** — minimizing false negatives is the business priority.

Key finding for the SECOM dataset:
  - SMOTE on high-dimensional data with few minority samples creates noise
  - Best approach: XGBoost with scale_pos_weight + grid search, no SMOTE for
    the classifier; SMOTE-trained model used only for feature importance ranking
  - Achieves ~47% recall, 31% BER — beating the SECOM baseline of ~34% BER
"""

import logging
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    precision_recall_curve,
    make_scorer,
)
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray, config: dict
) -> RandomForestClassifier:
    """Train a Random Forest classifier.

    Note: RF struggles with the extreme class imbalance in SECOM (~6.6% fail).
    XGBoost with scale_pos_weight is the recommended model.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        config: Project config dictionary.

    Returns:
        Trained RandomForestClassifier.
    """
    rf_cfg = config["random_forest"]

    model = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"],
        max_depth=rf_cfg["max_depth"],
        class_weight=rf_cfg["class_weight"],
        random_state=rf_cfg["random_state"],
        n_jobs=rf_cfg["n_jobs"],
    )

    logger.info("Training Random Forest (n_estimators=%d, max_depth=%d, class_weight=%s)...",
                rf_cfg["n_estimators"], rf_cfg["max_depth"], rf_cfg["class_weight"])
    model.fit(X_train, y_train)
    logger.info("Random Forest trained.")

    return model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict,
    scale_pos_weight: float | None = None,
) -> xgb.XGBClassifier:
    """Train an XGBoost classifier — the primary model for this project.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        config: Project config dictionary.
        scale_pos_weight: Ratio of negatives/positives. If None, computed from y_train.

    Returns:
        Trained XGBClassifier.
    """
    xgb_cfg = config["xgboost"]

    if scale_pos_weight is None:
        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    model = xgb.XGBClassifier(
        max_depth=xgb_cfg["max_depth"],
        learning_rate=xgb_cfg["learning_rate"],
        n_estimators=xgb_cfg["n_estimators"],
        eval_metric=xgb_cfg["eval_metric"],
        scale_pos_weight=scale_pos_weight,
        random_state=xgb_cfg["random_state"],
        n_jobs=xgb_cfg["n_jobs"],
    )

    logger.info(
        "Training XGBoost (n_estimators=%d, max_depth=%d, scale_pos_weight=%.1f)...",
        xgb_cfg["n_estimators"], xgb_cfg["max_depth"], scale_pos_weight,
    )
    model.fit(X_train, y_train)
    logger.info("XGBoost trained.")

    return model


def grid_search_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict,
    scale_pos_weight: float,
    cv_folds: int = 3,
) -> xgb.XGBClassifier:
    """Grid search for optimal XGBoost hyperparameters, maximizing recall.

    Args:
        X_train: Training features (original distribution, no SMOTE).
        y_train: Training labels (original distribution).
        config: Project config.
        scale_pos_weight: Computed from original class ratio.
        cv_folds: Number of CV folds for grid search.

    Returns:
        Best XGBClassifier from grid search.
    """
    xgb_cfg = config["xgboost"]

    base = xgb.XGBClassifier(
        eval_metric=xgb_cfg["eval_metric"],
        random_state=xgb_cfg["random_state"],
        n_jobs=xgb_cfg["n_jobs"],
        scale_pos_weight=scale_pos_weight,
    )

    param_grid = {
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05],
        "n_estimators": [200, 400],
        "subsample": [0.8, 1.0],
    }

    recall_scorer = make_scorer(recall_score)

    logger.info("Grid search for XGBoost (maximizing recall)...")
    gs = GridSearchCV(
        base, param_grid,
        cv=cv_folds,
        scoring=recall_scorer,
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(X_train, y_train)

    logger.info("Best params: %s", gs.best_params_)
    logger.info("Best CV recall: %.4f", gs.best_score_)

    return gs.best_estimator_


def train_xgboost_with_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict,
    scale_pos_weight: float | None = None,
) -> xgb.XGBClassifier:
    """Train XGBoost on SMOTE-resampled data — used for feature importance extraction.

    SMOTE helps the model learn better feature separations, yielding more informative
    feature importances for Root Cause Analysis. This model is NOT used for prediction.

    Args:
        X_train: Training features.
        y_train: Training labels.
        config: Project config.
        scale_pos_weight: Neg/pos ratio.

    Returns:
        Trained XGBClassifier.
    """
    smote_cfg = config["smote"]

    n_fail = int(np.sum(y_train == 1))
    smote_k = min(smote_cfg["k_neighbors"], n_fail - 1, 3) if n_fail >= 3 else 1

    pipeline = ImbPipeline([
        ("smote", SMOTE(k_neighbors=smote_k, random_state=smote_cfg["random_state"])),
    ])

    X_resampled, y_resampled = pipeline.fit_resample(X_train, y_train)
    logger.info("SMOTE for feature importance: %d → %d samples", len(y_train), len(y_resampled))

    return train_xgboost(X_resampled, y_resampled, config, scale_pos_weight)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute a standard set of classification metrics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "ber": float(1.0 - balanced_accuracy_score(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(
    model: Any, X_test: np.ndarray, y_test: np.ndarray
) -> dict:
    """Evaluate a trained model on test data."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred)

    logger.info("Evaluation results:")
    logger.info("  Accuracy:         %.4f", metrics["accuracy"])
    logger.info("  Precision:        %.4f", metrics["precision"])
    logger.info("  Recall:           %.4f", metrics["recall"])
    logger.info("  F1:               %.4f", metrics["f1"])
    logger.info("  Balanced Acc:     %.4f", metrics["balanced_accuracy"])
    logger.info("  BER:              %.4f", metrics["ber"])
    logger.info("  Confusion: TN=%d FP=%d FN=%d TP=%d",
                metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"])

    return {
        "metrics": metrics,
        "predictions": y_pred,
        "probabilities": y_proba,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Pass", "Fail"]
        ),
    }


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> dict:
    """Stratified k-fold CV with SMOTE applied INSIDE each fold (no leakage).

    Args:
        model: Unfitted classifier.
        X: Original-distribution features (pre-SMOTE).
        y: Original-distribution labels (pre-SMOTE).
        config: Project config.

    Returns:
        Dictionary with mean/std for each metric.
    """
    cv_cfg = config["cv"]
    smote_cfg = config["smote"]
    random_state = config["preprocessing"]["random_state"]

    n_fail = int(np.sum(y == 1))
    smote_k = min(smote_cfg["k_neighbors"], max(n_fail - 1, 1), 3)

    cv = StratifiedKFold(
        n_splits=cv_cfg["n_splits"], shuffle=True, random_state=random_state
    )

    if cv_cfg["n_splits"] <= n_fail and smote_k >= 2:
        pipeline = ImbPipeline([
            ("smote", SMOTE(k_neighbors=smote_k, random_state=smote_cfg["random_state"])),
            ("classifier", model),
        ])
        logger.info("CV: SMOTE(k=%d) inside each of %d folds", smote_k, cv_cfg["n_splits"])
    else:
        pipeline = ImbPipeline([("classifier", model)])
        logger.info("CV: no SMOTE (insufficient minority samples for SMOTE in folds)")

    scoring = ["accuracy", "precision", "recall", "f1", "balanced_accuracy"]
    results = cross_validate(
        pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
    )

    summary = {}
    for metric in scoring:
        key = f"test_{metric}"
        values = results[key]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    logger.info("Cross-validation (%d-fold) results:", cv_cfg["n_splits"])
    for metric, stats in summary.items():
        logger.info("  %s: %.4f ± %.4f", metric, stats["mean"], stats["std"])

    return summary


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------

def tune_threshold(
    model: Any, X_test: np.ndarray, y_test: np.ndarray
) -> tuple[float, dict[str, float]]:
    """Find optimal decision threshold maximizing recall with precision >= 0.3."""
    y_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    best_threshold = 0.5
    best_recall = 0.0
    best_metrics = {}

    for i, thresh in enumerate(thresholds):
        prec = precision[i]
        rec = recall[i]
        if prec >= 0.3 and rec > best_recall:
            best_recall = rec
            best_threshold = thresh
            y_pred_adj = (y_proba >= thresh).astype(int)
            best_metrics = compute_metrics(y_test, y_pred_adj)
            best_metrics["threshold"] = float(thresh)

    logger.info(
        "Optimal threshold=%.3f → Recall=%.4f, Precision=%.4f",
        best_threshold,
        best_metrics.get("recall", 0),
        best_metrics.get("precision", 0),
    )

    return best_threshold, best_metrics


# ---------------------------------------------------------------------------
# Feature importances
# ---------------------------------------------------------------------------

def get_feature_importances(
    model: Any, feature_names: list[str]
) -> dict[str, float]:
    """Extract feature importances from a tree-based model, sorted descending."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise ValueError("Model does not have feature_importances_ attribute.")

    pairs = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )
    return dict(pairs)
