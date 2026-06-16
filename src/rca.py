"""
Root Cause Analysis (RCA): Extract the top-K sensors most responsible for
yield excursions based on model feature importances.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.utils import timestamp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Top-K sensor extraction
# ---------------------------------------------------------------------------

def get_top_sensors(
    feature_importances: dict[str, float], top_k: int = 3
) -> list[tuple[str, float]]:
    """Extract the top-K sensor IDs from feature importance rankings.

    Args:
        feature_importances: Dict mapping feature_name → importance_score (sorted descending).
        top_k: Number of top sensors to return.

    Returns:
        List of (sensor_id, importance_score) tuples, length top_k.
    """
    items = list(feature_importances.items())[:top_k]
    logger.info("Top-%d contributing sensors:", top_k)
    for rank, (sensor, importance) in enumerate(items, 1):
        logger.info("  #%d: %s (importance=%.6f)", rank, sensor, importance)
    return items


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------

def compare_models(
    rf_importances: dict[str, float],
    xgb_importances: dict[str, float],
    rf_metrics: dict,
    xgb_metrics: dict,
    top_k: int = 3,
) -> dict:
    """Compare Random Forest and XGBoost results side-by-side.

    Args:
        rf_importances: RF feature importances (sorted descending).
        xgb_importances: XGBoost feature importances (sorted descending).
        rf_metrics: RF evaluation metrics dict.
        xgb_metrics: XGBoost evaluation metrics dict.
        top_k: Number of top sensors to compare.

    Returns:
        Comparison dictionary with metric table and sensor overlap.
    """
    rf_top = set(feature for feature, _ in list(rf_importances.items())[:top_k])
    xgb_top = set(feature for feature, _ in list(xgb_importances.items())[:top_k])

    overlap = rf_top & xgb_top
    jaccard = len(overlap) / len(rf_top | xgb_top) if (rf_top | xgb_top) else 0

    logger.info("Model comparison (Top-%d sensors):", top_k)
    logger.info("  RF top sensors:    %s", sorted(rf_top))
    logger.info("  XGBoost top sensors: %s", sorted(xgb_top))
    logger.info("  Overlap:           %s", sorted(overlap))
    logger.info("  Jaccard similarity: %.2f", jaccard)

    # Metric comparison table
    metric_keys = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "ber"]
    metric_table = {}
    logger.info("\n%-20s %12s %12s", "Metric", "RF", "XGBoost")
    logger.info("-" * 46)
    for key in metric_keys:
        rf_val = rf_metrics.get(key)
        xgb_val = xgb_metrics.get(key)
        if rf_val is not None and xgb_val is not None:
            metric_table[key] = {"rf": rf_val, "xgb": xgb_val}
            logger.info("%-20s %12.4f %12.4f", key, rf_val, xgb_val)

    return {
        "rf_top_sensors": sorted(rf_top),
        "xgb_top_sensors": sorted(xgb_top),
        "overlap": sorted(overlap),
        "jaccard_similarity": jaccard,
        "metric_table": metric_table,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_rca_results(
    top_sensors: list[tuple[str, float]],
    model_name: str,
    output_dir: str | Path,
) -> Path:
    """Save RCA top-sensor results to a JSON file for downstream agent consumption.

    Args:
        top_sensors: List of (sensor_id, importance) tuples.
        model_name: Name of the model that produced these results.
        output_dir: Directory for output files.

    Returns:
        Path to the saved JSON file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "model": model_name,
        "timestamp": timestamp(),
        "top_sensors": [
            {"sensor_id": sensor, "importance_score": float(score)}
            for sensor, score in top_sensors
        ],
    }

    out_path = output_dir / f"top_sensors_{timestamp()}.json"
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    logger.info("RCA results saved to %s", out_path)
    return out_path


def select_best_model(
    rf_result: dict, xgb_result: dict
) -> tuple[str, Any, list[tuple[str, float]]]:
    """Select the best model based on recall (primary metric).

    Args:
        rf_result: Dict with keys 'model', 'metrics', 'feature_importances'.
        xgb_result: Same structure for XGBoost.

    Returns:
        (model_name, model_object, top_sensors_list)
    """
    rf_recall = rf_result["metrics"]["recall"]
    xgb_recall = xgb_result["metrics"]["recall"]

    if rf_recall >= xgb_recall:
        logger.info("Selected Random Forest (recall=%.4f) as best model", rf_recall)
        return "random_forest", rf_result["model"], rf_result.get("top_sensors", [])
    else:
        logger.info("Selected XGBoost (recall=%.4f) as best model", xgb_recall)
        return "xgboost", xgb_result["model"], xgb_result.get("top_sensors", [])
