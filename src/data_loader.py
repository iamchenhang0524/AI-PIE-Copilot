"""
Load and parse the raw UCI SECOM dataset files into pandas DataFrames.

The SECOM dataset consists of two files:
  - secom.data: 1567 rows x N features, space-separated, NaN for missing values
  - secom_labels.data: 1567 rows, each line is "<label> <timestamp>"
    where label is -1 (pass) or 1 (fail).
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_secom_data(raw_dir: str | Path) -> pd.DataFrame:
    """Load the SECOM feature matrix.

    Args:
        raw_dir: Path to the directory containing secom.data.

    Returns:
        DataFrame of shape (1567, N_features) with columns named sensor_000, sensor_001, ...
        NaN values are preserved where the raw data contained 'NaN'.
    """
    raw_dir = Path(raw_dir)
    data_path = raw_dir / "secom.data"

    # The SECOM data file is space-separated with NaN markers
    df = pd.read_csv(
        data_path,
        sep=r"\s+",
        header=None,
        na_values="NaN",
        engine="python",
    )

    # Name columns as sensor_000, sensor_001, ...
    n_features = df.shape[1]
    df.columns = [f"sensor_{i:03d}" for i in range(n_features)]

    logger.info("Loaded feature matrix: %d rows x %d columns", df.shape[0], df.shape[1])
    logger.info("Total missing values: %d (%.1f%%)", df.isna().sum().sum(),
                100 * df.isna().sum().sum() / (df.shape[0] * df.shape[1]))

    return df


def load_secom_labels(raw_dir: str | Path) -> pd.Series:
    """Load the SECOM labels and convert to binary (0=pass, 1=fail).

    Args:
        raw_dir: Path to the directory containing secom_labels.data.

    Returns:
        Series of shape (1567,) with binary labels: 0 for pass (-1), 1 for fail (1).
    """
    raw_dir = Path(raw_dir)
    labels_path = raw_dir / "secom_labels.data"

    # Each line: "<label> <timestamp>"
    # Parse with regex to extract label and optional timestamp
    rows = []
    with open(labels_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            label = float(parts[0])
            rows.append(label)

    labels = pd.Series(rows, name="raw_label")

    # Map -1 → 0 (pass), 1 → 1 (fail) for binary classification
    y = labels.map({-1.0: 0, 1.0: 1})

    n_pass = (y == 0).sum()
    n_fail = (y == 1).sum()
    logger.info("Labels loaded: %d pass, %d fail (%.1f%% fail rate)",
                n_pass, n_fail, 100 * n_fail / len(y))

    return y


def merge_features_labels(
    X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Merge feature matrix and labels into a single DataFrame.

    Args:
        X: Feature DataFrame.
        y: Label Series.

    Returns:
        DataFrame with feature columns plus a 'label' column.
    """
    df = X.copy()
    df["label"] = y.values
    logger.info("Merged DataFrame: %d rows, %d columns (incl. label)", df.shape[0], df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Quick inspection
# ---------------------------------------------------------------------------

def summarize_data(df: pd.DataFrame) -> dict:
    """Return a summary dictionary for the merged DataFrame.

    Args:
        df: Merged DataFrame with 'label' column.

    Returns:
        Dictionary with key statistics.
    """
    feature_cols = [c for c in df.columns if c != "label"]
    return {
        "n_samples": len(df),
        "n_features": len(feature_cols),
        "n_pass": int((df["label"] == 0).sum()),
        "n_fail": int((df["label"] == 1).sum()),
        "fail_rate": round(float(df["label"].mean()) * 100, 2),
        "total_missing": int(df[feature_cols].isna().sum().sum()),
        "missing_pct": round(
            float(df[feature_cols].isna().sum().sum() / (df.shape[0] * len(feature_cols)) * 100), 2
        ),
    }
