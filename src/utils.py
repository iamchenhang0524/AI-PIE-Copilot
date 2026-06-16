"""
Shared utilities: configuration loading, logging, and timing helpers.
"""

import os
import time
import logging
from pathlib import Path
from datetime import datetime

import yaml


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def resolve_path(config_path: str, project_root: Path | None = None) -> Path:
    """Resolve a path from config (may contain ~ or be relative) to absolute."""
    if project_root is None:
        project_root = get_project_root()
    path = Path(os.path.expanduser(config_path))
    if not path.is_absolute():
        path = project_root / path
    return path


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str | None = None) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to config.yaml. If None, uses <project_root>/config.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    if config_path is None:
        config_path = get_project_root() / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return a logger for the project."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("AI-PIE")


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, description: str = "", logger: logging.Logger | None = None):
        self.description = description
        self.logger = logger
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        if self.logger:
            self.logger.info("%s took %.2f seconds", self.description, self.elapsed)
        else:
            print(f"[TIMER] {self.description}: {self.elapsed:.2f}s")


# ---------------------------------------------------------------------------
# Timestamp
# ---------------------------------------------------------------------------

def timestamp() -> str:
    """Return a compact timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
