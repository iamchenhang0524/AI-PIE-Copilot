#!/usr/bin/env python3
"""
Download the UCI SECOM dataset and extract it to data/raw/.

Usage:
    python scripts/download_data.py
"""

import os
import sys
import shutil
import zipfile
import urllib.request
from pathlib import Path

# Add project root to path so we can import src.utils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import load_config, resolve_path, setup_logging

logger = setup_logging()


def download_secom(config: dict) -> None:
    """Download and extract the SECOM dataset.

    Args:
        config: Project configuration dictionary.
    """
    raw_dir = resolve_path(config["paths"]["raw_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    url = config["data"]["secom_url"]
    zip_path = raw_dir / "secom.zip"

    # Download
    logger.info("Downloading SECOM dataset from %s ...", url)
    try:
        urllib.request.urlretrieve(url, zip_path)
        logger.info("Downloaded to %s (%.1f KB)", zip_path, zip_path.stat().st_size / 1024)
    except Exception as e:
        logger.error("Download failed: %s", e)
        logger.info(
            "You can download manually from %s and extract to %s", url, raw_dir
        )
        sys.exit(1)

    # Extract
    logger.info("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    logger.info("Extracted to %s", raw_dir)

    # Remove zip
    zip_path.unlink()

    # Copy secom.names if available locally
    names_source = os.path.expanduser(config["data"]["secom_names_source"])
    if os.path.exists(names_source):
        dest = raw_dir / "secom.names"
        shutil.copy(names_source, dest)
        logger.info("Copied secom.names from %s", names_source)
    else:
        logger.warning("secom.names not found at %s — skipping copy", names_source)

    # List extracted files
    logger.info("Files in %s:", raw_dir)
    for f in sorted(raw_dir.iterdir()):
        logger.info("  %s  (%d bytes)", f.name, f.stat().st_size)


if __name__ == "__main__":
    config = load_config()
    download_secom(config)
    logger.info("Done.")
