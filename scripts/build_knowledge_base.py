#!/usr/bin/env python3
"""
Build the semiconductor sensor knowledge base and persist to ChromaDB.

Usage:
    python scripts/build_knowledge_base.py

This script generates synthetic sensor metadata for all 590 SECOM features,
embeds them with sentence-transformers, and stores the vectors in ChromaDB
for retrieval by the AI-PIE Copilot agent.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import load_config, setup_logging, Timer
from src.knowledge_base import generate_sensor_documents, create_chroma_collection

logger = setup_logging()


def main():
    config = load_config()

    with Timer("Knowledge base construction", logger):
        # Generate synthetic sensor metadata
        documents = generate_sensor_documents(config)
        logger.info("Generated %d sensor documents", len(documents))

        # Show a sample document
        if documents:
            sample = documents[0]
            logger.info("Sample document:")
            logger.info("  sensor_id:   %s", sample["sensor_id"])
            logger.info("  module:      %s", sample["module"])
            logger.info("  equipment:   %s", sample["equipment"])
            logger.info("  sensor_name: %s", sample["sensor_name"])
            logger.info("  sop:         %s", sample["sop_reference"])

        # Embed and persist to ChromaDB
        collection = create_chroma_collection(documents, config)

        # Verify
        count = collection.count()
        logger.info("ChromaDB collection verified: %d documents stored", count)

        # Spot-check retrieval
        test_id = "sensor_042"
        result = collection.get(ids=[test_id], include=["documents", "metadatas"])
        if result["documents"] and result["documents"][0]:
            logger.info("Spot-check retrieval of '%s': OK (%d chars)",
                        test_id, len(result["documents"][0]))
        else:
            logger.warning("Spot-check retrieval of '%s': NOT FOUND", test_id)

    logger.info("Knowledge base build complete!")


if __name__ == "__main__":
    main()
