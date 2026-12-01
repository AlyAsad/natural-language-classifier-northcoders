"""Download the emotion dataset, clean it and save it as CSV.

Runs as a local script (`python src/ingest.py [--force]`) or as an AWS Lambda (`ingest.handler`).
All settings come from environment variables, see README.md.
"""

import argparse
import logging
import os
from pathlib import Path

from datasets import load_dataset

from clean import clean

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"


def load_raw(name, config, revision=None, force=False):
    """Download the dataset (or reuse the Hugging Face cache) and return (DataFrame, label names)."""
    logger.info("Loading %s (config=%s, revision=%s, force=%s)", name, config, revision, force)
    ds = load_dataset(
        name,
        config,
        split="train",
        revision=revision,
        download_mode="force_redownload" if force else None,
    )
    return ds.to_pandas(), ds.features["label"].names


def save(df, filepath):
    """Write CSV via a temp file, so a crash never leaves a half-written file that looks complete."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp = filepath.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(filepath)
    logger.info("Saved %d rows to %s", len(df), filepath)


def run(output_dir=None, force=False):
    """Ingest pipeline: skip if output exists (unless force), else load -> clean -> save. Returns output path."""
    output_dir = Path(output_dir or os.getenv("OUTPUT_DIR") or DEFAULT_OUTPUT_DIR)
    filepath = output_dir / os.getenv("OUTPUT_FILE", "cleaned_dataset.csv")

    if filepath.is_file() and not force:
        logger.info("%s already exists, skipping (use --force to rebuild)", filepath)
        return filepath

    raw, label_names = load_raw(
        os.getenv("DATASET_NAME", "dair-ai/emotion"),
        os.getenv("DATASET_CONFIG", "unsplit"),
        os.getenv("DATASET_REVISION"),
        force,
    )
    df = clean(raw, label_names)
    logger.info("Cleaned %d raw rows down to %d", len(raw), len(df))
    save(df, filepath)
    return filepath


def handler(event, context):
    """AWS Lambda entry point. Only /tmp is writable in Lambda."""
    event = event or {}
    path = run(os.getenv("OUTPUT_DIR", "/tmp/data"), force=bool(event.get("force")))
    return {"statusCode": 200, "output": str(path)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # hide per-request noise from huggingface downloads
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download and rebuild even if output exists")
    run(force=parser.parse_args().force)
