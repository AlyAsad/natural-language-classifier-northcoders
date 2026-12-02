"""Train an emotion classifier on the cleaned dataset and save it with pickle.
"""

import argparse
import logging
import os
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "cleaned_dataset.csv"
DEFAULT_MODEL = ROOT / "models" / "trained_model.pkl"


def load_data(path):
    """Read the cleaned CSV from a local path or s3:// URL."""
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows", len(df))
    return df


def build_model():
    """TF-IDF (words + bigrams) into logistic regression. Balanced class weights help the rare classes."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def evaluate(model, X, y, label_names):
    """Log accuracy, macro precision/recall/F1, a classification report and confusion matrix. Returns the metrics."""
    pred = model.predict(X)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    metrics = {"accuracy": accuracy_score(y, pred), "precision": precision, "recall": recall, "f1": f1}
    logger.info("Validation metrics (macro avg): %s", {k: round(v, 4) for k, v in metrics.items()})

    labels = sorted(label_names)
    names = [label_names[i] for i in labels]
    logger.info("Classification report:\n%s",
                classification_report(y, pred, labels=labels, target_names=names, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=names, columns=names)
    logger.info("Confusion matrix (rows = true, columns = predicted):\n%s", cm)
    return metrics


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved model to %s", path)


def run(data_path, model_path, test_size=0.2, seed=42):
    """Load -> split -> train -> evaluate -> save. Returns (model, validation metrics)."""
    df = load_data(data_path)
    label_names = dict(zip(df["label"], df["label_name"]))
    X_train, X_val, y_train, y_val = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=seed, stratify=df["label"]
    )
    logger.info("Training on %d rows, validating on %d", len(X_train), len(X_val))
    model = build_model().fit(X_train, y_train)
    metrics = evaluate(model, X_val, y_val, label_names)
    save_model(model, model_path)
    return model, metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.getenv("DATA_PATH", str(DEFAULT_DATA)),
                        help="cleaned CSV: local path or s3:// URL (env DATA_PATH)")
    parser.add_argument("--model-out", default=os.getenv("MODEL_PATH", str(DEFAULT_MODEL)),
                        help="where to write the pickled model (env MODEL_PATH)")
    args = parser.parse_args()
    run(args.data, args.model_out)
