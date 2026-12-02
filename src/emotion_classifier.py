"""Load the trained emotion model and classify new sentences."""

import logging
import pickle

import pandas as pd

from clean import clean_text

logger = logging.getLogger(__name__)

# Class ids used by dair-ai/emotion, in order (see README).
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


class EmotionClassifier:
    def __init__(self, model_path):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        logger.debug("Loaded model from %s", model_path)

    def classify(self, text):
        """Return (emotion, confidence 0-1) for one sentence. Raises ValueError if the text is empty."""
        cleaned = clean_text(pd.Series([str(text)]))[0]  # same preprocessing as training
        if not cleaned:
            raise ValueError("Text is empty")
        probs = self.model.predict_proba([cleaned])[0]
        logger.debug("Input %r -> %s", cleaned, {LABELS[c]: round(float(p), 3) for c, p in zip(self.model.classes_, probs)})
        best = probs.argmax()
        return LABELS[self.model.classes_[best]], float(probs[best])
