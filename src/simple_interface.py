"""Command-line interface: type a sentence, get its emotion.

Usage: python src/simple_interface.py [--model PATH] [--debug]
"""

import argparse
import logging
import os

from emotion_classifier import EmotionClassifier
from train_model import DEFAULT_MODEL

EXIT_COMMANDS = {"exit", "quit", "q"}


def run(classifier):
    """Prompt for sentences until the user types an exit command or presses Ctrl+D / Ctrl+C."""
    print("Emotion classifier: type a sentence to find its emotion "
          "(sadness, joy, love, anger, fear or surprise).")
    print("Type 'exit' to quit.\n")
    while True:
        try:
            text = input("> Enter a sentence to classify: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in EXIT_COMMANDS:
            break
        try:
            emotion, confidence = classifier.classify(text)
        except ValueError:
            print("Please enter some text.\n")
            continue
        print(f"[Result] {emotion.capitalize()} ({confidence:.0%} confident)\n")
    print("Goodbye!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", str(DEFAULT_MODEL)),
                        help="path to the pickled model (env MODEL_PATH)")
    parser.add_argument("--debug", action="store_true", help="show debug logs (model loading, all class probabilities)")
    args = parser.parse_args()
    # Logs go to stderr and stay hidden unless --debug, so user output stays clean.
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        classifier = EmotionClassifier(args.model)
    except FileNotFoundError:
        raise SystemExit(f"Model not found at {args.model}. Train it first: python src/train_model.py")
    run(classifier)
