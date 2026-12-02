# Natural Language Classifier


# Setup
Note: Should have Python and pip installed.

1. Setup virtual environment: `python -m venv .venv`
2. Activate the venv: `source .venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`

# Ingesting the data

`src/ingest.py` downloads the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset (`unsplit` config),
cleans it and saves it to `data/cleaned_dataset.csv`.

```bash
python src/ingest.py          # download + clean + save (skips if the output already exists)
python src/ingest.py --force  # re-download from the source and rebuild the output
```

Downloads are cached by Hugging Face (`~/.cache/huggingface`), so re-runs don't download again unless `--force` is used.

## Output

| column       | description                                           |
|--------------|-------------------------------------------------------|
| `text`       | lowercased, trimmed text with whitespace collapsed    |
| `label`      | class id (0-5)                                        |
| `label_name` | sadness, joy, love, anger, fear, surprise             |

Cleaning (`src/clean.py`) standardises column names, drops empty/null rows, rows with unknown labels and exact duplicates.
Note: some texts still appear more than once with *different* labels; these are kept.

## Configuration (environment variables)

| variable           | default                    | purpose                                    |
|--------------------|----------------------------|--------------------------------------------|
| `DATASET_NAME`     | `dair-ai/emotion`          | Hugging Face dataset to download           |
| `DATASET_CONFIG`   | `unsplit`                  | dataset config                             |
| `DATASET_REVISION` | latest                     | pin a commit/tag of the dataset            |
| `OUTPUT_DIR`       | `data/` (`/tmp/data` in Lambda) | where the CSV is written              |
| `OUTPUT_FILE`      | `cleaned_dataset.csv`      | output file name                           |

## Running as an AWS Lambda

Set the handler to `ingest.handler` (package the contents of `src/` at the zip root).
Pass `{"force": true}` in the event to rebuild. Lambda can only write to `/tmp`, so also set `HF_HOME=/tmp/hf`.

# Training the model

`src/train_model.py` loads the cleaned CSV, makes a stratified 80/20 train/validation split, trains a
TF-IDF (unigrams + bigrams) + Logistic Regression pipeline (balanced class weights) and saves it with pickle
to `models/trained_model.pkl`. Accuracy, macro precision/recall/F1, a classification report and a confusion
matrix are logged.

```bash
python src/train_model.py                                         # local data/cleaned_dataset.csv
python src/train_model.py --data s3://my-bucket/cleaned_dataset.csv  # read from S3 (uses your AWS credentials)
python src/train_model.py --model-out models/other.pkl            # custom output path
```

`--data` / `--model-out` can also be set with the `DATA_PATH` / `MODEL_PATH` environment variables.

## Model choice

Compared on the same validation split (TF-IDF features):

| model                                   | accuracy | macro F1 |
|-----------------------------------------|----------|----------|
| Complement Naive Bayes                  | 0.884    | 0.834    |
| Linear SVM                              | 0.881    | 0.824    |
| Logistic Regression                     | 0.889    | 0.838    |
| Logistic Regression (balanced weights) | **0.900** | **0.863** |

Balanced logistic regression is used: it does best on the rare classes (`love`, `surprise`). Training takes ~2 minutes on a laptop.

Words with the highest learned weight per emotion (from `coef_` of the trained model):

| emotion  | top words                                                   |
|----------|-------------------------------------------------------------|
| sadness  | aching, dull, disturbed, troubled, messy, abused            |
| joy      | feel, innocent, sincere, resolved, acceptable, pleasant     |
| love     | tender, gentle, sympathetic, naughty, lovely, delicate      |
| anger    | dangerous, rude, greedy, violent, rushed, distracted        |
| fear     | shaken, paranoid, vulnerable, terrified, hesitant, shaky    |
| surprise | impressed, curious, shocked, surprised, amazed, funny       |

## Using the saved model

The pickle holds the whole pipeline, so it takes raw text:

```python
import pickle

with open("models/trained_model.pkl", "rb") as f:
    model = pickle.load(f)

labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]
print(labels[model.predict(["i feel really happy today"])[0]])
```

Lowercase input first to match the training data (see `clean_text` in `src/clean.py`).

# Command-line interface

Train the model first, then:

```bash
python src/simple_interface.py                   # uses models/trained_model.pkl
python src/simple_interface.py --model other.pkl # or set MODEL_PATH
python src/simple_interface.py --debug           # also log all class probabilities
```

```
> Enter a sentence to classify: why would you lie to me, that makes me furious
[Result] Anger (95% confident)
```

Type `exit` (or `quit`, `q`, Ctrl+D) to stop. Input is cleaned the same way as the training data.

The interface uses `EmotionClassifier` from `src/emotion_classifier.py`, which can be used on its own:

```python
from emotion_classifier import EmotionClassifier

classifier = EmotionClassifier("models/trained_model.pkl")
emotion, confidence = classifier.classify("I am scared of the exam tomorrow")  # ("fear", 0.99)
```

The model was trained on short "i feel ..." style sentences, so it is less reliable on other phrasing
(low confidence scores are a sign of this).

## Tests

```bash
pytest
```
