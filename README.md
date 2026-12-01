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

## Tests

```bash
pytest
```
