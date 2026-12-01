import pandas as pd

from clean import clean, clean_text, standardise_columns

LABELS = ["sadness", "joy"]


def test_standardise_columns():
    df = pd.DataFrame(columns=[" Text ", "Label Name"])
    assert list(standardise_columns(df).columns) == ["text", "label_name"]


def test_clean_text():
    s = pd.Series(["  Hello   World ", "OK\n\tthen"])
    assert clean_text(s).tolist() == ["hello world", "ok then"]


def test_clean_drops_bad_rows_and_adds_label_name():
    raw = pd.DataFrame(
        {
            "Text": ["I feel  sad", "i feel sad", "  ", None, "yay", "unknown label"],
            "Label": [0, 0, 1, 1, 1, 7],
        }
    )
    out = clean(raw, LABELS)
    assert out.to_dict("records") == [
        {"text": "i feel sad", "label": 0, "label_name": "sadness"},
        {"text": "yay", "label": 1, "label_name": "joy"},
    ]


def test_clean_does_not_mutate_input():
    raw = pd.DataFrame({"text": [" A "], "label": [0]})
    clean(raw, LABELS)
    assert raw["text"].tolist() == [" A "]
