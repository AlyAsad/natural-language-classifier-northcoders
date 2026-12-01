"""Cleaning functions for the raw dataset. Pure pandas, no I/O, so they are easy to test."""

import pandas as pd


def standardise_columns(df):
    """Lowercase column names and replace spaces with underscores."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    return df


def clean_text(text):
    """Lowercase, trim and collapse repeated whitespace in a text Series."""
    return text.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def clean(df, label_names):
    """Return a cleaned copy: tidy columns and text, drop empty/invalid/duplicate rows, add label_name."""
    df = standardise_columns(df)
    df = df.dropna(subset=["text", "label"])
    df["text"] = clean_text(df["text"].astype(str))
    df = df[df["text"] != ""]
    df["label_name"] = df["label"].map(dict(enumerate(label_names)))
    df = df.dropna(subset=["label_name"])  # labels outside the known classes
    df["label"] = df["label"].astype(int)
    return df.drop_duplicates().reset_index(drop=True)
