import pickle

import pandas as pd

import train_model


def test_run_trains_evaluates_and_saves(tmp_path):
    rows = [("i feel so happy today", 1, "joy"), ("i am sad and lonely", 0, "sadness")] * 20
    data = tmp_path / "data.csv"
    pd.DataFrame(rows, columns=["text", "label", "label_name"]).to_csv(data, index=False)
    model_path = tmp_path / "models" / "model.pkl"

    _, metrics = train_model.run(data, model_path)

    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert metrics["accuracy"] == 1.0
    with open(model_path, "rb") as f:
        loaded = pickle.load(f)
    assert list(loaded.predict(["so happy", "very sad"])) == [1, 0]
