import pandas as pd
import pytest

import simple_interface
import train_model
from emotion_classifier import EmotionClassifier


@pytest.fixture(scope="module")
def classifier(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("model")
    rows = [("i feel so happy today", 1, "joy"), ("i am sad and lonely", 0, "sadness")] * 20
    data = tmp / "data.csv"
    pd.DataFrame(rows, columns=["text", "label", "label_name"]).to_csv(data, index=False)
    train_model.run(data, tmp / "model.pkl")
    return EmotionClassifier(tmp / "model.pkl")


def test_classify_returns_label_and_confidence(classifier):
    emotion, confidence = classifier.classify("  I feel SO   happy  ")
    assert emotion == "joy"
    assert 0.5 < confidence <= 1
    assert classifier.classify("very sad")[0] == "sadness"


def test_classify_rejects_empty_text(classifier):
    with pytest.raises(ValueError):
        classifier.classify("   ")


def test_interface_loops_until_exit(classifier, monkeypatch, capsys):
    inputs = iter(["so happy", "", "sad", "EXIT", "never reached"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    simple_interface.run(classifier)
    out = capsys.readouterr().out
    assert "[Result] Joy" in out
    assert "Please enter some text." in out
    assert "[Result] Sadness" in out
    assert out.strip().endswith("Goodbye!")
