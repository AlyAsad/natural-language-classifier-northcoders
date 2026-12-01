import pandas as pd

import ingest


def fake_load(calls):
    def _load(name, config, revision=None, force=False):
        calls.append(force)
        return pd.DataFrame({"text": ["Hi ", "hi"], "label": [1, 1]}), ["sadness", "joy"]

    return _load


def test_run_downloads_cleans_and_saves(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "load_raw", fake_load(calls))
    path = ingest.run(tmp_path)
    assert path == tmp_path / "cleaned_dataset.csv"
    assert pd.read_csv(path).to_dict("records") == [{"text": "hi", "label": 1, "label_name": "joy"}]
    assert not list(tmp_path.glob("*.tmp"))


def test_run_skips_existing_unless_forced(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "load_raw", fake_load(calls))
    ingest.run(tmp_path)
    ingest.run(tmp_path)
    assert calls == [False]
    ingest.run(tmp_path, force=True)
    assert calls == [False, True]


def test_handler_uses_output_dir_env(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "load_raw", fake_load([]))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    result = ingest.handler({}, None)
    assert result == {"statusCode": 200, "output": str(tmp_path / "cleaned_dataset.csv")}
