"""Tests for experiment configuration and evaluation collation.
"""
import importlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError


@pytest.fixture(scope="module")
def mod():
    return importlib.import_module("clic.log")


@pytest.fixture
def config(mod, tmp_path):
    return mod.Config(dataset=tmp_path / "dataset", num=10, comps=[3, 2])


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("length", [0, 1, 8, 32])
def test_random_string_length_and_charset(mod, length):
    value = mod.random_string(length)
    assert len(value) == length
    assert re.fullmatch(r"[A-Za-z0-9]*", value)


def test_random_string_negative_length_returns_empty(mod):
    assert mod.random_string(-1) == ""


def test_random_string_generates_different_values(mod):
    assert len({mod.random_string(20) for _ in range(10)}) > 1


def test_config_defaults(mod):
    conf = mod.Config()
    assert conf.num == 1000
    assert conf.comps == [3, 2]
    assert conf.model == "UMAP"
    assert conf.gpu is False


@pytest.mark.parametrize("kwargs", [
    {"num": 0}, {"num": -1}, {"downscale": 0},
    {"pixel_size": -0.1}, {"lines": 0},
    {"nearest_neighbours": 0}, {"comps": [3, 0]},
    {"min_distance": 0}, {"clusters": -2},
])
def test_config_rejects_nonpositive_fields(mod, kwargs):
    with pytest.raises(ValidationError):
        mod.Config(**kwargs)


def test_store_config_creates_json_and_serializes_fields(mod, config, workdir):
    mod.store_config(config, "exp01")
    saved = json.loads((workdir / "Configs" / "exp01.json").read_text())
    assert saved["dataset"] == str(config.dataset)
    assert saved["comps"] == "3,2"
    assert saved["num"] == 10


def test_store_config_overwrites_existing_file(mod, config, workdir):
    mod.store_config(config, "exp01")
    mod.store_config(config.model_copy(update={"num": 20}), "exp01")
    saved = json.loads((workdir / "Configs" / "exp01.json").read_text())
    assert saved["num"] == 20


def test_load_config_roundtrip(mod, config, workdir):
    mod.store_config(config, "exp01")
    loaded = mod.load_config(workdir / "Configs" / "exp01.json")
    assert loaded == config


@pytest.mark.parametrize("comps,expected", [
    ("3,2", [3, 2]), (3, [3]), ([3, 2], [3, 2]),
])
def test_load_config_comps_formats(mod, workdir, comps, expected):
    path = workdir / "test.json"
    path.write_text(json.dumps({"dataset": "dataset", "comps": comps}))
    assert mod.load_config(path).comps == expected


def test_load_config_rejects_empty_dataset(mod, workdir):
    path = workdir / "empty.json"
    path.write_text(json.dumps({"dataset": "", "comps": "3,2"}))
    print("HELLO")
    with pytest.raises(ValueError, match="dataset path not provided"):
        mod.load_config(path)


def test_load_config_wraps_pydantic_validation_error(mod, workdir):
    path = workdir / "invalid.json"
    path.write_text(json.dumps({"dataset": "dataset", "num": -1, "comps": "3,2"}))
    with pytest.raises(ImportError, match="config_file is invalid"):
        print(mod.load_config(path))
        


def test_load_config_missing_file(mod, workdir):
    with pytest.raises(FileNotFoundError):
        mod.load_config(workdir / "missing.json")


def test_pop_features(mod, config):
    rows = []
    features, result = mod.pop_features(config, 0.85, rows, "exp01")
    assert result is rows
    assert features == list(config.model_dump().keys())
    assert rows[0][0] == "exp01"
    assert rows[0][-1] == pytest.approx(0.85)
    assert len(rows[0]) == len(features) + 2


def test_pop_features_appends_without_replacing_rows(mod, config):
    rows = [["previous"]]
    mod.pop_features(config, 0.5, rows, "exp02")
    assert rows[0] == ["previous"]
    assert rows[1][0] == "exp02"


def test_store_images_saves_previews(mod, workdir):
    (workdir / "exp01").mkdir()
    images = np.arange(2 * 8 * 8).reshape(2, 8, 8)
    sinos = np.ones((2, 5, 8))
    mod.store_images(images, sinos, "exp01")
    for filename in ("sample_image.png", "sample_sino.png"):
        path = workdir / "exp01" / filename
        assert path.is_file()
        assert path.stat().st_size > 0


def test_collate_configs_writes_csv(mod, config, workdir):
    mod.store_config(config, "exp01", config_path = workdir)
    mod.store_config(config.model_copy(update={"num": 20}), "exp02", 
                     config_path = workdir)
    mod.collate_configs(workdir)
    df = pd.read_csv(workdir / f"{workdir.name}_config_log.csv")
    assert set(df["exp_id"]) == {"exp01", "exp02"}
    assert df.set_index("exp_id").loc["exp02", "num"] == 20
    assert "dataset" in df.columns


def test_collate_scores_skips_missing_scores(mod, config, workdir, monkeypatch):
    mod.store_config(config, "exp01")
    mod.store_config(config, "exp02")
    monkeypatch.setattr(mod, "score_clustering", lambda exp_id: {"exp01": 0.9, "exp02": None}[exp_id])
    mod.collate_scores()
    df = pd.read_csv(workdir / f"{workdir.name}_cs.csv")
    assert df["exp_id"].tolist() == ["exp01"]
    assert df["accuracy"].tolist() == pytest.approx([0.9])
