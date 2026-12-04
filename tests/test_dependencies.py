"""Dependency verification: every package in requirements.txt imports."""
import importlib

import pytest

MODULES = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "seaborn", "shap", "flask", "joblib", "openpyxl"]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


def test_trained_artifacts_exist():
    import config
    for p in [config.METADATA_FILE, config.METRICS_FILE, config.DATA_SUMMARY_FILE, config.CLEAN_DATA_FILE,
              config.TRAIN_FILE, config.TEST_FILE, *config.MODEL_FILES.values()]:
        assert p.exists(), f"missing {p} - run python train.py"
