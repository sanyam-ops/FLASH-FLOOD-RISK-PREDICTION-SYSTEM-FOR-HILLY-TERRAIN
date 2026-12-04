import json
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import config  # noqa: E402


@pytest.fixture(scope="session")
def metadata():
    return json.loads(config.METADATA_FILE.read_text())


@pytest.fixture(scope="session")
def example(metadata):
    return dict(metadata["examples"]["flashy"]["values"])


@pytest.fixture()
def app(tmp_path):
    from app import create_app
    return create_app(db_path=tmp_path / "test.db", testing=True)


@pytest.fixture()
def client(app):
    return app.test_client()
