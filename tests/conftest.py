from pathlib import Path

import pytest

from rag.config import Settings
from rag.container import build_components
from rag.ingestion.connectors import FilesystemConnector
from rag.models import Principal

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture
def settings(tmp_path):
    return Settings(db_path=str(tmp_path / "rag.db"), jwt_secret="test-secret-" + "x" * 32,
                    embedding_provider="hash", llm_provider="extractive", _env_file=None)


@pytest.fixture
def components(settings):
    c = build_components(settings)
    c.ingestor.sync(FilesystemConnector(SAMPLE, source_name="fs"))
    return c


@pytest.fixture
def alice():
    return Principal("alice", frozenset({"commercial"}))


@pytest.fixture
def carla_rh():
    return Principal("carla", frozenset({"rh"}))
