import os
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from fraud_cba.api.main import create_app
from fraud_cba.data.features import load_features
from fraud_cba.data.load import Expected, load_files
from fraud_cba.db import make_engine
from tests.conftest import World

BACKEND = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if not url.rsplit("/", 1)[-1].endswith("_test"):
        pytest.fail("these tests drop every table, so the database name must end in _test")
    return url


@pytest.fixture(scope="session")
def alembic_config(database_url: str) -> Config:
    config = Config(BACKEND / "alembic.ini")
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


@pytest.fixture
def engine(database_url: str, alembic_config: Config) -> Iterator[Engine]:
    """An empty database at the latest migration."""
    engine = make_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
    command.upgrade(alembic_config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def files(world: World, tmp_path: Path) -> list[Path]:
    half = world.table.num_rows // 2
    paths = [tmp_path / "part-00.parquet", tmp_path / "part-01.parquet"]
    pq.write_table(world.table.slice(0, half), paths[0])
    pq.write_table(world.table.slice(half), paths[1])
    return paths


@pytest.fixture
def expected(world: World) -> Expected:
    labels = world.labels
    names = ("train", "validation", "test")
    return Expected(
        {n: len(labels.rows(n)) for n in names}, {n: int(labels.fraud[labels.rows(n)].sum()) for n in names}
    )


@pytest.fixture
def transactions_only(engine: Engine, files: list[Path], expected: Expected) -> Engine:
    """The dataset loaded as V1 loaded it, with no engineered features."""
    assert load_files(engine, files, expected)
    return engine


@pytest.fixture
def loaded(transactions_only: Engine, files: list[Path]) -> Engine:
    """The dataset and its engineered features."""
    assert load_features(transactions_only, files)
    return transactions_only


@pytest.fixture
def client(loaded: Engine, world: World) -> Iterator[TestClient]:
    with TestClient(create_app(loaded, world.artifacts)) as client:
        yield client
