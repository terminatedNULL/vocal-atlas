import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Configure before the package reads settings.
os.environ.setdefault("VA_DATABASE_URL", "postgresql+psycopg://postgres@localhost:5432/vocal_atlas_test")
os.environ["VA_SYNC_JOBS"] = "1"
_DATA = Path(tempfile.mkdtemp(prefix="va_test_data_"))
os.environ["VA_DATA_DIR"] = str(_DATA)

# Synthetic videos are cached between runs (rendering an hour of video takes a minute).
CACHE = Path(os.environ.get("VA_TEST_CACHE", "/tmp/va_test_cache"))
# Acceptance criterion for phase 1: 10 videos totalling one hour. Smaller for quick runs.
N_VIDEOS = int(os.environ.get("VA_TEST_VIDEOS", "10"))
MINUTES = float(os.environ.get("VA_TEST_MINUTES", "6"))


@pytest.fixture(scope="session", autouse=True)
def _db():
    from vocal_atlas import jobs
    from vocal_atlas.db import init_db

    init_db(drop=True)
    jobs.execute.raise_in_sync = True
    yield
    shutil.rmtree(_DATA, ignore_errors=True)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from vocal_atlas.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def dataset():
    from vocal_atlas.synth import make_dataset

    return make_dataset(CACHE, N_VIDEOS, MINUTES * 60, seed=11)


@pytest.fixture(scope="session")
def extra_batch():
    from vocal_atlas.synth import make_dataset

    return make_dataset(CACHE / "extra", 2, 120, seed=12)
