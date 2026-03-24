"""Shared pytest fixtures for the quantivly test suite.

Run tests with:
    uv run pytest

Required dev dependencies (add with `uv add --dev`):
    pytest, pytest-asyncio, httpx, aiosqlite, pytest-mock
"""

import io

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from unittest.mock import AsyncMock

# Import all ORM models so SQLModel.metadata is aware of their tables.
from quantivly.models.datasets import Dataset  # noqa: F401
from quantivly.models.trained_model import TrainedModel  # noqa: F401
from quantivly.models.workflows import Workflow, WorkflowStatus  # noqa: F401
from quantivly.api import app
from quantivly.clients.db import db_session
from quantivly.clients.s3 import AsyncS3Client, s3_client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_npz_bytes(
    n_train: int = 20,
    n_val: int = 5,
    n_test: int = 5,
    h: int = 28,
    w: int = 28,
    c: int = 3,
    n_classes: int = 3,
) -> bytes:
    """Return raw bytes of a tiny synthetic MedMNIST-format npz file."""
    rng = np.random.default_rng(42)
    img_shape = (h, w) if c == 1 else (h, w, c)
    arrays: dict[str, np.ndarray] = {}
    for split, n in [("train", n_train), ("val", n_val), ("test", n_test)]:
        arrays[f"{split}_images"] = rng.integers(0, 255, (n, *img_shape), dtype=np.uint8)
        arrays[f"{split}_labels"] = rng.integers(0, n_classes, (n, 1), dtype=np.int64)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def engine():
    """Fresh in-memory SQLite engine per test with all tables created."""
    eng = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    async with eng.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest_asyncio.fixture
async def db(engine):
    """Open async session with an active transaction (rolled back on close)."""
    async with AsyncSession(engine, expire_on_commit=False) as session:
        async with session.begin():
            yield session


# ---------------------------------------------------------------------------
# S3 mock fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_s3() -> AsyncMock:
    """AsyncMock with the same spec as AsyncS3Client."""
    return AsyncMock(spec=AsyncS3Client)


# ---------------------------------------------------------------------------
# HTTP client fixture
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def client(db, mock_s3):
    """httpx AsyncClient wired to the FastAPI app with DB and S3 overrides."""

    async def _db_override():
        # Yield the fixture's session so test data is visible to the endpoint.
        yield db

    app.dependency_overrides[db_session] = _db_override
    app.dependency_overrides[s3_client] = lambda: mock_s3

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Sample-data fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def sample_dataset(db) -> Dataset:
    """A Dataset row with a populated s3_key (already downloaded)."""
    dataset = Dataset(
        name="pathmnist",
        python_class="PathMNIST",
        description="Colon Pathology",
        url="http://example.com/path.npz",
        MD5="abc123",
        url_64="http://example.com/path_64.npz",
        MD5_64="def456",
        url_128="http://example.com/path_128.npz",
        MD5_128="ghi789",
        url_224="http://example.com/path_224.npz",
        MD5_224="jkl012",
        task="multi-class",
        label={"0": "adipose", "1": "background", "2": "debris"},
        n_channels=3,
        n_samples={"train": 89996, "val": 10004, "test": 7180},
        license="CC BY 4.0",
        s3_key="datasets/pathmnist.npz",
    )
    db.add(dataset)
    await db.flush()
    return dataset


@pytest_asyncio.fixture
async def sample_dataset_no_s3(db) -> Dataset:
    """A Dataset row without an s3_key (not yet downloaded)."""
    dataset = Dataset(
        name="chestmnist",
        python_class="ChestMNIST",
        description="Chest X-Ray",
        url="http://example.com/chest.npz",
        MD5="xxx",
        url_64="http://example.com/chest_64.npz",
        MD5_64="xxx",
        url_128="http://example.com/chest_128.npz",
        MD5_128="xxx",
        url_224="http://example.com/chest_224.npz",
        MD5_224="xxx",
        task="multi-label",
        label={"0": "normal", "1": "effusion"},
        n_channels=1,
        n_samples={"train": 78468, "val": 11219, "test": 22433},
        license="CC BY 4.0",
        s3_key=None,
    )
    db.add(dataset)
    await db.flush()
    return dataset


@pytest_asyncio.fixture
async def sample_workflow(db) -> Workflow:
    """A PENDING Workflow row."""
    workflow = Workflow(task="download_dataset", dataset_name="pathmnist")
    db.add(workflow)
    await db.flush()
    return workflow


@pytest_asyncio.fixture
async def sample_trained_model(db, sample_dataset) -> TrainedModel:
    """A TrainedModel row with weights saved to s3_key."""
    trained_model = TrainedModel(
        architecture="CNN",
        dataset_id=sample_dataset.id,
        s3_key="models/CNN.pth",
        accuracy=0.95,
        f1=0.94,
        auc=0.99,
        confusion_matrix=[[100, 5, 2], [3, 90, 4], [1, 2, 110]],
        training_params={"learning_rate": 0.001, "batch_size": 64, "n_epochs": 10},
    )
    db.add(trained_model)
    await db.flush()
    return trained_model
