"""Tests for the /dataset router (quantivly/api/routers/data.py)."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from quantivly.models.datasets import Dataset
from quantivly.models.workflows import WorkflowStatus


class TestAvailableDatasets:
    async def test_empty(self, client):
        response = await client.get("/dataset/")
        assert response.status_code == 200
        assert response.json() == []

    async def test_with_data(self, client, sample_dataset):
        response = await client.get("/dataset/")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["name"] == "pathmnist"

    async def test_returns_multiple(self, client, sample_dataset, sample_dataset_no_s3):
        response = await client.get("/dataset/")
        assert response.status_code == 200
        assert len(response.json()) == 2


class TestRemoteDatasets:
    async def test_returns_list(self, client):
        response = await client.get("/dataset/remote")
        assert response.status_code == 200
        names = response.json()
        assert isinstance(names, list)
        assert len(names) > 0
        assert "pathmnist" in names

    async def test_remote_dataset_info_known(self, client):
        response = await client.get("/dataset/remote/pathmnist")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "pathmnist"
        assert "n_channels" in data
        assert "label" in data

    async def test_remote_dataset_info_unknown(self, client):
        # Unknown names cause INFO.get() to return {}, leaving all required
        # DatasetBase fields unset. Pydantic raises an unhandled ValidationError
        # which propagates through the ASGI transport.
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            await client.get("/dataset/remote/doesnotexist")


class TestDatasetByID:
    async def test_found(self, client, sample_dataset):
        response = await client.get(f"/dataset/byID/{sample_dataset.id}")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == str(sample_dataset.id)
        assert data["name"] == "pathmnist"

    async def test_not_found(self, client):
        response = await client.get(f"/dataset/byID/{uuid4()}")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    async def test_invalid_uuid(self, client):
        response = await client.get("/dataset/byID/not-a-uuid")
        assert response.status_code == 422


class TestDownloadRemoteDataset:
    async def test_enqueues_job(self, client, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")

        mock_job = MagicMock()
        mock_job.job_id = "test-job-id"

        mock_redis = AsyncMock()
        mock_redis.enqueue_job = AsyncMock(return_value=mock_job)
        mock_redis.aclose = AsyncMock()

        with patch("quantivly.api.routers.data.create_pool", return_value=mock_redis):
            response = await client.post("/dataset/remote/pathmnist/download")

        assert response.status_code == 200
        body = response.json()
        assert "workflow_id" in body
        # Confirm it's a valid UUID string
        import uuid
        uuid.UUID(body["workflow_id"])

    async def test_job_none_still_returns_workflow(self, client, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")

        mock_redis = AsyncMock()
        mock_redis.enqueue_job = AsyncMock(return_value=None)
        mock_redis.aclose = AsyncMock()

        with patch("quantivly.api.routers.data.create_pool", return_value=mock_redis):
            response = await client.post("/dataset/remote/pathmnist/download")

        assert response.status_code == 200
        assert "workflow_id" in response.json()
