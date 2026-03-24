"""Tests for the /model router (quantivly/api/routers/model.py)."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from quantivly.core.networks import AVAILABLE_ARCHITECTURES


ARCH_NAMES = {cls.__name__ for cls in AVAILABLE_ARCHITECTURES}


class TestListArchitectures:
    async def test_returns_all_architectures(self, client):
        response = await client.get("/model/")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        returned_names = {item["name"] for item in data}
        assert returned_names == ARCH_NAMES

    async def test_each_item_has_parameters(self, client):
        response = await client.get("/model/")
        assert response.status_code == 200
        for item in response.json():
            assert "name" in item
            assert "parameters" in item
            assert isinstance(item["parameters"], list)


class TestGetArchitecture:
    async def test_found_cnn(self, client):
        response = await client.get("/model/CNN")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "CNN"
        param_names = [p["name"] for p in data["parameters"]]
        assert "in_channels" in param_names
        assert "num_classes" in param_names

    async def test_found_simple_cnn(self, client):
        response = await client.get("/model/SimpleCNN")
        assert response.status_code == 200
        assert response.json()["name"] == "SimpleCNN"

    async def test_not_found(self, client):
        response = await client.get("/model/NoSuchArch")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    async def test_parameter_has_required_flag(self, client):
        response = await client.get("/model/CNN")
        assert response.status_code == 200
        params = {p["name"]: p for p in response.json()["parameters"]}
        assert params["in_channels"]["required"] is True
        assert params["num_classes"]["required"] is True
        assert params["dropout"]["required"] is False


class TestTrainModel:
    def _train_payload(self, dataset_id):
        return {
            "dataset_id": str(dataset_id),
            "learning_rate": 1e-3,
            "batch_size": 32,
            "n_epochs": 2,
        }

    async def test_arch_not_found(self, client, sample_dataset):
        response = await client.post(
            "/model/NoSuchArch/train",
            json=self._train_payload(sample_dataset.id),
        )
        assert response.status_code == 404

    async def test_dataset_not_found(self, client):
        response = await client.post(
            "/model/CNN/train",
            json=self._train_payload(uuid4()),
        )
        assert response.status_code == 404

    async def test_dataset_not_downloaded(self, client, sample_dataset_no_s3):
        response = await client.post(
            "/model/CNN/train",
            json=self._train_payload(sample_dataset_no_s3.id),
        )
        assert response.status_code == 422
        assert "not been downloaded" in response.json()["detail"]

    async def test_success_enqueues_job(self, client, sample_dataset, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")

        mock_job = MagicMock()
        mock_job.job_id = "train-job-id"
        mock_redis = AsyncMock()
        mock_redis.enqueue_job = AsyncMock(return_value=mock_job)
        mock_redis.aclose = AsyncMock()

        with patch("quantivly.api.routers.model.create_pool", return_value=mock_redis):
            response = await client.post(
                "/model/CNN/train",
                json=self._train_payload(sample_dataset.id),
            )

        assert response.status_code == 200
        body = response.json()
        assert "workflow_id" in body
        import uuid
        uuid.UUID(body["workflow_id"])

    async def test_success_job_none(self, client, sample_dataset, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")

        mock_redis = AsyncMock()
        mock_redis.enqueue_job = AsyncMock(return_value=None)
        mock_redis.aclose = AsyncMock()

        with patch("quantivly.api.routers.model.create_pool", return_value=mock_redis):
            response = await client.post(
                "/model/CNN/train",
                json=self._train_payload(sample_dataset.id),
            )

        assert response.status_code == 200
        assert "workflow_id" in response.json()
