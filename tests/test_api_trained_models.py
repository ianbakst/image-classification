"""Tests for the /trained-model router (quantivly/api/routers/trained_models.py)."""

import io
from uuid import uuid4

import numpy as np
import pytest
import torch
from PIL import Image

from quantivly.core.networks.cnn import CNN
from quantivly.models.trained_model import TrainedModel


def _make_cnn_weights(in_channels: int = 3, num_classes: int = 3) -> bytes:
    """Return serialised state-dict bytes for a randomly initialised CNN."""
    model = CNN(in_channels=in_channels, num_classes=num_classes)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def _make_png_bytes(mode: str = "RGB", size: tuple = (28, 28)) -> bytes:
    """Return PNG image bytes."""
    img = Image.new(mode, size, color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestListTrainedModels:
    async def test_empty(self, client):
        response = await client.get("/trained-model/")
        assert response.status_code == 200
        assert response.json() == []

    async def test_with_data(self, client, sample_trained_model):
        response = await client.get("/trained-model/")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["architecture"] == "CNN"


class TestGetTrainedModel:
    async def test_found(self, client, sample_trained_model):
        response = await client.get(f"/trained-model/{sample_trained_model.id}")
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == str(sample_trained_model.id)
        assert body["architecture"] == "CNN"
        assert body["accuracy"] == pytest.approx(0.95)

    async def test_not_found(self, client):
        response = await client.get(f"/trained-model/{uuid4()}")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    async def test_invalid_uuid(self, client):
        response = await client.get("/trained-model/not-a-uuid")
        assert response.status_code == 422


class TestRunInference:
    async def test_model_not_found(self, client):
        img_bytes = _make_png_bytes()
        response = await client.post(
            f"/trained-model/{uuid4()}/inference",
            files={"image": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 404

    async def test_no_weights(self, client, db, sample_dataset):
        # Create a trained model WITHOUT an s3_key
        tm = TrainedModel(
            architecture="CNN",
            dataset_id=sample_dataset.id,
            s3_key=None,
            accuracy=0.9,
            f1=0.89,
            auc=0.95,
            confusion_matrix=[[10, 1], [2, 9]],
            training_params={},
        )
        db.add(tm)
        await db.flush()

        img_bytes = _make_png_bytes()
        response = await client.post(
            f"/trained-model/{tm.id}/inference",
            files={"image": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 422
        assert "weights" in response.json()["detail"].lower()

    async def test_dataset_not_found(self, client, db):
        # Trained model referencing a non-existent dataset
        tm = TrainedModel(
            architecture="CNN",
            dataset_id=None,
            s3_key="models/CNN.pth",
            accuracy=0.9,
            f1=0.89,
            auc=0.95,
            confusion_matrix=[[10, 1], [2, 9]],
            training_params={},
        )
        db.add(tm)
        await db.flush()

        # Point dataset_id to a UUID that doesn't exist
        tm.dataset_id = uuid4()
        await db.flush()

        img_bytes = _make_png_bytes()
        response = await client.post(
            f"/trained-model/{tm.id}/inference",
            files={"image": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 404

    async def test_success_rgb(self, client, mock_s3, sample_trained_model, sample_dataset):
        # sample_trained_model uses CNN with n_channels=3 (RGB), num_classes=3
        weights_bytes = _make_cnn_weights(in_channels=3, num_classes=3)
        mock_s3.load_file.return_value = weights_bytes

        img_bytes = _make_png_bytes(mode="RGB")
        response = await client.post(
            f"/trained-model/{sample_trained_model.id}/inference",
            files={"image": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert "predicted_class" in body
        assert "probabilities" in body
        assert body["predicted_class"] in {0, 1, 2}
        probs = body["probabilities"]
        assert len(probs) == 3
        total = sum(probs.values())
        assert total == pytest.approx(1.0, abs=1e-5)

    async def test_success_grayscale(self, client, mock_s3, db, sample_dataset_no_s3):
        # Patch the dataset to have s3_key so we can reference it
        sample_dataset_no_s3.s3_key = "datasets/chest.npz"
        await db.flush()

        weights_bytes = _make_cnn_weights(in_channels=1, num_classes=2)
        mock_s3.load_file.return_value = weights_bytes

        tm = TrainedModel(
            architecture="CNN",
            dataset_id=sample_dataset_no_s3.id,
            s3_key="models/CNN.pth",
            accuracy=0.8,
            f1=0.79,
            auc=0.85,
            confusion_matrix=[[50, 10], [5, 60]],
            training_params={},
        )
        db.add(tm)
        await db.flush()

        img_bytes = _make_png_bytes(mode="L")
        response = await client.post(
            f"/trained-model/{tm.id}/inference",
            files={"image": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_class"] in {0, 1}
        assert len(body["probabilities"]) == 2
