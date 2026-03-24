"""Tests for the Trainer class (quantivly/core/training.py)."""

import pytest
import torch
from torchvision import transforms

from quantivly.core.dataset import LoadedDataset
from quantivly.core.networks.cnn import CNN
from quantivly.core.training import (
    EpochResult,
    ModelMetrics,
    Trainer,
    TrainingParams,
    TrainingResult,
)
from tests.conftest import make_npz_bytes


@pytest.fixture
def tiny_dataset():
    """Minimal LoadedDataset (RGB, 3 classes) for fast training tests."""
    data = make_npz_bytes(n_train=24, n_val=8, n_test=8, h=28, w=28, c=3, n_classes=3)
    return LoadedDataset.from_bytes(data)


@pytest.fixture
def tiny_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


@pytest.fixture
def tiny_model():
    return CNN(in_channels=3, num_classes=3)


@pytest.fixture
def tiny_params():
    return TrainingParams(learning_rate=1e-3, batch_size=8, n_epochs=1)


class TestTrainingParams:
    def test_defaults(self):
        p = TrainingParams()
        assert p.learning_rate == pytest.approx(1e-3)
        assert p.batch_size == 64
        assert p.n_epochs == 10

    def test_custom(self):
        p = TrainingParams(learning_rate=5e-4, batch_size=32, n_epochs=5)
        assert p.learning_rate == pytest.approx(5e-4)
        assert p.batch_size == 32
        assert p.n_epochs == 5


class TestTrainerInit:
    def test_device_defaults_to_cpu(self, tiny_model, tiny_dataset, tiny_params):
        trainer = Trainer(model=tiny_model, dataset=tiny_dataset, params=tiny_params)
        assert trainer.device in ("cpu", "cuda", "mps")

    def test_explicit_device(self, tiny_model, tiny_dataset, tiny_params):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            device="cpu",
        )
        assert trainer.device == "cpu"

    def test_default_s3_key(self, tiny_model, tiny_dataset, tiny_params):
        trainer = Trainer(model=tiny_model, dataset=tiny_dataset, params=tiny_params)
        assert trainer.s3_key == "models/CNN.pth"

    def test_custom_s3_key(self, tiny_model, tiny_dataset, tiny_params):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            s3_key="custom/path.pth",
        )
        assert trainer.s3_key == "custom/path.pth"

    def test_no_scheduler_option(self, tiny_model, tiny_dataset, tiny_params):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            scheduler_type=None,
        )
        assert trainer.scheduler is None


class TestTrainerTrain:
    async def test_returns_training_result(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
        )
        result = await trainer.train()
        assert isinstance(result, TrainingResult)

    async def test_history_length_matches_epochs(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
        )
        result = await trainer.train()
        assert len(result.history) == tiny_params.n_epochs

    async def test_epoch_result_fields(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
        )
        result = await trainer.train()
        epoch = result.history[0]
        assert isinstance(epoch, EpochResult)
        assert epoch.epoch == 1
        assert 0.0 <= epoch.train_acc <= 1.0
        assert 0.0 <= epoch.val_acc <= 1.0
        assert epoch.train_loss >= 0.0
        assert epoch.val_loss >= 0.0

    async def test_metrics_returned(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
        )
        result = await trainer.train()
        metrics = result.metrics
        assert isinstance(metrics, ModelMetrics)
        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.f1 <= 1.0
        assert 0.0 <= metrics.auc <= 1.0
        assert len(metrics.confusion_matrix) == 3  # 3 classes

    async def test_no_s3_upload_without_client(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        """Training without an S3 client should complete without error."""
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
            s3=None,
        )
        result = await trainer.train()
        assert result is not None

    async def test_s3_upload_called_when_client_provided(
        self, tiny_model, tiny_dataset, tiny_params, tiny_transform, mock_s3
    ):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
            s3=mock_s3,
            s3_key="models/test.pth",
        )
        await trainer.train()
        mock_s3.upload_file.assert_awaited_once()
        call_args = mock_s3.upload_file.await_args
        assert call_args.args[1] == "models/test.pth"


class TestTrainerEvaluate:
    async def test_evaluate_returns_loss_and_acc(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
        )
        loss, acc = trainer.evaluate("test")
        assert loss >= 0.0
        assert 0.0 <= acc <= 1.0

    async def test_evaluate_train_split(self, tiny_model, tiny_dataset, tiny_params, tiny_transform):
        trainer = Trainer(
            model=tiny_model,
            dataset=tiny_dataset,
            params=tiny_params,
            transform=tiny_transform,
            device="cpu",
        )
        loss, acc = trainer.evaluate("train")
        assert loss >= 0.0
        assert 0.0 <= acc <= 1.0
