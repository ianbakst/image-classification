import logging
from dataclasses import dataclass
from io import BytesIO
from typing import Callable, Literal
from uuid import UUID

import numpy as np
import torch
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sqlalchemy.ext.asyncio import AsyncSession
from torch import no_grad
from torch.nn import CrossEntropyLoss, Module
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader

from quantivly.clients.s3 import AsyncS3Client
from quantivly.core.dataset import LoadedDataset
from quantivly.models.trained_model import TrainedModel


logger = logging.getLogger(__name__)


class TrainingParams(BaseModel):
    learning_rate: float = 1e-3
    batch_size: int = 64
    n_epochs: int = 10


@dataclass
class EpochResult:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


@dataclass
class ModelMetrics:
    accuracy: float
    f1: float
    auc: float
    confusion_matrix: list[list[int]]


@dataclass
class TrainingResult:
    history: list[EpochResult]
    metrics: ModelMetrics


class Trainer:
    def __init__(
        self,
        model: Module,
        dataset: LoadedDataset,
        params: TrainingParams,
        transform: Callable | None = None,
        criterion: Module | None = None,
        optimizer_type: type[Optimizer] = Adam,
        optimizer_kwargs: dict | None = None,
        scheduler_type: type[LRScheduler] | None = CosineAnnealingLR,
        scheduler_kwargs: dict | None = None,
        device: str | None = None,
        s3: AsyncS3Client | None = None,
        s3_key: str | None = None,
        db: AsyncSession | None = None,
        dataset_id: UUID | None = None,
    ):
        self.params = params or TrainingParams()
        self.dataset = dataset
        self.transform = transform
        self.criterion = criterion or CrossEntropyLoss()

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.model = model.to(self.device)

        self.optimizer = optimizer_type(
            self.model.parameters(),
            **{"lr": params.learning_rate, **(optimizer_kwargs or {})},
        )

        # CosineAnnealingLR requires T_max — default to n_epochs
        _sched_kwargs = dict(scheduler_kwargs or {})
        if scheduler_type is CosineAnnealingLR and "T_max" not in _sched_kwargs:
            _sched_kwargs["T_max"] = params.n_epochs
        self.scheduler = scheduler_type(self.optimizer, **_sched_kwargs) if scheduler_type else None
        self.s3 = s3
        self.s3_key = s3_key or f"models/{type(model).__name__}.pth"
        self.db = db
        self.dataset_id = dataset_id
        logger.info(
            "Trainer initialised — model=%s  device=%s  epochs=%d  lr=%g",
            type(model).__name__, self.device, params.n_epochs, params.learning_rate,
        )

    async def train(self) -> TrainingResult:
        """Run the full training loop.

        After training, evaluates on the test split and computes F1, accuracy,
        AUC, and confusion matrix. Saves weights to S3 and records to the DB
        if those clients were injected.
        """
        train_loader = self.dataset.to_dataloader(
            "train", transform=self.transform, batch_size=self.params.batch_size
        )
        val_loader = self.dataset.to_dataloader("val", transform=self.transform, batch_size=self.params.batch_size)

        best_val_acc = 0.0
        best_state: dict | None = None
        history: list[EpochResult] = []

        logger.info("Training started — %d epochs", self.params.n_epochs)
        for epoch in range(1, self.params.n_epochs + 1):
            train_loss, train_acc = self._train_step(train_loader)
            val_loss, val_acc = self._eval_step(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            is_best = val_acc > best_val_acc
            if is_best:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            logger.info(
                "Epoch %d/%d  train_loss=%.4f  train_acc=%.4f  val_loss=%.4f  val_acc=%.4f%s",
                epoch, self.params.n_epochs,
                train_loss, train_acc, val_loss, val_acc,
                "  *" if is_best else "",
            )
            history.append(EpochResult(epoch, train_loss, train_acc, val_loss, val_acc))

        if best_state is not None:
            self.model.load_state_dict(best_state)

        if self.s3 is not None:
            logger.info("Uploading best checkpoint to S3: %s", self.s3_key)
            buf = BytesIO()
            torch.save(best_state, buf)
            await self.s3.upload_file(buf.getvalue(), self.s3_key)

        logger.info("Computing test metrics")
        test_loader = self.dataset.to_dataloader("test", transform=self.transform, batch_size=self.params.batch_size)
        metrics = self._compute_metrics(test_loader)
        logger.info(
            "Test results — accuracy=%.4f  f1=%.4f  auc=%.4f",
            metrics.accuracy, metrics.f1, metrics.auc,
        )

        if self.db is not None:
            self.db.add(TrainedModel(
                architecture=type(self.model).__name__,
                dataset_id=self.dataset_id,
                s3_key=self.s3_key if self.s3 is not None else None,
                accuracy=metrics.accuracy,
                f1=metrics.f1,
                auc=metrics.auc,
                confusion_matrix=metrics.confusion_matrix,
                training_params=self.params.model_dump(),
            ))

        return TrainingResult(history=history, metrics=metrics)

    def evaluate(self, split: Literal["train", "val", "test"] = "test") -> tuple[float, float]:
        """Evaluate the current model on any split. Returns (loss, accuracy)."""
        loader = self.dataset.to_dataloader(split, transform=self.transform, batch_size=self.params.batch_size)
        return self._eval_step(loader)

    # ── private ──────────────────────────────────────────────────────────────

    def _train_step(self, loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(self.device)
            labels = labels.squeeze().long().to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        return running_loss / total, correct / total

    @no_grad()
    def _eval_step(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(self.device)
            labels = labels.squeeze().long().to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        return running_loss / total, correct / total

    @no_grad()
    def _compute_metrics(self, loader: DataLoader) -> ModelMetrics:
        self.model.eval()
        all_labels, all_preds, all_probs = [], [], []
        for images, labels in loader:
            images = images.to(self.device)
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)
            all_labels.append(labels.squeeze().cpu().numpy())
            all_preds.append(outputs.argmax(1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_preds)
        y_prob = np.concatenate(all_probs)

        n_classes = y_prob.shape[1]
        if n_classes == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

        return ModelMetrics(
            accuracy=float(accuracy_score(y_true, y_pred)),
            f1=float(f1_score(y_true, y_pred, average="macro")),
            auc=auc,
            confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        )
