from datetime import datetime, UTC
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime
from sqlmodel import Column, Field

from quantivly.models.metadata import SQLModel


class TrainedModel(SQLModel, table=True):
    """ORM model representing a trained neural network stored in the database.

    A record is created by :class:`~quantivly.core.training.Trainer` after a
    successful training run. It stores the architecture name, the dataset it
    was trained on, the S3 key for the serialised weights, and evaluation
    metrics computed on the held-out test split.

    Attributes:
        id: Auto-generated UUID primary key.
        architecture: Name of the ``nn.Module`` subclass used (e.g. ``"CNN"``).
        dataset_id: Foreign key referencing the ``dataset`` table, or ``None``
            if the dataset record is unavailable.
        s3_key: S3 object key for the serialised model weights (``.pth``), or
            ``None`` if the weights were not uploaded.
        accuracy: Overall classification accuracy on the test split.
        f1: Macro-averaged F1 score on the test split.
        auc: ROC-AUC score on the test split (macro one-vs-rest for multiclass).
        confusion_matrix: Confusion matrix as a nested list of integers.
        training_params: Dictionary of hyperparameters used for the run
            (learning rate, batch size, number of epochs).
        created_at: UTC timestamp of when the record was created.
    """

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    architecture: str
    dataset_id: UUID | None = Field(default=None, foreign_key="dataset.id")
    s3_key: str | None = None
    accuracy: float
    f1: float
    auc: float
    confusion_matrix: list[list[int]] = Field(sa_type=JSON)
    training_params: dict = Field(sa_type=JSON)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_column=Column(DateTime(timezone=True)),
    )
