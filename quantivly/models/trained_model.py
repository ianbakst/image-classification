from datetime import datetime, UTC
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime
from sqlmodel import Column, Field

from quantivly.models.metadata import SQLModel


class TrainedModel(SQLModel, table=True):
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
