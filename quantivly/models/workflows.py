from datetime import datetime, UTC
from enum import auto, StrEnum
from uuid import UUID, uuid4

from sqlalchemy import DateTime
from sqlmodel import Column, Field

from quantivly.models.metadata import SQLModel


class WorkflowStatus(StrEnum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class Workflow(SQLModel, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    status: WorkflowStatus = WorkflowStatus.PENDING
    task: str
    dataset_name: str
    arq_job_id: str | None = None
    s3_key: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC), sa_column=Column(DateTime(timezone=True)))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC), sa_column=Column(DateTime(timezone=True)))
