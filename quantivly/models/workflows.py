from datetime import datetime, UTC
from enum import auto, StrEnum
from uuid import UUID, uuid4

from sqlalchemy import DateTime
from sqlmodel import Column, Field

from quantivly.models.metadata import SQLModel


class WorkflowStatus(StrEnum):
    """Enumeration of possible lifecycle states for an async workflow job.

    Members:
        PENDING: The job has been created and enqueued but has not started yet.
        RUNNING: The arq worker has picked up the job and is actively executing it.
        COMPLETED: The job finished successfully.
        FAILED: The job raised an unhandled exception; the ``error`` field on
            the :class:`Workflow` record will contain the error message.
        CANCELLED: The job was cancelled via the API before or during execution.
    """

    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class Workflow(SQLModel, table=True):
    """ORM model tracking the lifecycle of a background arq job.

    Each long-running operation (dataset download, model training) creates one
    ``Workflow`` record so that clients can poll for progress and final status.

    Attributes:
        id: Auto-generated UUID primary key; returned to clients as a handle.
        status: Current lifecycle state of the job.
        task: Name of the arq task function that was enqueued
            (e.g. ``"download_dataset"`` or ``"train_model"``).
        dataset_name: MedMNIST dataset name associated with the workflow.
        arq_job_id: The job ID assigned by arq/Redis; used to abort the job
            if cancellation is requested.  ``None`` if enqueueing failed.
        s3_key: S3 object key for any artefact produced by the job (e.g. the
            uploaded dataset or model checkpoint).  ``None`` until the job
            completes.
        error: Human-readable error message populated when ``status`` is
            ``FAILED``; ``None`` otherwise.
        created_at: UTC timestamp of when the workflow record was created.
        updated_at: UTC timestamp of the most recent status change.
    """

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    status: WorkflowStatus = WorkflowStatus.PENDING
    task: str
    dataset_name: str
    arq_job_id: str | None = None
    s3_key: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC), sa_column=Column(DateTime(timezone=True)))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC), sa_column=Column(DateTime(timezone=True)))
