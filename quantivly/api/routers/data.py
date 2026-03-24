import os
from typing import Annotated
from uuid import UUID

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from quantivly.clients.db import db_session
from quantivly.models.datasets import Dataset, DatasetBase
from quantivly.models.workflows import Workflow

router = APIRouter()


@router.get("/")
async def available_datasets(db: Annotated[AsyncSession, Depends(db_session)]) -> list[Dataset]:
    """List all datasets that have been downloaded and stored in the database.

    Args:
        db: Injected async database session.

    Returns:
        A list of :class:`~quantivly.models.datasets.Dataset` records.
    """
    rows = (await db.execute(select(Dataset))).scalars().all()
    return [r for r in rows]


@router.get("/remote")
async def datasets_available_for_download() -> list[str]:
    """List all MedMNIST dataset names available for download.

    Reads the MedMNIST ``INFO`` registry and returns the full list of
    dataset identifiers that can be passed to the download endpoint.

    Returns:
        A list of MedMNIST dataset name strings (e.g. ``["pathmnist", "chestmnist", ...]``).
    """
    from medmnist.info import INFO
    return [k for k in INFO.keys()]


@router.get("/byID/{dataset_id}")
async def dataset_details(dataset_id: UUID, db: Annotated[AsyncSession, Depends(db_session)]) -> Dataset:
    """Retrieve a single downloaded dataset record by its UUID.

    Args:
        dataset_id: UUID of the dataset to look up.
        db: Injected async database session.

    Returns:
        The matching :class:`~quantivly.models.datasets.Dataset` record.

    Raises:
        HTTPException: 404 if no dataset with the given ID exists.
    """
    dataset = await db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return dataset


@router.get("/remote/{dataset_name}")
async def remote_dataset_info(dataset_name: str) -> DatasetBase:
    """Return metadata for a named MedMNIST dataset without downloading it.

    Args:
        dataset_name: MedMNIST dataset identifier (e.g. ``"pathmnist"``).

    Returns:
        A :class:`~quantivly.models.datasets.DatasetBase` populated from the
        MedMNIST ``INFO`` registry.
    """
    from medmnist.info import INFO
    return DatasetBase.model_validate({"name": dataset_name, **INFO.get(dataset_name, {})})


@router.post("/remote/{dataset_name}/download")
async def download_remote_dataset(dataset_name: str, db: Annotated[AsyncSession, Depends(db_session)]) -> dict:
    """Enqueue a background job to download and store a MedMNIST dataset.

    Creates a :class:`~quantivly.models.workflows.Workflow` record, enqueues
    a ``download_dataset`` arq task, and immediately returns the workflow ID
    so the client can poll for progress.

    Args:
        dataset_name: MedMNIST dataset identifier to download
            (e.g. ``"pathmnist"``).
        db: Injected async database session.

    Returns:
        A dictionary with a single key ``"workflow_id"`` containing the UUID
        string of the created workflow.
    """
    from medmnist.info import INFO
    dataset = DatasetBase.model_validate({"name": dataset_name, **INFO.get(dataset_name, {})})
    workflow = Workflow(task="download_dataset", dataset_name=dataset_name)
    db.add(workflow)
    await db.flush()

    redis = await create_pool(RedisSettings.from_dsn(os.environ["REDIS_URL"]))
    job = await redis.enqueue_job(
        "download_dataset",
        workflow_id=workflow.id,
        dataset=dataset,
    )
    if job is not None:
        workflow.arq_job_id = job.job_id
    await redis.aclose()
    return {"workflow_id": str(workflow.id)}
