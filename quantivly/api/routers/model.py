import os
from typing import Annotated

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from quantivly.clients.db import db_session
from quantivly.core.networks import ArchitectureInfo, architecture_info, AVAILABLE_ARCHITECTURES
from quantivly.models.datasets import Dataset
from quantivly.models.workflows import Workflow
from quantivly.worker.train import ModelTrainingParams

router = APIRouter()


@router.get("/")
async def list_architectures() -> list[ArchitectureInfo]:
    """List all registered neural network architectures.

    Returns:
        A list of :class:`~quantivly.core.networks.ArchitectureInfo` objects,
        one per entry in :data:`~quantivly.core.networks.AVAILABLE_ARCHITECTURES`.
    """
    return [architecture_info(cls) for cls in AVAILABLE_ARCHITECTURES]


@router.get("/{name}")
async def get_architecture(name: str) -> ArchitectureInfo:
    """Return introspected metadata for a single architecture by name.

    Args:
        name: Class name of the architecture to look up (e.g. ``"CNN"``).

    Returns:
        An :class:`~quantivly.core.networks.ArchitectureInfo` describing the
        architecture's constructor parameters.

    Raises:
        HTTPException: 404 if no architecture with the given name is registered.
    """
    match = next((cls for cls in AVAILABLE_ARCHITECTURES if cls.__name__ == name), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Architecture '{name}' not found.")
    return architecture_info(match)


@router.post("/{name}/train")
async def train_model(
    name: str,
    params: ModelTrainingParams,
    db: Annotated[AsyncSession, Depends(db_session)],
) -> dict:
    """Enqueue a background training job for the specified architecture.

    Validates that the named architecture exists and that the requested dataset
    has already been downloaded (i.e. has a non-null S3 key). Creates a
    :class:`~quantivly.models.workflows.Workflow` record, enqueues a
    ``train_model`` arq task, and returns the workflow ID immediately.

    Args:
        name: Class name of the architecture to train (e.g. ``"CNN"``).
        params: Training hyperparameters and dataset selection.
        db: Injected async database session.

    Returns:
        A dictionary with a single key ``"workflow_id"`` containing the UUID
        string of the created workflow.

    Raises:
        HTTPException: 404 if the architecture or dataset is not found.
        HTTPException: 422 if the dataset has not been downloaded yet.
    """
    if not any(cls.__name__ == name for cls in AVAILABLE_ARCHITECTURES):
        raise HTTPException(status_code=404, detail=f"Architecture '{name}' not found.")

    dataset = await db.get(Dataset, params.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{params.dataset_id}' not found.")
    if dataset.s3_key is None:
        raise HTTPException(status_code=422, detail=f"Dataset '{dataset.name}' has not been downloaded yet.")

    workflow = Workflow(task="train_model", dataset_name=dataset.name)
    db.add(workflow)
    await db.flush()

    redis = await create_pool(RedisSettings.from_dsn(os.environ["REDIS_URL"]))
    job = await redis.enqueue_job(
        "train_model",
        workflow_id=workflow.id,
        architecture=name,
        model_training_params=params,
    )
    if job is not None:
        workflow.arq_job_id = job.job_id
    await redis.aclose()

    return {"workflow_id": str(workflow.id)}
