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
    return [architecture_info(cls) for cls in AVAILABLE_ARCHITECTURES]


@router.get("/{name}")
async def get_architecture(name: str) -> ArchitectureInfo:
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
