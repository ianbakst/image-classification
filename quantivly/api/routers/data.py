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
    rows = (await db.execute(select(Dataset))).scalars().all()
    return [r for r in rows]


@router.get("/remote")
async def datasets_available_for_download() -> list[str]:
    from medmnist.info import INFO
    return [k for k in INFO.keys()]


@router.get("/byID/{dataset_id}")
async def dataset_details(dataset_id: UUID, db: Annotated[AsyncSession, Depends(db_session)]) -> Dataset:
    dataset = await db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return dataset


@router.get("/remote/{dataset_name}")
async def remote_dataset_info(dataset_name: str) -> DatasetBase:
    from medmnist.info import INFO
    return DatasetBase.model_validate({"name": dataset_name, **INFO.get(dataset_name, {})})


@router.post("/remote/{dataset_name}/download")
async def download_remote_dataset(dataset_name: str, db: Annotated[AsyncSession, Depends(db_session)]) -> dict:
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
