import os
from datetime import datetime, UTC
from typing import Annotated
from uuid import UUID

from arq import create_pool
from arq.connections import RedisSettings
from arq.jobs import Job
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from quantivly.clients.db import db_session
from quantivly.models.workflows import Workflow, WorkflowStatus

router = APIRouter()


@router.get("/")
async def list_workflows(
    db: Annotated[AsyncSession, Depends(db_session)],
) -> list[Workflow]:
    """List all workflow records stored in the database.

    Args:
        db: Injected async database session.

    Returns:
        A list of all :class:`~quantivly.models.workflows.Workflow` records,
        in database insertion order.
    """
    rows = (await db.execute(select(Workflow))).scalars().all()
    return list(rows)


@router.get("/{workflow_id}")
async def get_workflow_status(
    workflow_id: UUID,
    db: Annotated[AsyncSession, Depends(db_session)],
) -> Workflow:
    """Retrieve the current status of a single workflow by its UUID.

    Args:
        workflow_id: UUID of the workflow to look up.
        db: Injected async database session.

    Returns:
        The matching :class:`~quantivly.models.workflows.Workflow` record,
        including its current status and any error message.

    Raises:
        HTTPException: 404 if no workflow with the given ID exists.
    """
    workflow = await db.get(Workflow, workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_id} not found.")
    return workflow


@router.delete("/{workflow_id}/cancel")
async def cancel_workflow(
    workflow_id: UUID,
    db: Annotated[AsyncSession, Depends(db_session)],
) -> Workflow:
    """Cancel a pending or running workflow job.

    Marks the workflow status as ``CANCELLED``, then attempts to abort the
    corresponding arq job in Redis if an ``arq_job_id`` is recorded.

    Args:
        workflow_id: UUID of the workflow to cancel.
        db: Injected async database session.

    Returns:
        The updated :class:`~quantivly.models.workflows.Workflow` record with
        status ``CANCELLED``.

    Raises:
        HTTPException: 404 if no workflow with the given ID exists.
        HTTPException: 422 if the workflow is already completed, failed, or
            cancelled and cannot be cancelled again.
    """
    workflow = await db.get(Workflow, workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_id} not found.")
    if workflow.status not in (WorkflowStatus.PENDING, WorkflowStatus.RUNNING):
        raise HTTPException(
            status_code=422,
            detail=f"Cannot cancel a workflow with status '{workflow.status}'.",
        )
    workflow.status = WorkflowStatus.CANCELLED
    workflow.updated_at = datetime.now(UTC)

    if workflow.arq_job_id is not None:
        redis = await create_pool(RedisSettings.from_dsn(os.environ["REDIS_URL"]))
        await Job(workflow.arq_job_id, redis=redis).abort()
        await redis.aclose()

    return workflow
