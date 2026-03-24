import functools
from datetime import datetime, UTC
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from quantivly.clients.db import engine
from quantivly.models.workflows import Workflow, WorkflowStatus


def workflow_task(fn):
    @functools.wraps(fn)
    async def wrapper(ctx: dict, workflow_id: UUID, *args, **kwargs):
        async with AsyncSession(engine, expire_on_commit=False) as db:
            workflow = await db.get(Workflow, workflow_id)
            if workflow is None:
                raise ValueError(f"Workflow with ID: {workflow_id} does not exist.")

            if workflow.status == WorkflowStatus.CANCELLED:
                return

            workflow.status = WorkflowStatus.RUNNING
            workflow.updated_at = datetime.now(UTC)
            await db.commit()

            job_ctx = {**ctx, "db": db}

            try:
                await fn(job_ctx, *args, **kwargs)
                workflow.status = WorkflowStatus.COMPLETED
                workflow.updated_at = datetime.now(UTC)
                await db.commit()
            except Exception as exc:
                await db.rollback()
                workflow = await db.get(Workflow, workflow_id)
                if workflow is not None:
                    workflow.status = WorkflowStatus.FAILED
                    workflow.error = str(exc)
                    workflow.updated_at = datetime.now(UTC)
                    await db.commit()
                raise

    return wrapper
