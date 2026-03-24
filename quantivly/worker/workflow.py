import functools
from datetime import datetime, UTC
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from quantivly.clients.db import engine
from quantivly.models.workflows import Workflow, WorkflowStatus


def workflow_task(fn):
    """Decorator that wraps an arq task function with workflow lifecycle management.

    The wrapper:

    1. Opens a dedicated :class:`~sqlalchemy.ext.asyncio.AsyncSession` for the
       job (separate from the worker-level session so each job has its own
       transaction).
    2. Looks up the :class:`~quantivly.models.workflows.Workflow` record by
       ``workflow_id`` and returns early if it has already been cancelled.
    3. Sets the workflow status to ``RUNNING`` and commits.
    4. Calls the wrapped task function, injecting the per-job ``db`` session
       via ``ctx``.
    5. On success, sets the status to ``COMPLETED`` and commits.
    6. On exception, rolls back, re-fetches the workflow record, sets the
       status to ``FAILED`` with the error message, commits, then re-raises.

    The wrapped function must accept ``ctx`` as its first positional argument.
    The ``workflow_id`` kwarg is consumed by the wrapper and is not forwarded.

    Args:
        fn: An async task function with signature
            ``async def fn(ctx: dict, *args, **kwargs) -> None``.

    Returns:
        A coroutine function with the same ``*args``/``**kwargs`` interface as
        ``fn``, but with ``workflow_id: UUID`` prepended as the first keyword
        argument (consumed by the wrapper).
    """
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
