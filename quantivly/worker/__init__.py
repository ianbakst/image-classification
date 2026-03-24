"""Quantivly arq worker entry point.

This module defines the arq ``WorkerSettings`` class that configures the
background worker process.  On startup the worker opens a shared async
database session and an S3 client; both are stored in the arq context dict
and injected into every task via :func:`~quantivly.worker.workflow.workflow_task`.

Registered task functions:

- :func:`~quantivly.worker.dataset.download_dataset` — downloads a MedMNIST
  dataset and uploads it to S3.
- :func:`~quantivly.worker.train.train_model` — trains a CNN on a downloaded
  dataset and uploads the best checkpoint to S3.
"""

import logging

from arq.connections import RedisSettings
from sqlalchemy.ext.asyncio import AsyncSession

from quantivly.clients.db import engine
from quantivly.clients.s3 import AsyncS3Client
from quantivly.settings import settings
from quantivly.worker.dataset import download_dataset
from quantivly.worker.train import train_model

logger = logging.getLogger(__name__)

async def startup(ctx: dict) -> None:
    """Initialise shared resources when the arq worker process starts.

    Configures root logging, creates an async database session, and
    instantiates an S3 client.  Both are stored in the arq context dict so
    that task functions can retrieve them via ``ctx["db"]`` and ``ctx["s3"]``.

    Args:
        ctx: Mutable arq worker context dictionary.
    """
    logging.basicConfig(level=logging.INFO)
    ctx["db"] = AsyncSession(engine, expire_on_commit=False)
    ctx["s3"] = AsyncS3Client(**settings.aws.parameters)


async def shutdown(ctx: dict) -> None:
    """Clean up shared resources when the arq worker process shuts down.

    Closes the async database session stored in the context.

    Args:
        ctx: Arq worker context dictionary containing ``"db"``.
    """
    await ctx["db"].close()


class WorkerSettings:
    """arq worker configuration class.

    Attributes:
        functions: Task functions registered with this worker.
        on_startup: Coroutine called once when the worker process starts.
        on_shutdown: Coroutine called once when the worker process stops.
        redis_settings: Redis connection settings derived from application
            configuration.
    """

    functions = [download_dataset, train_model]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
