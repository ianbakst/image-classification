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
    logging.basicConfig(level=logging.INFO)
    ctx["db"] = AsyncSession(engine, expire_on_commit=False)
    ctx["s3"] = AsyncS3Client(**settings.aws.parameters)


async def shutdown(ctx: dict) -> None:
    await ctx["db"].close()


class WorkerSettings:
    functions = [download_dataset, train_model]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
