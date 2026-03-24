import logging

from contextlib import asynccontextmanager
from io import BytesIO
from typing import AsyncIterator

from aioboto3 import Session
from pydantic import BaseModel, SecretStr

logger = logging.getLogger(__name__)


class S3Settings(BaseModel):
    bucket_name: str
    access_key_id: str
    secret_access_key: SecretStr
    endpoint_url: str
    region_name: str = "us-east-1"

    @property
    def parameters(self) -> dict[str, str]:
        return {
            "bucket_name": self.bucket_name,
            "access_key_id": self.access_key_id,
            "secret_access_key": self.secret_access_key.get_secret_value(),
            "endpoint_url": self.endpoint_url,
            "region_name": self.region_name,
        }


class AsyncS3Client:
    """Async S3 client using aioboto3 for file operations."""

    bucket_name: str
    session: Session
    endpoint_url: str

    def __init__(
        self,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        bucket_name: str,
        region_name: str = "us-east-1",
    ):
        self.bucket_name = bucket_name
        self.session = Session(
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region_name,
        )
        self.url = endpoint_url

    @asynccontextmanager
    async def bucket(self) -> AsyncIterator:
        async with self.session.resource("s3", endpoint_url=self.url) as s3:
            yield await s3.Bucket(self.bucket_name)

    @asynccontextmanager
    async def object(self, object_key) -> AsyncIterator[dict]:
        async with self.bucket() as bucket:
            obj = await bucket.Object(object_key)
            yield await obj.get()

    @asynccontextmanager
    async def object_stream(self, object_key: str) -> AsyncIterator:
        async with self.object(object_key) as obj:
            yield obj["Body"]

    async def object_metadata(self, object_key) -> dict:
        async with self.object(object_key) as obj:
            return obj

    async def load_file(self, object_key: str) -> bytes:
        async with self.object_stream(object_key) as stream:
            return await stream.read()

    async def upload_file(self, data, object_key):
        async with self.bucket() as bucket:
            await bucket.upload_fileobj(BytesIO(data), object_key)


def s3_client() -> "AsyncS3Client":
    from quantivly.settings import settings
    return AsyncS3Client(**settings.aws.parameters)
