import logging

from contextlib import asynccontextmanager
from io import BytesIO
from typing import AsyncIterator

from aioboto3 import Session
from pydantic import BaseModel, SecretStr

logger = logging.getLogger(__name__)


class S3Settings(BaseModel):
    """Connection settings for an S3-compatible object store.

    Attributes:
        bucket_name: Name of the S3 bucket used for all operations.
        access_key_id: AWS (or compatible) access key ID.
        secret_access_key: AWS (or compatible) secret access key, stored as a
            Pydantic ``SecretStr`` to prevent accidental logging.
        endpoint_url: Full URL of the S3 endpoint
            (e.g. ``"https://s3.amazonaws.com"`` or a MinIO address).
        region_name: AWS region name; defaults to ``"us-east-1"``.
    """

    bucket_name: str
    access_key_id: str
    secret_access_key: SecretStr
    endpoint_url: str
    region_name: str = "us-east-1"

    @property
    def parameters(self) -> dict[str, str]:
        """Return a plain-dict representation suitable for passing to :class:`AsyncS3Client`.

        The ``secret_access_key`` is unwrapped from ``SecretStr`` so the dict
        can be passed directly as keyword arguments.

        Returns:
            Dictionary with keys ``bucket_name``, ``access_key_id``,
            ``secret_access_key``, ``endpoint_url``, and ``region_name``.
        """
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
        """Create an async S3 client.

        Args:
            endpoint_url: Full URL of the S3-compatible endpoint.
            access_key_id: Access key ID for authentication.
            secret_access_key: Secret access key for authentication.
            bucket_name: Name of the bucket all operations will target.
            region_name: AWS region; defaults to ``"us-east-1"``.
        """
        self.bucket_name = bucket_name
        self.session = Session(
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region_name,
        )
        self.url = endpoint_url

    @asynccontextmanager
    async def bucket(self) -> AsyncIterator:
        """Async context manager that yields an aioboto3 S3 Bucket resource.

        Yields:
            An aioboto3 ``S3.Bucket`` resource for :attr:`bucket_name`.
        """
        async with self.session.resource("s3", endpoint_url=self.url) as s3:
            yield await s3.Bucket(self.bucket_name)

    @asynccontextmanager
    async def object(self, object_key) -> AsyncIterator[dict]:
        """Async context manager that yields the raw response dict for an S3 object.

        Args:
            object_key: S3 key of the object to retrieve.

        Yields:
            The response dictionary returned by ``Object.get()``, which includes
            the ``"Body"`` stream and metadata fields.
        """
        async with self.bucket() as bucket:
            obj = await bucket.Object(object_key)
            yield await obj.get()

    @asynccontextmanager
    async def object_stream(self, object_key: str) -> AsyncIterator:
        """Async context manager that yields the raw byte-stream body of an S3 object.

        Args:
            object_key: S3 key of the object to stream.

        Yields:
            The streaming body (``aiohttp.StreamReader`` or similar) from the
            ``Object.get()`` response.
        """
        async with self.object(object_key) as obj:
            yield obj["Body"]

    async def object_metadata(self, object_key) -> dict:
        """Return the full response metadata dict for an S3 object without reading the body.

        Args:
            object_key: S3 key of the object to inspect.

        Returns:
            The raw response dictionary from ``Object.get()``, containing
            headers and metadata but the body stream is not consumed.
        """
        async with self.object(object_key) as obj:
            return obj

    async def load_file(self, object_key: str) -> bytes:
        """Download an S3 object and return its contents as bytes.

        Args:
            object_key: S3 key of the object to download.

        Returns:
            The full object body as a ``bytes`` value.
        """
        async with self.object_stream(object_key) as stream:
            return await stream.read()

    async def upload_file(self, data, object_key):
        """Upload raw bytes to S3 under the given key.

        Args:
            data: Raw bytes to upload.
            object_key: S3 key under which the data will be stored.
        """
        async with self.bucket() as bucket:
            await bucket.upload_fileobj(BytesIO(data), object_key)


def s3_client() -> "AsyncS3Client":
    """FastAPI dependency that constructs an :class:`AsyncS3Client` from application settings.

    Returns:
        A configured :class:`AsyncS3Client` instance ready for use.
    """
    from quantivly.settings import settings
    return AsyncS3Client(**settings.aws.parameters)
