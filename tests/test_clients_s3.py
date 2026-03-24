"""Tests for AsyncS3Client and S3Settings (quantivly/clients/s3.py)."""

import io
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest

from quantivly.clients.s3 import AsyncS3Client, S3Settings


class TestS3Settings:
    def _make_settings(self, **overrides):
        defaults = dict(
            bucket_name="test-bucket",
            access_key_id="AKIAIOSFODNN7EXAMPLE",
            secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            endpoint_url="http://localhost:9000",
            region_name="us-east-1",
        )
        defaults.update(overrides)
        return S3Settings(**defaults)

    def test_parameters_dict_keys(self):
        s = self._make_settings()
        params = s.parameters
        assert set(params.keys()) == {
            "bucket_name",
            "access_key_id",
            "secret_access_key",
            "endpoint_url",
            "region_name",
        }

    def test_parameters_secret_unwrapped(self):
        s = self._make_settings()
        assert s.parameters["secret_access_key"] == "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        assert isinstance(s.parameters["secret_access_key"], str)

    def test_parameters_passthrough(self):
        s = self._make_settings(bucket_name="my-bucket", region_name="eu-west-1")
        p = s.parameters
        assert p["bucket_name"] == "my-bucket"
        assert p["region_name"] == "eu-west-1"
        assert p["endpoint_url"] == "http://localhost:9000"

    def test_default_region(self):
        s = S3Settings(
            bucket_name="b",
            access_key_id="id",
            secret_access_key="key",
            endpoint_url="http://localhost:9000",
        )
        assert s.region_name == "us-east-1"


class TestAsyncS3ClientInit:
    def test_attributes_set(self):
        client = AsyncS3Client(
            endpoint_url="http://localhost:9000",
            access_key_id="id",
            secret_access_key="secret",
            bucket_name="mybucket",
        )
        assert client.bucket_name == "mybucket"
        assert client.url == "http://localhost:9000"

    def test_default_region(self):
        from aioboto3 import Session
        client = AsyncS3Client(
            endpoint_url="http://localhost:9000",
            access_key_id="id",
            secret_access_key="secret",
            bucket_name="mybucket",
        )
        assert isinstance(client.session, Session)


class TestAsyncS3ClientLoadFile:
    async def test_load_file_returns_bytes(self):
        payload = b"hello world"

        mock_stream = AsyncMock()
        mock_stream.read = AsyncMock(return_value=payload)

        client = AsyncS3Client(
            endpoint_url="http://localhost:9000",
            access_key_id="id",
            secret_access_key="secret",
            bucket_name="mybucket",
        )

        # Patch the object_stream context manager
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def mock_object_stream(key):
            yield mock_stream

        client.object_stream = mock_object_stream

        result = await client.load_file("some/key")
        assert result == payload

    async def test_load_file_calls_stream_read(self):
        payload = b"test data"
        mock_stream = AsyncMock()
        mock_stream.read = AsyncMock(return_value=payload)

        client = AsyncS3Client(
            endpoint_url="http://localhost:9000",
            access_key_id="id",
            secret_access_key="secret",
            bucket_name="mybucket",
        )

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def mock_object_stream(key):
            yield mock_stream

        client.object_stream = mock_object_stream

        await client.load_file("mykey")
        mock_stream.read.assert_awaited_once()


class TestAsyncS3ClientUploadFile:
    async def test_upload_file_calls_upload_fileobj(self):
        mock_bucket = AsyncMock()
        mock_bucket.upload_fileobj = AsyncMock()

        client = AsyncS3Client(
            endpoint_url="http://localhost:9000",
            access_key_id="id",
            secret_access_key="secret",
            bucket_name="mybucket",
        )

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def mock_bucket_ctx():
            yield mock_bucket

        client.bucket = mock_bucket_ctx

        data = b"model weights"
        await client.upload_file(data, "models/cnn.pth")

        mock_bucket.upload_fileobj.assert_awaited_once()
        call_args = mock_bucket.upload_fileobj.await_args
        # Second positional arg is the key
        assert call_args.args[1] == "models/cnn.pth"
        # First positional arg is a BytesIO containing the data
        uploaded_io = call_args.args[0]
        assert uploaded_io.read() == data
