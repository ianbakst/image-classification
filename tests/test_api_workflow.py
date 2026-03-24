"""Tests for the /workflow router (quantivly/api/routers/workflow.py)."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from quantivly.models.workflows import Workflow, WorkflowStatus


class TestListWorkflows:
    async def test_empty(self, client):
        response = await client.get("/workflow/")
        assert response.status_code == 200
        assert response.json() == []

    async def test_with_data(self, client, sample_workflow):
        response = await client.get("/workflow/")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["task"] == "download_dataset"

    async def test_returns_multiple(self, client, db):
        for task in ("download_dataset", "train_model"):
            db.add(Workflow(task=task, dataset_name="pathmnist"))
        await db.flush()

        response = await client.get("/workflow/")
        assert response.status_code == 200
        assert len(response.json()) == 2


class TestGetWorkflowStatus:
    async def test_found(self, client, sample_workflow):
        response = await client.get(f"/workflow/{sample_workflow.id}")
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == str(sample_workflow.id)
        assert body["status"] == WorkflowStatus.PENDING

    async def test_not_found(self, client):
        response = await client.get(f"/workflow/{uuid4()}")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    async def test_invalid_uuid(self, client):
        response = await client.get("/workflow/not-a-uuid")
        assert response.status_code == 422


class TestCancelWorkflow:
    async def test_not_found(self, client):
        response = await client.delete(f"/workflow/{uuid4()}/cancel")
        assert response.status_code == 404

    async def test_cancel_pending_no_arq_job(self, client, sample_workflow):
        response = await client.delete(f"/workflow/{sample_workflow.id}/cancel")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == WorkflowStatus.CANCELLED

    async def test_cancel_running_no_arq_job(self, client, db):
        workflow = Workflow(
            task="train_model",
            dataset_name="pathmnist",
            status=WorkflowStatus.RUNNING,
        )
        db.add(workflow)
        await db.flush()

        response = await client.delete(f"/workflow/{workflow.id}/cancel")
        assert response.status_code == 200
        assert response.json()["status"] == WorkflowStatus.CANCELLED

    async def test_cancel_already_completed(self, client, db):
        workflow = Workflow(
            task="download_dataset",
            dataset_name="pathmnist",
            status=WorkflowStatus.COMPLETED,
        )
        db.add(workflow)
        await db.flush()

        response = await client.delete(f"/workflow/{workflow.id}/cancel")
        assert response.status_code == 422
        assert "cannot cancel" in response.json()["detail"].lower()

    async def test_cancel_already_failed(self, client, db):
        workflow = Workflow(
            task="train_model",
            dataset_name="pathmnist",
            status=WorkflowStatus.FAILED,
        )
        db.add(workflow)
        await db.flush()

        response = await client.delete(f"/workflow/{workflow.id}/cancel")
        assert response.status_code == 422

    async def test_cancel_already_cancelled(self, client, db):
        workflow = Workflow(
            task="download_dataset",
            dataset_name="pathmnist",
            status=WorkflowStatus.CANCELLED,
        )
        db.add(workflow)
        await db.flush()

        response = await client.delete(f"/workflow/{workflow.id}/cancel")
        assert response.status_code == 422

    async def test_cancel_with_arq_job(self, client, db, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")

        workflow = Workflow(
            task="download_dataset",
            dataset_name="pathmnist",
            status=WorkflowStatus.RUNNING,
            arq_job_id="some-arq-job-id",
        )
        db.add(workflow)
        await db.flush()

        mock_job = AsyncMock()
        mock_redis = AsyncMock()
        mock_redis.aclose = AsyncMock()

        with (
            patch("quantivly.api.routers.workflow.create_pool", return_value=mock_redis),
            patch("quantivly.api.routers.workflow.Job", return_value=mock_job),
        ):
            response = await client.delete(f"/workflow/{workflow.id}/cancel")

        assert response.status_code == 200
        assert response.json()["status"] == WorkflowStatus.CANCELLED
        mock_job.abort.assert_awaited_once()
