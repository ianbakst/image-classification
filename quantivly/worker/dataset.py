import logging
import tempfile
from io import BytesIO
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from quantivly.clients.s3 import AsyncS3Client
from quantivly.models.datasets import Dataset, DatasetBase
from quantivly.worker.workflow import workflow_task
from sqlalchemy.ext.asyncio import AsyncSession
import httpx


logger = logging.getLogger(__name__)


@workflow_task
async def download_dataset(
    ctx: dict,
    dataset: DatasetBase,
    pre_transform: Callable[[NDArray], NDArray] | None = None,
) -> None:
    """Download a medmnist npz from its source URL, optionally apply a pre-save
    transform to each split's image array, then upload the result to S3.

    Args:
        ctx: Worker context (must contain "db" and "s3").
        dataset: Dataset metadata including the source URL.
        pre_transform: Optional callable applied to each split's raw image array
            (shape ``(N, H, W)`` or ``(N, H, W, C)``) before the file is saved.
            Use this for static preprocessing you don't want to recompute at
            training time — e.g. resizing, channel conversion, or fixed
            normalization.  The returned array is stored in place of the
            original.  Dynamic / randomised augmentations belong in the
            post-load transform passed to ``LoadedDataset.to_dataloader``.
    """
    db: AsyncSession = ctx["db"]
    s3: AsyncS3Client = ctx["s3"]

    s3_key = f"datasets/{dataset.name}.npz"

    # ── 1. Download raw npz ──────────────────────────────────────────────────
    raw: bytes
    async with httpx.AsyncClient() as client:
        async with client.stream("GET", dataset.url, follow_redirects=True) as response:
            response.raise_for_status()
            with tempfile.SpooledTemporaryFile(max_size=256 * 1024 * 1024) as tmp:
                async for chunk in response.aiter_bytes():
                    tmp.write(chunk)
                tmp.seek(0)
                raw = tmp.read()

    # ── 2. Apply pre-save transform (if any) ────────────────────────────────
    if pre_transform is not None:
        npz = np.load(BytesIO(raw))
        arrays: dict[str, NDArray] = {}
        for key in npz.files:
            if key.endswith("_images"):
                arrays[key] = pre_transform(npz[key])
            else:
                arrays[key] = npz[key]
        buf = BytesIO()
        np.savez(buf, allow_pickle=True, **arrays)
        raw = buf.getvalue()

    # ── 3. Upload to S3 ──────────────────────────────────────────────────────
    await s3.upload_file(raw, s3_key)
    logger.info("Downloaded %s -> %s", dataset.name, s3_key)

    db.add(Dataset(**dataset.model_dump(), s3_key=s3_key))
