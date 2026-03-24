from io import BytesIO
from typing import Annotated
from uuid import UUID

import torch
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select
from torchvision import transforms

from quantivly.clients.db import db_session
from quantivly.clients.s3 import AsyncS3Client, s3_client
from quantivly.core.networks import AVAILABLE_ARCHITECTURES
from quantivly.models.datasets import Dataset
from quantivly.models.trained_model import TrainedModel

router = APIRouter()


class InferenceResult(BaseModel):
    predicted_class: int
    probabilities: dict[str, float]


@router.get("/")
async def list_trained_models(
    db: Annotated[AsyncSession, Depends(db_session)],
) -> list[TrainedModel]:
    rows = (await db.execute(select(TrainedModel))).scalars().all()
    return list(rows)


@router.get("/{model_id}")
async def get_trained_model(
    model_id: UUID,
    db: Annotated[AsyncSession, Depends(db_session)],
) -> TrainedModel:
    record = await db.get(TrainedModel, model_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Trained model '{model_id}' not found.")
    return record


@router.post("/{model_id}/inference")
async def run_inference(
    model_id: UUID,
    image: UploadFile,
    db: Annotated[AsyncSession, Depends(db_session)],
    s3: Annotated[AsyncS3Client, Depends(s3_client)],
) -> InferenceResult:
    trained_model = await db.get(TrainedModel, model_id)
    if trained_model is None:
        raise HTTPException(status_code=404, detail=f"Trained model '{model_id}' not found.")
    if trained_model.s3_key is None:
        raise HTTPException(status_code=422, detail="Model weights have not been saved.")

    dataset = await db.get(Dataset, trained_model.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Associated dataset not found.")

    arch_cls = next((cls for cls in AVAILABLE_ARCHITECTURES if cls.__name__ == trained_model.architecture), None)
    if arch_cls is None:
        raise HTTPException(status_code=422, detail=f"Architecture '{trained_model.architecture}' is no longer available.")

    weights_bytes = await s3.load_file(trained_model.s3_key)
    net = arch_cls(in_channels=dataset.n_channels, num_classes=len(dataset.label))
    net.load_state_dict(torch.load(BytesIO(weights_bytes), weights_only=True))
    net.eval()

    mode = "L" if dataset.n_channels == 1 else "RGB"
    pil_image = Image.open(BytesIO(await image.read())).convert(mode)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * dataset.n_channels, std=[0.5] * dataset.n_channels),
    ])

    with torch.no_grad():
        tensor: torch.Tensor = transform(pil_image)
        output = net(tensor.unsqueeze(0))
        probs = torch.softmax(output, dim=1).squeeze().tolist()

    return InferenceResult(
        predicted_class=int(output.argmax(dim=1).item()),
        probabilities={str(i): float(p) for i, p in enumerate(probs)},
    )
