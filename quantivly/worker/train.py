import logging
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from torchvision import transforms

from quantivly.clients.s3 import AsyncS3Client
from quantivly.core.dataset import LoadedDataset
from quantivly.core.networks import AVAILABLE_ARCHITECTURES
from quantivly.core.training import Trainer, TrainingParams
from quantivly.models.datasets import Dataset
from quantivly.worker.workflow import workflow_task


logger = logging.getLogger(__name__)


class ModelTrainingParams(BaseModel):
    dataset_id: UUID
    learning_rate: float = 1e-3
    batch_size: int = 64
    n_epochs: int = 10


@workflow_task
async def train_model(
    ctx: dict,
    model_training_params: ModelTrainingParams,
    architecture: str,
) -> None:
    db: AsyncSession = ctx["db"]
    s3: AsyncS3Client = ctx["s3"]

    ds = await db.get(Dataset, model_training_params.dataset_id)
    if ds is None:
        raise ValueError(f"Dataset '{model_training_params.dataset_id}' not found.")

    arch_cls = next((cls for cls in AVAILABLE_ARCHITECTURES if cls.__name__ == architecture), None)
    if arch_cls is None:
        raise ValueError(f"Architecture '{architecture}' not found.")

    data_bytes = await s3.load_file(ds.s3_key)
    dataset = LoadedDataset.from_bytes(data_bytes)

    model = arch_cls(in_channels=ds.n_channels, num_classes=len(ds.label))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5] * ds.n_channels,
            std=[0.5] * ds.n_channels,
        ),
    ])

    trainer = Trainer(
        model=model,
        dataset=dataset,
        params=TrainingParams(
            learning_rate=model_training_params.learning_rate,
            batch_size=model_training_params.batch_size,
            n_epochs=model_training_params.n_epochs,
        ),
        transform=transform,
        s3=s3,
        s3_key=f"models/{architecture}/{ds.name}.pth",
        db=db,
        dataset_id=ds.id,
    )

    result = await trainer.train()
    logger.info(
        "Trained %s on %s — accuracy=%.4f  f1=%.4f  auc=%.4f",
        architecture, ds.name,
        result.metrics.accuracy,
        result.metrics.f1,
        result.metrics.auc,
    )
