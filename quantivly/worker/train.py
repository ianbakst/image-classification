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
    """Request body parameters for starting a model training job.

    Attributes:
        dataset_id: UUID of the :class:`~quantivly.models.datasets.Dataset`
            record to train on.  The dataset must already have been downloaded
            (i.e. its ``s3_key`` must be set).
        learning_rate: Initial learning rate for the Adam optimizer.
        batch_size: Number of samples per gradient-update step.
        n_epochs: Total number of full passes over the training set.
    """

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
    """Background task: train a CNN architecture on a downloaded MedMNIST dataset.

    Loads dataset bytes from S3, constructs the requested architecture,
    applies standard ``[0.5, 0.5, 0.5]`` normalisation, runs the full
    training loop via :class:`~quantivly.core.training.Trainer`, and uploads
    the best checkpoint back to S3.  A
    :class:`~quantivly.models.trained_model.TrainedModel` record is persisted
    to the database by the :class:`~quantivly.core.training.Trainer` on
    completion.

    Args:
        ctx: Worker context dict containing ``"db"`` (AsyncSession) and
            ``"s3"`` (AsyncS3Client).
        model_training_params: Hyperparameters and dataset selection.
        architecture: Class name of the architecture to train
            (e.g. ``"CNN"``).

    Raises:
        ValueError: If the dataset or architecture cannot be found.
    """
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
