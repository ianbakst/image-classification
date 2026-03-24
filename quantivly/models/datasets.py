from uuid import UUID, uuid4
from sqlalchemy import JSON
from sqlmodel import Field

from quantivly.models.metadata import SQLModel


class DatasetBase(SQLModel):
    """Shared fields describing a MedMNIST dataset (no primary key).

    This class is used both as a Pydantic validation model for API requests/
    responses and as the base for the :class:`Dataset` ORM table model.

    Attributes:
        name: Short identifier used by MedMNIST (e.g. ``"pathmnist"``).
        python_class: Name of the corresponding MedMNIST Python class.
        description: Human-readable description of the dataset.
        url: Download URL for the default-resolution ``.npz`` file.
        MD5: MD5 checksum of the default-resolution download.
        url_64: Download URL for the 64×64 resolution variant.
        MD5_64: MD5 checksum of the 64×64 variant.
        url_128: Download URL for the 128×128 resolution variant.
        MD5_128: MD5 checksum of the 128×128 variant.
        url_224: Download URL for the 224×224 resolution variant.
        MD5_224: MD5 checksum of the 224×224 variant.
        task: Classification task type (e.g. ``"multi-class"``).
        label: Mapping from integer class index (as string) to class name.
        n_channels: Number of image channels (1 for grayscale, 3 for RGB).
        n_samples: Mapping from split name to sample count
            (e.g. ``{"train": 89996, "val": 10004, "test": 7180}``).
        license: SPDX license identifier for the dataset.
    """

    name: str
    python_class: str
    description: str
    url: str
    MD5: str
    url_64: str
    MD5_64: str
    url_128: str
    MD5_128: str
    url_224: str
    MD5_224: str
    task: str
    label: dict[str, str] = Field(sa_type=JSON)
    n_channels: int
    n_samples: dict[str, int] = Field(sa_type=JSON)
    license: str

class Dataset(DatasetBase, table=True):
    """ORM model for a downloaded MedMNIST dataset stored in the database.

    Extends :class:`DatasetBase` with a UUID primary key and an optional S3
    key that is populated once the dataset has been downloaded and uploaded to
    object storage.

    Attributes:
        id: Auto-generated UUID primary key.
        s3_key: S3 object key for the uploaded ``.npz`` file, or ``None`` if
            the dataset has not yet been downloaded.
    """

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    s3_key: str | None = None
