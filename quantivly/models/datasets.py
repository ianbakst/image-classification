from uuid import UUID, uuid4
from sqlalchemy import JSON
from sqlmodel import Field

from quantivly.models.metadata import SQLModel


class DatasetBase(SQLModel):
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
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    s3_key: str | None = None
