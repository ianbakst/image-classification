from enum import auto, StrEnum
from uuid import UUID, uuid4

from sqlmodel import Field

from quantivly.models.metadata import SQLModel


class NetworkType(StrEnum):
    CNN = auto()


class ModelArchitectureRequest(SQLModel):
    network_type: NetworkType


class ModelArchitecture(ModelArchitectureRequest, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
