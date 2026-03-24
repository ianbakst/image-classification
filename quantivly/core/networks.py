import inspect

from pydantic import BaseModel
import torch.nn as nn


class ParameterInfo(BaseModel):
    name: str
    type: str
    default: str | None
    required: bool


class ArchitectureInfo(BaseModel):
    name: str
    parameters: list[ParameterInfo]


class CNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),               
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


AVAILABLE_ARCHITECTURES: set[type[nn.Module]] = {CNN}


def architecture_info(cls: type[nn.Module]) -> ArchitectureInfo:
    params = []
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if name == "self":
            continue
        annotation = p.annotation
        params.append(ParameterInfo(
            name=name,
            type=annotation.__name__ if hasattr(annotation, "__name__") else str(annotation),
            default=str(p.default) if p.default is not inspect.Parameter.empty else None,
            required=p.default is inspect.Parameter.empty,
        ))
    return ArchitectureInfo(name=cls.__name__, parameters=params)
