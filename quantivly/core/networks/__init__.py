import inspect

from pydantic import BaseModel
import torch.nn as nn

from quantivly.core.networks.cnn import CNN
from quantivly.core.networks.simple_cnn import SimpleCNN


AVAILABLE_ARCHITECTURES: set[type[nn.Module]] = {CNN, SimpleCNN}


class ParameterInfo(BaseModel):
    """Metadata about a single constructor parameter of a neural network class.

    Attributes:
        name: The parameter name as it appears in the ``__init__`` signature.
        type: String representation of the parameter's type annotation.
        default: String representation of the default value, or None if the
            parameter has no default.
        required: True if the parameter has no default value and must be
            supplied by the caller.
    """

    name: str
    type: str
    default: str | None
    required: bool


class ArchitectureInfo(BaseModel):
    """Introspected metadata about a neural network architecture.

    Attributes:
        name: The class name of the architecture (e.g. ``"CNN"``).
        parameters: Ordered list of constructor parameter descriptors.
    """

    name: str
    parameters: list[ParameterInfo]


def architecture_info(cls: type[nn.Module]) -> ArchitectureInfo:
    """Introspect a ``nn.Module`` subclass and return its parameter metadata.

    Inspects the ``__init__`` signature of ``cls`` (excluding ``self``) and
    builds an :class:`ArchitectureInfo` describing each parameter's name, type,
    default value, and whether it is required.

    Args:
        cls: A ``torch.nn.Module`` subclass to inspect.

    Returns:
        An :class:`ArchitectureInfo` instance describing the architecture.
    """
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