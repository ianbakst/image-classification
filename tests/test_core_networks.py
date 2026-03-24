"""Tests for CNN and SimpleCNN architectures and architecture_info utilities."""

import inspect

import pytest
import torch

from quantivly.core.networks import (
    AVAILABLE_ARCHITECTURES,
    ArchitectureInfo,
    ParameterInfo,
    architecture_info,
)
from quantivly.core.networks.cnn import CNN
from quantivly.core.networks.simple_cnn import SimpleCNN


class TestCNN:
    def test_forward_grayscale(self):
        model = CNN(in_channels=1, num_classes=5)
        x = torch.randn(4, 1, 28, 28)
        out = model(x)
        assert out.shape == (4, 5)

    def test_forward_rgb(self):
        model = CNN(in_channels=3, num_classes=9)
        x = torch.randn(2, 3, 28, 28)
        out = model(x)
        assert out.shape == (2, 9)

    def test_single_sample(self):
        model = CNN(in_channels=3, num_classes=3)
        x = torch.randn(1, 3, 28, 28)
        out = model(x)
        assert out.shape == (1, 3)

    def test_default_dropout(self):
        model = CNN(in_channels=1, num_classes=2)
        # Default dropout=0.3 should be present in the classifier
        dropout_layers = [
            m for m in model.classifier.modules()
            if isinstance(m, torch.nn.Dropout)
        ]
        assert len(dropout_layers) == 1
        assert dropout_layers[0].p == pytest.approx(0.3)

    def test_custom_dropout(self):
        model = CNN(in_channels=1, num_classes=2, dropout=0.5)
        dropout_layers = [
            m for m in model.classifier.modules()
            if isinstance(m, torch.nn.Dropout)
        ]
        assert dropout_layers[0].p == pytest.approx(0.5)

    def test_adaptive_avg_pool_makes_spatial_size_independent(self):
        model = CNN(in_channels=3, num_classes=4)
        for h, w in [(28, 28), (64, 64), (128, 128)]:
            x = torch.randn(1, 3, h, w)
            out = model(x)
            assert out.shape == (1, 4), f"Failed for input size ({h}, {w})"

    def test_eval_mode_deterministic(self):
        model = CNN(in_channels=1, num_classes=3)
        model.eval()
        x = torch.randn(1, 1, 28, 28)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2)


class TestSimpleCNN:
    def test_forward_shape(self):
        model = SimpleCNN(in_channels=1, num_classes=10)
        x = torch.randn(4, 1, 28, 28)
        out = model(x)
        assert out.shape == (4, 10)

    def test_custom_classes(self):
        model = SimpleCNN(in_channels=1, num_classes=3)
        x = torch.randn(2, 1, 28, 28)
        out = model(x)
        assert out.shape == (2, 3)

    def test_default_num_classes(self):
        model = SimpleCNN(in_channels=1)
        x = torch.randn(1, 1, 28, 28)
        out = model(x)
        assert out.shape == (1, 10)


class TestArchitectureInfo:
    def test_cnn_info(self):
        info = architecture_info(CNN)
        assert isinstance(info, ArchitectureInfo)
        assert info.name == "CNN"
        param_names = [p.name for p in info.parameters]
        assert "in_channels" in param_names
        assert "num_classes" in param_names
        assert "dropout" in param_names

    def test_cnn_required_params(self):
        info = architecture_info(CNN)
        params = {p.name: p for p in info.parameters}
        assert params["in_channels"].required is True
        assert params["num_classes"].required is True
        assert params["dropout"].required is False
        assert params["dropout"].default == "0.3"

    def test_simple_cnn_info(self):
        info = architecture_info(SimpleCNN)
        assert info.name == "SimpleCNN"
        param_names = [p.name for p in info.parameters]
        assert "in_channels" in param_names
        assert "num_classes" in param_names

    def test_simple_cnn_num_classes_optional(self):
        info = architecture_info(SimpleCNN)
        params = {p.name: p for p in info.parameters}
        assert params["num_classes"].required is False
        assert params["num_classes"].default == "10"

    def test_parameter_type_annotation(self):
        info = architecture_info(CNN)
        params = {p.name: p for p in info.parameters}
        assert params["in_channels"].type == "int"
        assert params["num_classes"].type == "int"
        assert params["dropout"].type == "float"

    def test_available_architectures_contains_cnn(self):
        assert CNN in AVAILABLE_ARCHITECTURES

    def test_available_architectures_contains_simple_cnn(self):
        assert SimpleCNN in AVAILABLE_ARCHITECTURES

    def test_available_architectures_are_nn_modules(self):
        import torch.nn as nn
        for cls in AVAILABLE_ARCHITECTURES:
            assert issubclass(cls, nn.Module)
