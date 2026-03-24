"""Tests for LoadedDataset and MedMNISTFromBytes (quantivly/core/dataset.py)."""

import io

import numpy as np
import pytest
import torch
from torchvision import transforms

from quantivly.core.dataset import LoadedDataset, MedMNISTFromBytes
from tests.conftest import make_npz_bytes


@pytest.fixture
def npz_bytes_rgb():
    return make_npz_bytes(n_train=20, n_val=5, n_test=5, h=28, w=28, c=3, n_classes=3)


@pytest.fixture
def npz_bytes_gray():
    return make_npz_bytes(n_train=16, n_val=4, n_test=4, h=28, w=28, c=1, n_classes=2)


@pytest.fixture
def loaded_rgb(npz_bytes_rgb):
    return LoadedDataset.from_bytes(npz_bytes_rgb)


@pytest.fixture
def loaded_gray(npz_bytes_gray):
    return LoadedDataset.from_bytes(npz_bytes_gray)


class TestLoadedDatasetConstruction:
    def test_from_bytes(self, npz_bytes_rgb):
        ds = LoadedDataset.from_bytes(npz_bytes_rgb)
        assert isinstance(ds, LoadedDataset)

    def test_npz_file_attribute(self, loaded_rgb):
        assert loaded_rgb.npz_file is not None


class TestLoadedDatasetSplitAccessors:
    def test_train_images_shape(self, loaded_rgb):
        imgs = loaded_rgb.train_images()
        assert imgs is not None
        assert imgs.shape == (20, 28, 28, 3)

    def test_val_images_shape(self, loaded_rgb):
        imgs = loaded_rgb.val_images()
        assert imgs.shape == (5, 28, 28, 3)

    def test_test_images_shape(self, loaded_rgb):
        imgs = loaded_rgb.test_images()
        assert imgs.shape == (5, 28, 28, 3)

    def test_train_labels_shape(self, loaded_rgb):
        labels = loaded_rgb.train_labels()
        assert labels is not None
        assert labels.shape == (20, 1)

    def test_val_labels_shape(self, loaded_rgb):
        assert loaded_rgb.val_labels().shape == (5, 1)

    def test_test_labels_shape(self, loaded_rgb):
        assert loaded_rgb.test_labels().shape == (5, 1)

    def test_grayscale_images_shape(self, loaded_gray):
        imgs = loaded_gray.train_images()
        assert imgs.shape == (16, 28, 28)

    def test_labels_within_class_range(self, loaded_rgb):
        labels = loaded_rgb.train_labels()
        assert labels.min() >= 0
        assert labels.max() <= 2  # n_classes=3


class TestMedMNISTFromBytes:
    def test_len_train(self, loaded_rgb):
        ds = loaded_rgb.as_medmnist("train")
        assert len(ds) == 20

    def test_len_val(self, loaded_rgb):
        ds = loaded_rgb.as_medmnist("val")
        assert len(ds) == 5

    def test_len_test(self, loaded_rgb):
        ds = loaded_rgb.as_medmnist("test")
        assert len(ds) == 5

    def test_getitem_returns_image_and_label(self, loaded_rgb):
        from PIL import Image
        ds = loaded_rgb.as_medmnist("train")
        img, label = ds[0]
        assert isinstance(img, Image.Image)
        assert isinstance(label, np.ndarray)

    def test_getitem_with_transform(self, loaded_rgb):
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        ds = loaded_rgb.as_medmnist("train", transform=transform)
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 28, 28)

    def test_grayscale_getitem(self, loaded_gray):
        ds = loaded_gray.as_medmnist("train")
        from PIL import Image
        img, _ = ds[0]
        assert isinstance(img, Image.Image)


class TestToDataloader:
    def test_returns_dataloader(self, loaded_rgb):
        from torch.utils.data import DataLoader
        dl = loaded_rgb.to_dataloader("train", batch_size=8)
        assert isinstance(dl, DataLoader)

    def test_batch_shape_with_transform(self, loaded_rgb):
        transform = transforms.Compose([transforms.ToTensor()])
        dl = loaded_rgb.to_dataloader("train", transform=transform, batch_size=8, shuffle=False)
        images, labels = next(iter(dl))
        assert images.shape == (8, 3, 28, 28)
        assert labels.shape[0] == 8

    def test_default_shuffle_train(self, loaded_rgb):
        dl = loaded_rgb.to_dataloader("train")
        assert dl.dataset is not None  # basic check the loader was created

    def test_default_no_shuffle_val(self, loaded_rgb):
        dl = loaded_rgb.to_dataloader("val", batch_size=5)
        assert dl.dataset is not None

    def test_custom_batch_size(self, loaded_rgb):
        transform = transforms.Compose([transforms.ToTensor()])
        dl = loaded_rgb.to_dataloader("train", transform=transform, batch_size=4, shuffle=False)
        images, _ = next(iter(dl))
        assert images.shape[0] == 4
