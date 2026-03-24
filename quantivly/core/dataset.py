from io import BytesIO
from typing import Callable, Literal

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray
from medmnist.dataset import MedMNIST2D
from torch.utils.data import Dataset, DataLoader


SPLITS = Literal["train", "val", "test"]


class LoadedDataset:
    """Wraps a medmnist-format npz file (from bytes) and vends torch DataLoaders."""

    def __init__(self, npz_file: NpzFile):
        """Initialize a LoadedDataset from an already-opened NpzFile.

        Args:
            npz_file: An open numpy NpzFile containing medmnist split arrays
                (e.g. ``train_images``, ``train_labels``, ``val_images``, etc.).
        """
        self.npz_file = npz_file

    @classmethod
    def from_bytes(cls, data: bytes) -> "LoadedDataset":
        """Construct a LoadedDataset by parsing a raw npz byte string.

        Args:
            data: Raw bytes of a medmnist-format ``.npz`` file.

        Returns:
            A new LoadedDataset wrapping the parsed arrays.
        """
        return cls(np.load(BytesIO(data)))

    # ── raw array accessors ──────────────────────────────────────────────────

    def train_images(self) -> NDArray | None:
        """Return the raw training image array, or None if not present.

        Returns:
            Numpy array of shape ``(N, H, W)`` or ``(N, H, W, C)``, or None.
        """
        return self.npz_file.get("train_images")

    def test_images(self) -> NDArray | None:
        """Return the raw test image array, or None if not present.

        Returns:
            Numpy array of shape ``(N, H, W)`` or ``(N, H, W, C)``, or None.
        """
        return self.npz_file.get("test_images")

    def val_images(self) -> NDArray | None:
        """Return the raw validation image array, or None if not present.

        Returns:
            Numpy array of shape ``(N, H, W)`` or ``(N, H, W, C)``, or None.
        """
        return self.npz_file.get("val_images")

    def train_labels(self) -> NDArray | None:
        """Return the raw training label array, or None if not present.

        Returns:
            Numpy array of shape ``(N, 1)`` containing integer class indices, or None.
        """
        return self.npz_file.get("train_labels")

    def test_labels(self) -> NDArray | None:
        """Return the raw test label array, or None if not present.

        Returns:
            Numpy array of shape ``(N, 1)`` containing integer class indices, or None.
        """
        return self.npz_file.get("test_labels")

    def val_labels(self) -> NDArray | None:
        """Return the raw validation label array, or None if not present.

        Returns:
            Numpy array of shape ``(N, 1)`` containing integer class indices, or None.
        """
        return self.npz_file.get("val_labels")

    # ── torch integration ────────────────────────────────────────────────────

    def as_medmnist(
        self,
        split: SPLITS,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        as_rgb: bool = False,
    ) -> "MedMNISTFromBytes":
        """Return a torch Dataset for one split, with optional per-item transforms."""
        return MedMNISTFromBytes(
            self.npz_file,
            split=split,
            transform=transform,
            target_transform=target_transform,
            as_rgb=as_rgb,
        )

    def to_dataloader(
        self,
        split: SPLITS,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        as_rgb: bool = False,
        batch_size: int = 32,
        shuffle: bool | None = None,
        num_workers: int = 0,
    ) -> DataLoader:
        """Return a DataLoader for one split.

        Args:
            split: Which split to load ("train", "val", or "test").
            transform: Per-item image transform (e.g. ToTensor + Normalize).
            target_transform: Per-item label transform.
            as_rgb: Convert grayscale images to 3-channel RGB.
            batch_size: DataLoader batch size.
            shuffle: Defaults to True for "train", False otherwise.
            num_workers: DataLoader worker processes.

        Returns:
            A configured ``torch.utils.data.DataLoader`` for the requested split.
        """
        if shuffle is None:
            shuffle = split == "train"
        ds = self.as_medmnist(split, transform, target_transform, as_rgb)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


class MedMNISTFromBytes(MedMNIST2D):
    """MedMNIST2D loaded from an in-memory npz rather than a file on disk."""

    def __init__(
        self,
        npz_file: NpzFile,
        split: SPLITS,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        as_rgb: bool = False,
    ):
        """Initialize the dataset from an in-memory NpzFile.

        Bypasses ``MedMNIST2D.__init__``, which expects a file on disk, and
        instead reads the split arrays directly from the provided NpzFile.

        Args:
            npz_file: An open numpy NpzFile containing medmnist split arrays.
            split: Which split to expose ("train", "val", or "test").
            transform: Per-item image transform applied in ``__getitem__``.
            target_transform: Per-item label transform applied in ``__getitem__``.
            as_rgb: If True, grayscale images are expanded to 3-channel RGB.
        """
        # Bypass MedMNIST2D.__init__ — it expects a file on disk
        Dataset.__init__(self)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.as_rgb = as_rgb
        self.imgs = npz_file[f"{split}_images"]
        self.labels = npz_file[f"{split}_labels"]

    def __len__(self) -> int:
        """Return the number of samples in this split.

        Returns:
            Integer count of images in the split.
        """
        return self.imgs.shape[0]
