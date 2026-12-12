"""LightningDataModule serving the split image folders."""

from pathlib import Path

import lightning.pytorch as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


def build_eval_transform(image_size: int) -> transforms.Compose:
    """Resize and convert to a [0, 1] tensor; normalization lives in the model."""
    return transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    )


def build_train_transform(data_config: DictConfig) -> transforms.Compose:
    """Evaluation transform plus light geometric augmentation."""
    augmentation = data_config.augmentation
    return transforms.Compose(
        [
            transforms.Resize((data_config.image_size, data_config.image_size)),
            transforms.RandomHorizontalFlip(augmentation.horizontal_flip_prob),
            transforms.RandomRotation(augmentation.rotation_degrees),
            transforms.ToTensor(),
        ]
    )


class PlantDiseaseDataModule(pl.LightningDataModule):
    """Loads train/val/test folders created by the prepare step."""

    def __init__(self, data_config: DictConfig):
        super().__init__()
        self.data_config = data_config
        self.processed_dir = Path(data_config.processed_dir)
        self.datasets: dict[str, ImageFolder] = {}

    @property
    def class_names(self) -> list[str]:
        """Class names in label-index order."""
        return self.datasets["train"].classes

    def setup(self, stage: str | None = None) -> None:
        eval_transform = build_eval_transform(self.data_config.image_size)
        self.datasets = {
            "train": ImageFolder(
                self.processed_dir / "train",
                transform=build_train_transform(self.data_config),
            ),
            "val": ImageFolder(self.processed_dir / "val", transform=eval_transform),
            "test": ImageFolder(self.processed_dir / "test", transform=eval_transform),
        }

    def _loader(self, split_name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            self.datasets[split_name],
            batch_size=self.data_config.batch_size,
            shuffle=shuffle,
            num_workers=self.data_config.num_workers,
            persistent_workers=self.data_config.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", shuffle=False)
