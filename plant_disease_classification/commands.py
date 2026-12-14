"""Single command-line entry point: Fire commands with Hydra Compose configs."""

from pathlib import Path

from fire import Fire
from omegaconf import DictConfig

from plant_disease_classification.config import load_config
from plant_disease_classification.constants import SPLIT_NAMES
from plant_disease_classification.download import download_data
from plant_disease_classification.dvc_utils import pull_artifacts
from plant_disease_classification.prepare import prepare_data
from plant_disease_classification.train import train_model


def _processed_data_ready(config: DictConfig) -> bool:
    processed_dir = Path(config.data.processed_dir)
    return all((processed_dir / split).is_dir() for split in SPLIT_NAMES)


def ensure_data(config: DictConfig) -> None:
    """Restore processed data with DVC, falling back to the public source."""
    if _processed_data_ready(config):
        return
    pull_artifacts(config.data.dvc.target, config.data.dvc.remote)
    if not _processed_data_ready(config):
        download_data(config.data)
        prepare_data(config.data, config.seed)


def download(*overrides: str) -> None:
    """Download the raw PlantVillage images for the configured classes."""
    download_data(load_config(list(overrides)).data)


def prepare(*overrides: str) -> None:
    """Download if needed and build the train/val/test split."""
    config = load_config(list(overrides))
    download_data(config.data)
    prepare_data(config.data, config.seed)


def train(*overrides: str) -> None:
    """Train the model and test the best checkpoint. Accepts Hydra overrides."""
    config = load_config(list(overrides))
    ensure_data(config)
    print(train_model(config))


def main() -> None:
    """Expose the project commands through Fire."""
    Fire({"download": download, "prepare": prepare, "train": train})


if __name__ == "__main__":
    main()
