"""Single command-line entry point: Fire commands with Hydra Compose configs."""

from pathlib import Path

from fire import Fire
from omegaconf import DictConfig

from plant_disease_classification.config import load_config
from plant_disease_classification.constants import SPLIT_NAMES
from plant_disease_classification.download import download_data
from plant_disease_classification.dvc_utils import pull_artifacts
from plant_disease_classification.export import build_triton_repository, export_onnx
from plant_disease_classification.infer import (
    onnx_predictor,
    run_inference,
    triton_predictor,
)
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


def ensure_model(config: DictConfig) -> None:
    """Restore model artifacts with DVC, exporting ONNX if only a checkpoint exists."""
    export_config = config.export
    if not Path(export_config.onnx_path).is_file():
        pull_artifacts(export_config.dvc.target, export_config.dvc.remote)
    if not Path(export_config.onnx_path).is_file():
        if not Path(export_config.checkpoint_path).is_file():
            raise FileNotFoundError(
                "No trained model found. Run 'plant-disease train' first."
            )
        export_onnx(config)


def download(*overrides: str) -> None:
    """Download the raw PlantVillage images for the configured classes."""
    download_data(load_config(list(overrides)).data)


def prepare(*overrides: str) -> None:
    """Download if needed and build the train/val/test split."""
    config = load_config(list(overrides))
    download_data(config.data)
    prepare_data(config.data, config.seed)


def train(*overrides: str) -> None:
    """Train the model, test the best checkpoint and export it to ONNX."""
    config = load_config(list(overrides))
    ensure_data(config)
    print(train_model(config))
    export_onnx(config)


def export(*overrides: str) -> None:
    """Export the best checkpoint to ONNX and build the Triton model repository."""
    config = load_config(list(overrides))
    if not Path(config.export.checkpoint_path).is_file():
        pull_artifacts(config.export.dvc.target, config.export.dvc.remote)
    export_onnx(config)
    build_triton_repository(config)


def triton_infer(images: str | None = None, *overrides: str) -> None:
    """Classify images by sending them to a running Triton server."""
    config = load_config(list(overrides))
    if images is None:
        ensure_data(config)
    images_path = Path(images or config.inference.images_dir)
    predictor = triton_predictor(
        config.inference.triton_url, config.export.triton.model_name
    )
    run_inference(config, images_path, predictor)


def infer(images: str | None = None, *overrides: str) -> None:
    """Classify images locally with ONNX Runtime (default: the test split)."""
    config = load_config(list(overrides))
    ensure_model(config)
    if images is None:
        ensure_data(config)
    images_path = Path(images or config.inference.images_dir)
    run_inference(config, images_path, onnx_predictor(Path(config.export.onnx_path)))


def main() -> None:
    """Expose the project commands through Fire."""
    Fire(
        {
            "download": download,
            "prepare": prepare,
            "train": train,
            "export": export,
            "infer": infer,
            "triton_infer": triton_infer,
        }
    )


if __name__ == "__main__":
    main()
