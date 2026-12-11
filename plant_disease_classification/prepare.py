"""Create a stratified train/validation/test split of the raw images."""

import random
import shutil
from pathlib import Path

from omegaconf import DictConfig

from plant_disease_classification.constants import IMAGE_EXTENSIONS, SPLIT_NAMES


def list_images(class_dir: Path) -> list[Path]:
    """Return image files of one class in a deterministic order."""
    return sorted(
        path for path in class_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_files(
    files: list[Path], train_fraction: float, val_fraction: float
) -> dict[str, list[Path]]:
    """Split a shuffled file list into the three dataset parts."""
    train_end = int(len(files) * train_fraction)
    val_end = train_end + int(len(files) * val_fraction)
    return dict(
        zip(
            SPLIT_NAMES,
            (files[:train_end], files[train_end:val_end], files[val_end:]),
            strict=True,
        )
    )


def prepare_data(data_config: DictConfig, seed: int) -> dict[str, int]:
    """Copy a per-class subsample of raw images into split folders."""
    raw_dir = Path(data_config.raw_dir)
    processed_dir = Path(data_config.processed_dir)

    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    generator = random.Random(seed)
    counts = dict.fromkeys(SPLIT_NAMES, 0)

    for class_name in data_config.classes:
        files = list_images(raw_dir / class_name)
        if not files:
            raise FileNotFoundError(f"No images found for class {class_name}")

        generator.shuffle(files)
        files = files[: data_config.max_images_per_class]
        parts = split_files(
            files,
            data_config.split_fractions.train,
            data_config.split_fractions.val,
        )

        for split_name, split_paths in parts.items():
            target_dir = processed_dir / split_name / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for image_path in split_paths:
                shutil.copy2(image_path, target_dir / image_path.name)
            counts[split_name] += len(split_paths)

    print(f"Prepared splits in {processed_dir}: {counts}")
    return counts
