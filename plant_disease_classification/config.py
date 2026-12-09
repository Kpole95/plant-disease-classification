"""Hydra configuration loading through the Compose API."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from plant_disease_classification.constants import CONFIG_NAME

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_DIR_CANDIDATES = (
    PACKAGE_DIR.parent / "configs",
    PACKAGE_DIR / "configs",
)


def find_config_dir() -> Path:
    """Return the repository configs directory, or the copy bundled in the wheel."""
    for candidate in CONFIG_DIR_CANDIDATES:
        if (candidate / f"{CONFIG_NAME}.yaml").is_file():
            return candidate
    raise FileNotFoundError("Hydra configs directory was not found")


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Compose the project configuration with optional Hydra overrides."""
    with initialize_config_dir(version_base=None, config_dir=str(find_config_dir())):
        return compose(config_name=CONFIG_NAME, overrides=overrides or [])
