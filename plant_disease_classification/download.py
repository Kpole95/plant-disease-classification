"""Download PlantVillage leaf images from the public GitHub repository."""

import shutil
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import mkdtemp

from omegaconf import DictConfig


def _make_writable_and_retry(
    function: Callable[[str], None], path: str, _: BaseException
) -> None:
    """Allow cleanup of read-only Git object files on Windows."""
    Path(path).chmod(stat.S_IWRITE)
    function(path)


def _run_git(arguments: list[str], working_dir: Path | None = None) -> None:
    """Run a Git command and raise a readable error if Git is missing."""
    try:
        subprocess.run(["git", *arguments], cwd=working_dir, check=True)
    except FileNotFoundError as error:
        raise RuntimeError("Git is required to download the dataset") from error


def missing_classes(data_config: DictConfig) -> list[str]:
    """Return configured classes that are not yet present in the raw directory."""
    raw_dir = Path(data_config.raw_dir)
    return [
        class_name
        for class_name in data_config.classes
        if not (raw_dir / class_name).is_dir()
    ]


def download_data(data_config: DictConfig) -> Path:
    """Fetch only the configured class folders with a sparse, shallow Git clone."""
    raw_dir = Path(data_config.raw_dir)
    classes_to_fetch = missing_classes(data_config)

    if not classes_to_fetch:
        print(f"All {len(data_config.classes)} classes already in {raw_dir}.")
        return raw_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    sparse_paths = [
        f"/{data_config.source.subdir}/{class_name}/" for class_name in classes_to_fetch
    ]

    temporary_dir = Path(mkdtemp())
    try:
        clone_dir = temporary_dir / "source"
        print(f"Downloading {len(classes_to_fetch)} classes from GitHub...")
        _run_git(
            [
                "clone",
                "--depth=1",
                "--filter=blob:none",
                "--no-checkout",
                data_config.source.repo_url,
                str(clone_dir),
            ]
        )
        _run_git(["sparse-checkout", "set", "--no-cone", *sparse_paths], clone_dir)
        _run_git(["checkout"], clone_dir)

        for class_name in classes_to_fetch:
            source_dir = clone_dir / data_config.source.subdir / class_name
            shutil.move(str(source_dir), str(raw_dir / class_name))
    finally:
        shutil.rmtree(temporary_dir, onexc=_make_writable_and_retry)

    print(f"Dataset downloaded to {raw_dir}.")
    return raw_dir
