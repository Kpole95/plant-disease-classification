"""Restore DVC-tracked artifacts through the DVC Python API."""

from pathlib import Path

from dvc.exceptions import DvcException
from dvc.repo import Repo


def pull_artifacts(target: str, remote: str) -> bool:
    """Pull a DVC target from a remote; return False when it is unavailable."""
    if not Path(target).is_file():
        print(f"DVC pointer {target} not found, skipping pull.")
        return False

    try:
        with Repo() as repo:
            repo.pull(targets=[target], remote=remote)
    except DvcException as error:
        print(f"DVC pull of {target} from '{remote}' failed: {error}")
        return False

    return True
