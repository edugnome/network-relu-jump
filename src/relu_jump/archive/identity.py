"""Record the source files and runtime used to repeat a measurement.

The inventory covers Python modules, configuration and project metadata. Runtime
details include CPU thread counts and the PyTorch build digest.
"""

import platform
from pathlib import Path
from typing import Any

import torch

from .files import digest, encode, store_new

__all__ = ["digest", "encode", "store_new"]
__all__ += ["new_directory", "source_hashes", "runtime_identity"]


def new_directory(path: Path) -> None:
    """Create the parent directories and require a new output directory."""
    path.mkdir(parents=True, exist_ok=False)


def _inventory(package: Path) -> dict[str, str]:
    """Hash package Python sources and direct configuration files by relative path."""
    files = list(package.rglob("*.py"))
    files.extend(f for f in (package / "config").glob("*") if f.is_file())
    return {f.relative_to(package).as_posix(): digest(f.read_bytes()) for f in files}


def source_hashes(root: Path) -> dict[str, str]:
    """Compare the declared and imported packages by relative path and content.

    Return the matching digests together with the digest of pyproject.toml.
    """
    declared = _inventory(root / "src/relu_jump")
    if not declared or declared != _inventory(Path(__file__).resolve().parents[1]):
        raise ValueError("executing package differs from declared source root")

    return {
        **{"src/relu_jump/" + name: sha for name, sha in declared.items()},
        "pyproject.toml": digest((root / "pyproject.toml").read_bytes()),
    }


def runtime_identity() -> dict[str, Any]:
    """Describe CPU FP64 execution, thread counts and the installed torch build."""
    identity: dict[str, Any] = dict(
        python_version=platform.python_version(), torch_version=str(torch.__version__)
    )
    identity["implementation"] = platform.python_implementation()

    identity.update(system=platform.system(), machine=platform.machine())
    identity.update(device="cpu", dtype="float64")

    identity.update(
        num_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
    )

    identity["torch_build_sha256"] = digest(torch.__config__.show().encode())
    return identity
