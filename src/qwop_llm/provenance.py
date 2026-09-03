"""Reproducibility metadata for frozen-controller experiments.

Git identity alone is insufficient when a run is launched from a dirty tree.
The FSM runner therefore copies the exact small set of Python/schema files on
its execution path and records content hashes for those files plus the bundled
game.  This module is pure filesystem/subprocess bookkeeping; it never imports
or constructs the browser environment.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


PROVENANCE_VERSION = 1

# Only files whose behavior can affect a frozen FSM episode belong in the
# comparison cohort.  The larger runtime snapshot below also captures CLI and
# outer-loop tooling for reconstruction, but editing those files must not make
# otherwise identical controller runs incomparable.
FSM_EXECUTION_SOURCE_PATHS: tuple[str, ...] = (
    "src/qwop_llm/config.py",
    "src/qwop_llm/controller_schema.json",
    "src/qwop_llm/environment.py",
    "src/qwop_llm/fsm.py",
    "src/qwop_llm/fsm_runner.py",
    "src/qwop_llm/recorder.py",
    "src/qwop_llm/state_features.py",
)

RUNTIME_SOURCE_PATHS: tuple[str, ...] = (
    "main.py",
    "requirements.txt",
    "src/qwop_llm/__init__.py",
    "src/qwop_llm/codex_fsm_workflow.py",
    "src/qwop_llm/config.py",
    "src/qwop_llm/controller_schema.json",
    "src/qwop_llm/demo_analysis.py",
    "src/qwop_llm/environment.py",
    "src/qwop_llm/experiment_ledger.py",
    "src/qwop_llm/expert_runner.py",
    "src/qwop_llm/fsm.py",
    "src/qwop_llm/fsm_runner.py",
    "src/qwop_llm/legacy_policy.py",
    "src/qwop_llm/population.py",
    "src/qwop_llm/provenance.py",
    "src/qwop_llm/recorder.py",
    "src/qwop_llm/state_features.py",
    "src/qwop_llm/thinker_protocol.py",
    "prompts/fsm_thinker_v1.txt",
    "schemas/thinker_proposal_v1.json",
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256_bytes(encoded)


def _file_hashes(root: Path, relative_paths: list[str]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in sorted(relative_paths):
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"required provenance file is missing: {relative}")
        hashes[relative] = sha256_bytes(path.read_bytes())
    return hashes


def _git_output(root: Path, *args: str) -> bytes | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=False,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def collect_fsm_execution_provenance(
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Hash only the frozen-controller execution semantics.

    Outer-loop authoring, ledger, prompt, and reporting files intentionally do
    not participate in this bundle.  It is the compatibility boundary for
    replaying persisted observations through the current FSM interpreter.
    """

    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    hashes = _file_hashes(root, list(FSM_EXECUTION_SOURCE_PATHS))
    return {
        "fsm_execution_files": hashes,
        "fsm_execution_bundle_sha256": canonical_sha256(hashes),
    }


def collect_source_provenance(repo_root: Path | None = None) -> dict[str, Any]:
    """Describe the exact runtime and game bytes available to a future run."""

    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    runtime_hashes = _file_hashes(root, list(RUNTIME_SOURCE_PATHS))
    fsm_execution = collect_fsm_execution_provenance(root)
    fsm_execution_hashes = fsm_execution["fsm_execution_files"]
    game_paths = [
        path.relative_to(root).as_posix()
        for path in (root / "game").rglob("*")
        if path.is_file()
    ]
    game_hashes = _file_hashes(root, game_paths)

    commit_bytes = _git_output(root, "rev-parse", "HEAD")
    status_bytes = _git_output(
        root, "status", "--porcelain=v1", "--untracked-files=all"
    )
    commit = commit_bytes.decode("ascii", errors="replace").strip() if commit_bytes else None
    git_status = status_bytes or b""

    package_versions: dict[str, str | None] = {}
    for package in ("httpx", "numpy", "Pillow", "pytest", "selenium"):
        try:
            package_versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            package_versions[package] = None

    return {
        "provenance_version": PROVENANCE_VERSION,
        "git": {
            "commit": commit,
            "dirty": bool(git_status.strip()) if status_bytes is not None else None,
            "status_sha256": sha256_bytes(git_status) if status_bytes is not None else None,
            "status_available": status_bytes is not None,
        },
        "runtime_files": runtime_hashes,
        "runtime_bundle_sha256": canonical_sha256(runtime_hashes),
        "fsm_execution_files": fsm_execution_hashes,
        "fsm_execution_bundle_sha256": fsm_execution[
            "fsm_execution_bundle_sha256"
        ],
        "game_files": game_hashes,
        "game_bundle_sha256": canonical_sha256(game_hashes),
        "python": {
            "version": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "packages": package_versions,
    }


def snapshot_runtime_source(
    destination: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Copy exact runtime source bytes and return their provenance manifest."""

    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    if destination.exists():
        raise FileExistsError(f"source snapshot already exists: {destination}")
    destination.mkdir(parents=True)
    for relative in RUNTIME_SOURCE_PATHS:
        source = root / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    provenance = collect_source_provenance(root)
    snapshot_hashes = _file_hashes(destination, list(RUNTIME_SOURCE_PATHS))
    if snapshot_hashes != provenance["runtime_files"]:
        raise RuntimeError("runtime source changed while its snapshot was created")
    return provenance


__all__ = [
    "FSM_EXECUTION_SOURCE_PATHS",
    "PROVENANCE_VERSION",
    "RUNTIME_SOURCE_PATHS",
    "canonical_sha256",
    "collect_fsm_execution_provenance",
    "collect_source_provenance",
    "sha256_bytes",
    "snapshot_runtime_source",
]
