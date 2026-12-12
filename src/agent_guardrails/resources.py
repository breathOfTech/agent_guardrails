"""Paths to read-only resources packaged with the library."""

from __future__ import annotations

from filecmp import cmp
from importlib.resources import files
from pathlib import Path


def default_config_path() -> Path:
    return Path(str(files("agent_guardrails.defaults").joinpath("guardrails.yaml")))


def with_packaged_base(*agent_files: str | Path) -> tuple[str | Path, ...]:
    """Prepend the packaged base, accepting an identical first file from older callers."""
    baseline = default_config_path()
    if agent_files:
        first = Path(agent_files[0]).expanduser()
        if first.is_file() and cmp(baseline, first, shallow=False):
            agent_files = agent_files[1:]
    return (baseline, *agent_files)
