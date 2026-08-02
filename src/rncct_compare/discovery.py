"""Filesystem discovery of run_rncct run folders and case folders.

A "run folder" is any immediate subdirectory of a base directory that has
at least one child directory containing a ``processing_summary.json`` (this
is what distinguishes a run folder from unrelated files/folders that might
sit alongside runs on the NAS, e.g. old comparison PNGs).
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SUMMARY_FILENAME = "processing_summary.json"


def _is_case_dir(path: Path) -> bool:
    return (path / SUMMARY_FILENAME).is_file()


def discover_runs(base_dir: str) -> list[str]:
    base = Path(base_dir)
    if not base.is_dir():
        return []
    runs = []
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        if any(
            _is_case_dir(grandchild)
            for grandchild in child.iterdir()
            if grandchild.is_dir()
        ):
            runs.append(child.name)
    return runs


def list_cases(run_path: str) -> list[str]:
    run = Path(run_path)
    if not run.is_dir():
        return []
    return sorted(
        child.name for child in run.iterdir() if child.is_dir() and _is_case_dir(child)
    )


def shared_cases(run_a_path: str, run_b_path: str) -> list[str]:
    return sorted(set(list_cases(run_a_path)) & set(list_cases(run_b_path)))


@lru_cache(maxsize=512)
def load_summary(run_path: str, case_id: str) -> dict:
    summary_file = Path(run_path) / case_id / SUMMARY_FILENAME
    if not summary_file.is_file():
        return {}
    with open(summary_file, "r") as f:
        return json.load(f)


def stage_dir(run_path: str, case_id: str, stage: str) -> Path:
    return Path(run_path) / case_id / stage


@dataclass(frozen=True)
class CaseContext:
    run_path: str
    case_id: str
    slice_index: int | None = None
