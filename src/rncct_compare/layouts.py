"""Adapters over the on-disk output layouts of run_rncct.

Two layouts exist on disk:

* staged -- ``<case>/00_import/ .. 11_lesion_masks/`` stage folders, with
  ``elapsed_times`` in ``processing_summary.json`` (0.1.dev33 and later).
* flat -- every file directly in ``<case>/``; the summary has no timings.
  Its PNGs that match a staged artifact are mapped (see FlatLayout); its
  volumes are not. Lesion volumes compare across layouts.

The layout is detected from the files, never from the version: version
numbers on disk are not chronological (``1.0.0.post2`` predates
``0.1.dev44``) and some runs have plain names like ``baseline``.

Views and metrics talk to `Case` through artifact keys (`artifacts.py`) and
`CaseSummary`; they never build paths themselves.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

from rncct_compare.artifacts import ARTIFACTS

SUMMARY_FILENAME = "processing_summary.json"


# --------------------------------------------------------------------------
# Layout adapters
# --------------------------------------------------------------------------


class Layout:
    """Maps artifact keys to paths relative to a case folder."""

    name: ClassVar[str]
    relative_paths: ClassVar[dict[str, str]]

    @classmethod
    def detect(cls, case_dir: Path) -> bool:
        raise NotImplementedError

    @classmethod
    def supports(cls, key: str) -> bool:
        return key in cls.relative_paths

    @classmethod
    def path(cls, case_dir: Path, key: str) -> Path | None:
        rel = cls.relative_paths.get(key)
        return case_dir / rel if rel is not None else None


class StagedLayout(Layout):
    name = "staged"
    relative_paths = {a.key: a.staged_path for a in ARTIFACTS}

    @classmethod
    def detect(cls, case_dir: Path) -> bool:
        return (case_dir / "00_import").is_dir()


class FlatLayout(Layout):
    """Pre-stage layout. Only PNGs verified to match a staged artifact are mapped
    (same size, near-identical content on case 1009 of public_v0.1 vs 0.1.dev44).

    Not mapped on purpose: ``ipsi_csfmaskA/B.png`` (staged runs only write the
    mirror CSF-mask montages) and flat-only files such as
    ``template_reg_A_template.png``. Debug PNGs exist only in debug-mode flat
    runs; elsewhere they show the missing-file placeholder.
    """

    name = "flat"
    relative_paths = {
        "rncct_a": "rNCCT_A.png",
        "rncct_b": "rNCCT_B.png",
        "lesion_overlay": "masks_RGB_overlay.png",
        # template registration
        "template_reg_native": "template_reg_B_native.png",
        "template_reg_template_in_native": "template_reg_C_Tlnative.png",
        # brain masking
        "brainmask_eroded_start": "ipsi_noteroded.png",
        "brainmask_masked_a": "ipsi_brainmaskedA.png",
        "brainmask_masked_b": "ipsi_brainmaskedB.png",
        **{
            f"brainmask_im_{frame}": f"IM_{frame}.png"
            for frame in (f"{i:04d}" for i in range(0, 251, 25))
        },
        # mirroring
        "mirror_self": "flipped2self_A_self.png",
        "mirror_mirror": "flipped2self_B_mirror.png",
        "mirror_self_c": "flipped2self_C_self.png",
        "mirror_affine": "flipped2self_D_affinemirror.png",
        "mirror_init": "flipped2self_E_init.png",
        "mirror_axis": "debug_transformed_axis.png",
        "mirror_axis_flipped": "debug_transformed_axis_flipped.png",
        # CSF segmentation and refinement
        "csf_mask_mirror_a": "mirror_csfmaskA.png",
        "csf_mask_mirror_b": "mirror_csfmaskB.png",
        "refined_csf_ipsi_a": "ipsi_refinedcsfmaskA.png",
        "refined_csf_ipsi_b": "ipsi_refinedcsfmaskB.png",
        "refined_csf_mirror_a": "mirror_refinedcsfmaskA.png",
        "refined_csf_mirror_b": "mirror_refinedcsfmaskB.png",
        # smoothing
        **{
            f"smooth_{side}_{part}": f"{side}_smoothed{suffix}.png"
            for side in ("ipsi", "mirror")
            for part, suffix in (
                ("in", "Ain"),
                ("out", "Bsmoothedout"),
                ("mask", "Cmaskin"),
            )
        },
    }

    @classmethod
    def detect(cls, case_dir: Path) -> bool:
        return (case_dir / "rNCCT_A.png").is_file() or (
            case_dir / SUMMARY_FILENAME
        ).is_file()


# Most specific first: a staged case also has a summary at the top level.
LAYOUTS: list[type[Layout]] = [StagedLayout, FlatLayout]


def detect_layout(case_dir: Path) -> type[Layout] | None:
    for layout in LAYOUTS:
        if layout.detect(case_dir):
            return layout
    return None


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseSummary:
    """processing_summary.json, normalized across schema versions."""

    lesion_volumes: dict[str, float]
    elapsed_times: dict[str, float] | None  # None: run predates timing
    raw: dict

    @classmethod
    def from_dict(cls, raw: dict) -> CaseSummary:
        lesion = raw.get("lesion_volumes") or {}
        elapsed = raw.get("elapsed_times")
        return cls(
            lesion_volumes={str(k): float(v) for k, v in lesion.items()},
            elapsed_times=(
                {str(k): float(v) for k, v in elapsed.items()} if elapsed else None
            ),
            raw=raw,
        )


@lru_cache(maxsize=1024)
def _load_summary(summary_file: Path) -> CaseSummary | None:
    if not summary_file.is_file():
        return None
    with open(summary_file) as f:
        return CaseSummary.from_dict(json.load(f))


# --------------------------------------------------------------------------
# Version info parsed from the run folder name
# --------------------------------------------------------------------------

_VERSION_RE = re.compile(
    r"(?P<version>\d+(?:\.\d+)+(?:\.(?:dev|post)\d+)*"
    r"(?:\+g(?P<sha>[0-9a-f]{7,}))?(?:\.d(?P<date>\d{8}))?)$"
)


@dataclass(frozen=True)
class RunVersion:
    version: str | None  # e.g. "0.1.dev44+gd340b33c5.d20261218"
    git_sha: str | None  # e.g. "d340b33c5"
    dirty_date: date | None  # set when built from an uncommitted tree

    @classmethod
    def from_name(cls, name: str) -> RunVersion:
        match = _VERSION_RE.search(name)
        if match is None:
            return cls(None, None, None)
        raw_date = match.group("date")
        dirty = (
            date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:]))
            if raw_date
            else None
        )
        return cls(match.group("version"), match.group("sha"), dirty)


# --------------------------------------------------------------------------
# Run and case
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    run: Run
    case_id: str

    @property
    def path(self) -> Path:
        return self.run.path / self.case_id

    def supports(self, key: str) -> bool:
        return self.run.layout is not None and self.run.layout.supports(key)

    def artifact(self, key: str) -> Path | None:
        """Path of the artifact if this layout has it and the file exists."""
        if self.run.layout is None:
            return None
        path = self.run.layout.path(self.path, key)
        return path if path is not None and path.is_file() else None

    def summary(self) -> CaseSummary | None:
        return _load_summary(self.path / SUMMARY_FILENAME)


@dataclass(frozen=True)
class Run:
    path: Path
    case_ids: tuple[str, ...]
    layout: type[Layout] | None

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def version(self) -> RunVersion:
        return RunVersion.from_name(self.name)

    @property
    def has_timings(self) -> bool:
        return any(
            (s := self.case(c).summary()) is not None and s.elapsed_times is not None
            for c in self.case_ids
        )

    def case(self, case_id: str) -> Case:
        return Case(self, case_id)

    @classmethod
    def load(cls, path: Path) -> Run:
        case_dirs = sorted(
            p for p in path.iterdir() if p.is_dir() and (p / SUMMARY_FILENAME).is_file()
        )
        layout = detect_layout(case_dirs[0]) if case_dirs else None
        return cls(path, tuple(p.name for p in case_dirs), layout)


def discover_runs(base_dir: str | Path) -> list[Run]:
    """Run folders: direct children of base_dir with at least one summarized case."""
    base = Path(base_dir)
    if not base.is_dir():
        return []
    runs = [Run.load(child) for child in sorted(base.iterdir()) if child.is_dir()]
    return [run for run in runs if run.case_ids]


def shared_case_ids(run_a: Run, run_b: Run) -> list[str]:
    return sorted(set(run_a.case_ids) & set(run_b.case_ids))
