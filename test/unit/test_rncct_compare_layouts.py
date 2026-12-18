"""Layout adapters, views and metrics of the run comparison viewer."""

import json
from io import BytesIO
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

from rncct_compare.artifacts import ARTIFACTS, ARTIFACTS_BY_KEY, ArtifactKind
from rncct_compare.layouts import (
    FlatLayout,
    Run,
    RunVersion,
    StagedLayout,
    discover_runs,
    shared_case_ids,
)
from rncct_compare.metrics import METRICS_BY_ID
from rncct_compare.rendering import load_nifti_slice, nifti_slice_count
from rncct_compare.views import VIEWS_BY_ID


def _summary(lesion: dict, elapsed: dict | None = None) -> dict:
    out = {"thin2thick": True, "lesion_volumes": lesion}
    if elapsed is not None:
        out["elapsed_times"] = elapsed
    return out


def _png(path: Path, color=(200, 0, 0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)


def _volume(path: Path, n_slices: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.arange(n_slices * 6 * 7, dtype=np.int16).reshape(n_slices, 6, 7)
    sitk.WriteImage(sitk.GetImageFromArray(arr), str(path))


@pytest.fixture
def base(tmp_path: Path) -> Path:
    """Two runs, one per layout, sharing case 1009; plus a run with no summaries."""
    flat = tmp_path / "baseline" / "1009"
    flat.mkdir(parents=True)
    (flat / "processing_summary.json").write_text(
        json.dumps(_summary({"1.00": 364.5, "4.90": 100.5}))
    )
    _png(flat / "rNCCT_A.png")
    _png(flat / "rNCCT_B.png")
    _volume(flat / "pct_depression.nii")  # flat-only file, deliberately unmapped

    staged_run = tmp_path / "0.1.dev44+gd340b33c5.d20261218"
    for case_id in ("1009", "0020"):
        case = staged_run / case_id
        (case / "00_import").mkdir(parents=True)
        (case / "processing_summary.json").write_text(
            json.dumps(
                _summary(
                    {"1.00": 360.0, "4.90": 98.0}, {"import": 7.5, "mirroring": 84.0}
                )
            )
        )
        _png(case / "10_depression_rgb" / "rNCCT_A.png", color=(0, 200, 0))
        _volume(case / "09_ratio" / "pct_depression.nii.gz")

    # a half-finished case (no summary) and a run with nothing usable
    (staged_run / "README.txt" / "00_import").mkdir(parents=True)
    (tmp_path / "empty_run" / "1009").mkdir(parents=True)
    return tmp_path


def test_discover_runs_detects_layouts_and_skips_unusable(base):
    runs = {r.name: r for r in discover_runs(base)}
    assert set(runs) == {"baseline", "0.1.dev44+gd340b33c5.d20261218"}
    assert runs["baseline"].layout is FlatLayout
    staged = runs["0.1.dev44+gd340b33c5.d20261218"]
    assert staged.layout is StagedLayout
    assert staged.case_ids == ("0020", "1009")  # README.txt has no summary
    assert shared_case_ids(runs["baseline"], staged) == ["1009"]


def test_artifact_resolution(base):
    flat = Run.load(base / "baseline").case("1009")
    staged = Run.load(base / "0.1.dev44+gd340b33c5.d20261218").case("1009")

    assert flat.artifact("rncct_a") == base / "baseline/1009/rNCCT_A.png"
    assert not flat.supports("pct_depression")
    assert flat.artifact("pct_depression") is None

    assert staged.supports("pct_depression")
    assert staged.artifact("pct_depression").name == "pct_depression.nii.gz"
    # supported by the layout but not written for this case
    assert staged.supports("rncct_b") and staged.artifact("rncct_b") is None


def test_summary_normalization(base):
    flat = Run.load(base / "baseline")
    staged = Run.load(base / "0.1.dev44+gd340b33c5.d20261218")
    assert flat.case("1009").summary().elapsed_times is None
    assert not flat.has_timings
    assert staged.case("1009").summary().elapsed_times["mirroring"] == 84.0
    assert staged.has_timings


def test_metrics_availability_and_extraction(base):
    flat = Run.load(base / "baseline")
    staged = Run.load(base / "0.1.dev44+gd340b33c5.d20261218")
    lesion, mirroring = (
        METRICS_BY_ID["lesion_volume_4.9"],
        METRICS_BY_ID["elapsed_mirroring"],
    )

    assert lesion.available(flat) and lesion.available(staged)
    assert lesion.extract(flat.case("1009").summary()) == 100.5
    assert not mirroring.available(flat) and mirroring.available(staged)
    assert mirroring.extract(flat.case("1009").summary()) is None
    assert METRICS_BY_ID["elapsed_total"].extract(staged.case("1009").summary()) == 91.5


def test_views_offered_by_layout(base):
    flat = Run.load(base / "baseline")
    staged = Run.load(base / "0.1.dev44+gd340b33c5.d20261218")
    flat_views = {v.id for v in VIEWS_BY_ID.values() if v.supported_by(flat)}
    assert flat_views == set(FlatLayout.relative_paths)
    assert {"rncct_a", "mirror_mirror", "smooth_ipsi_out"} <= flat_views
    # flat volumes and the ipsi CSF-mask montages have no staged counterpart
    assert "pct_depression" not in flat_views
    assert "input_ct" not in flat_views
    assert all(
        ARTIFACTS_BY_KEY[k].kind is ArtifactKind.PNG for k in FlatLayout.relative_paths
    )
    assert all(v.supported_by(staged) for v in VIEWS_BY_ID.values())


def test_view_rendering_and_missing_file(base):
    staged = Run.load(base / "0.1.dev44+gd340b33c5.d20261218").case("1009")
    png = VIEWS_BY_ID["rncct_a"].render(staged, None)
    assert (
        png
        == (base / staged.run.name / "1009/10_depression_rgb/rNCCT_A.png").read_bytes()
    )
    assert Image.open(BytesIO(png)).getpixel((0, 0)) == (0, 200, 0)

    view = VIEWS_BY_ID["pct_depression"]
    assert view.sliceable
    assert nifti_slice_count(view.volume_path(staged)) == 5
    assert view.render(staged, 2).size == (7, 6)

    placeholder = VIEWS_BY_ID["rncct_b"].render(staged, None)  # file not written
    assert placeholder.size == (360, 240)


def test_rgb_volume_slice(tmp_path):
    rgb = np.zeros((3, 4, 5, 3), dtype=np.uint8)
    rgb[1, ..., 0] = 255
    path = tmp_path / "rgb.nii"
    sitk.WriteImage(sitk.GetImageFromArray(rgb, isVector=True), str(path))
    img = load_nifti_slice(path, 1)
    assert img.mode == "RGB" and img.getpixel((0, 0)) == (255, 0, 0)


def test_every_png_and_volume_artifact_has_a_view():
    viewable = {a.key for a in ARTIFACTS if a.kind is not ArtifactKind.TRANSFORM}
    assert viewable == set(VIEWS_BY_ID)


@pytest.mark.parametrize(
    "name, version, sha, dirty",
    [
        (
            "0.1.dev44+gd340b33c5.d20261218",
            "0.1.dev44+gd340b33c5.d20261218",
            "d340b33c5",
            date(2026, 12, 18),
        ),
        (
            "august2_2026_0.1.dev39+gac0a3f494",
            "0.1.dev39+gac0a3f494",
            "ac0a3f494",
            None,
        ),
        (
            "1.0.0.post2+ge3e8606fc.d20260110",
            "1.0.0.post2+ge3e8606fc.d20260110",
            "e3e8606fc",
            date(2026, 1, 10),
        ),
        ("public_v0.1", "0.1", None, None),
        ("baseline", None, None, None),
    ],
)
def test_run_version_from_name(name, version, sha, dirty):
    v = RunVersion.from_name(name)
    assert (v.version, v.git_sha, v.dirty_date) == (version, sha, dirty)
