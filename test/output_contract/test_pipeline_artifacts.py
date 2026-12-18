import json
from pathlib import Path
import numpy as np
import pytest
import SimpleITK as sitk

STAGE_DIRS = [
    "00_import",
    "01_standard_orientation",
    "02_downsample",
    "03_template_reg",
    "04_brainmasking",
    "05_mirroring",
    "06_csf_seg",
    "07_refine_csf_mask",
    "08_smooth",
    "09_ratio",
    "10_depression_rgb",
    "11_lesion_masks",
    "12_csf_check",
]

KEY_FILES = [
    "processing_summary.json",
    "00_import/input_nifti.nii.gz",
    "01_standard_orientation/input_lps.nii.gz",
    "01_standard_orientation/input_lps_centered.nii.gz",
    "03_template_reg/N2T.txt",
    "03_template_reg/T2N.txt",
    "04_brainmasking/ipsi_icv_mask.nii.gz",
    "04_brainmasking/ipsi_csf_prob.nii.gz",
    "05_mirroring/flipped_brain.nii",
    "06_csf_seg/mirror_csf_prob.nii.gz",
    "07_refine_csf_mask/ipsi_refined_tissue_mask.nii.gz",
    "07_refine_csf_mask/mirror_refined_tissue_mask.nii.gz",
    "08_smooth/ipsi_smoothed.nii.gz",
    "08_smooth/mirror_smoothed.nii.gz",
    "09_ratio/pct_depression.nii.gz",
    "10_depression_rgb/rncct_rgb.nii",
    "11_lesion_masks/masks_RGB_overlay.png",
    "12_csf_check/csf_check.json",
    "12_csf_check/one_sided_csf.nii.gz",
]


@pytest.mark.parametrize("stage", STAGE_DIRS)
def test_stage_directory_exists(pipeline_output: Path, stage: str) -> None:
    assert (pipeline_output / stage).is_dir(), f"Stage directory missing: {stage}"


def test_coordinate_system_match(pipeline_output: Path) -> None:
    reference = sitk.ReadImage(
        str(pipeline_output / "00_import" / "input_nifti.nii.gz")
    )
    output = sitk.ReadImage(str(pipeline_output / "09_ratio" / "pct_depression.nii.gz"))
    output_json = json.loads((pipeline_output / "processing_summary.json").read_text())

    # directions must match, also true with gantry tilt
    assert np.allclose(output.GetDirection(), reference.GetDirection(), atol=1e-6), (
        f"09_ratio/pct_depression.nii.gz: direction mismatch\n  got:      {output.GetDirection()}\n  expected: {reference.GetDirection()}"
    )

    # depending on input slice thickness and thin2thick input setting, the origin and spacing may differ from the input, but we can make a few
    # non exhaustive sanity checks.

    # if thin2thick is False, the origin and spacing should match the input
    if not output_json.get("thin2thick", False):
        assert np.allclose(output.GetOrigin(), reference.GetOrigin(), atol=1e-6), (
            f"09_ratio/pct_depression.nii.gz: origin mismatch\n  got:      {output.GetOrigin()}\n  expected: {reference.GetOrigin()}"
        )
        assert np.allclose(output.GetSpacing(), reference.GetSpacing(), atol=1e-6), (
            f"09_ratio/pct_depression.nii.gz: spacing mismatch\n  got:      {output.GetSpacing()}\n  expected: {reference.GetSpacing()}"
        )

    else:
        # the spacing should be an integer multiple of the input spacing in z and identical in x and y.
        input_spacing = reference.GetSpacing()
        output_spacing = output.GetSpacing()
        assert np.allclose(output_spacing[0], input_spacing[0], atol=1e-6), (
            f"09_ratio/pct_depression.nii.gz: spacing mismatch in x\n  got:      {output_spacing[0]}\n  expected: {input_spacing[0]}"
        )
        assert np.allclose(output_spacing[1], input_spacing[1], atol=1e-6), (
            f"09_ratio/pct_depression.nii.gz: spacing mismatch in y\n  got:      {output_spacing[1]}\n  expected: {input_spacing[1]}"
        )
        assert np.allclose(
            output_spacing[2] / input_spacing[2],
            round(output_spacing[2] / input_spacing[2]),
        ), (
            f"09_ratio/pct_depression.nii.gz: spacing mismatch in z\n  got:      {output_spacing[2]}\n  expected multiple of: {input_spacing[2]}"
        )

        # the new origin should be on the line of the input origin and direction vector
        input_origin = reference.GetOrigin()
        output_origin = output.GetOrigin()
        direction_vec_z = np.reshape(reference.GetDirection(), (3, 3), order="F")[
            :, 2
        ]  # direction vector in z
        # check if the output origin lies on the line defined by input origin and direction vector
        vec = np.array(output_origin) - np.array(input_origin)
        cross_prod = np.cross(vec, direction_vec_z)
        assert np.allclose(cross_prod, 0, atol=1e-6), (
            f"09_ratio/pct_depression.nii.gz: origin mismatch\n  got:      {output_origin}\n  expected to lie on line defined by input origin and direction {input_origin}, {direction_vec_z}"
        )
        # the distance from the input origin to the output origin should be less than half the output spacing since the output origin is defined as the midpoint of the lowest averaging slab
        distance = np.linalg.norm(vec)
        assert distance <= output_spacing[2] / 2, (
            f"09_ratio/pct_depression.nii.gz: origin mismatch\n  got:      {output_origin}\n  expected to be within half the output spacing {output_spacing[2] / 2} from input origin {input_origin}"
        )


@pytest.mark.parametrize("rel_path", KEY_FILES)
def test_output_file_exists_and_nonempty(pipeline_output: Path, rel_path: str) -> None:
    p = pipeline_output / rel_path
    assert p.exists(), f"Missing: {rel_path}"
    assert p.stat().st_size > 0, f"Empty file: {rel_path}"


def test_summary_json_structure(pipeline_output: Path) -> None:
    summary_path = pipeline_output / "processing_summary.json"
    data = json.loads(summary_path.read_text())

    for key in (
        "input",
        "output",
        "lesion_volumes",
        "elapsed_times",
        "segmentation_model",
        "csf_check",
    ):
        assert key in data, f"Missing key in summary: {key}"


def test_summary_elapsed_times(pipeline_output: Path) -> None:
    data = json.loads((pipeline_output / "processing_summary.json").read_text())
    elapsed = data["elapsed_times"]

    assert len(elapsed) > 0, "elapsed_times is empty"
    for stage, t in elapsed.items():
        assert isinstance(t, (int, float)), f"elapsed_times[{stage}] is not numeric"
