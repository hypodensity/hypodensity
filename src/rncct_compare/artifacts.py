"""Named outputs ("artifacts") of a run_rncct case.

Every file the staged layout writes has an entry here, keyed by a stable name.
Layout adapters (`layouts.py`) map these keys to files on disk; views and
metrics only ever refer to keys, never to paths.

`staged_path` is the file's location relative to the case folder in the
staged layout (`00_import/` .. `12_csf_check/`). Older layouts map a
subset of keys in their adapter.
"""

from dataclasses import dataclass
from enum import Enum


class ArtifactKind(str, Enum):
    PNG = "png"  # pre-rendered image
    VOLUME = "volume"  # .nii/.nii.gz/.mha, sliceable
    TRANSFORM = "transform"  # elastix parameter file (text)


@dataclass(frozen=True)
class Artifact:
    key: str
    label: str
    kind: ArtifactKind
    staged_path: str


def _png(key: str, label: str, path: str) -> Artifact:
    return Artifact(key, label, ArtifactKind.PNG, path)


def _vol(key: str, label: str, path: str) -> Artifact:
    return Artifact(key, label, ArtifactKind.VOLUME, path)


def _xfm(key: str, label: str, path: str) -> Artifact:
    return Artifact(key, label, ArtifactKind.TRANSFORM, path)


_BRAINMASK_MONTAGE_FRAMES = [f"{i:04d}" for i in range(0, 251, 25)]

ARTIFACTS: list[Artifact] = [
    # 00 import
    _vol("input_ct", "Input CT", "00_import/input_nifti.nii.gz"),
    # 01 standard orientation
    _vol("input_lps", "Input CT (LPS)", "01_standard_orientation/input_lps.nii.gz"),
    _vol(
        "input_lps_centered",
        "Input CT (LPS, centered)",
        "01_standard_orientation/input_lps_centered.nii.gz",
    ),
    # 02 downsample (only written for some inputs)
    _vol("downsampled", "Downsampled CT", "02_downsample/downsampled.nii.gz"),
    # 03 template registration
    _png("template_reg_native", "Template reg: native", "03_template_reg/A_native.png"),
    _png(
        "template_reg_template_in_native",
        "Template reg: template in native",
        "03_template_reg/B_Tlnative.png",
    ),
    _xfm("xfm_native_to_template", "Native → template", "03_template_reg/N2T.txt"),
    _xfm("xfm_template_to_native", "Template → native", "03_template_reg/T2N.txt"),
    # 04 brain masking
    _png(
        "brainmask_eroded_start",
        "Brain mask: eroded start",
        "04_brainmasking/A_eroded_start.png",
    ),
    _png(
        "brainmask_masked_a",
        "Brain mask: masked A",
        "04_brainmasking/B_brainmaskedA.png",
    ),
    _png(
        "brainmask_masked_b",
        "Brain mask: masked B",
        "04_brainmasking/C_brainmaskedB.png",
    ),
    *[
        _png(
            f"brainmask_im_{frame}",
            f"Brain mask: frame {frame}",
            f"04_brainmasking/IM_{frame}.png",
        )
        for frame in _BRAINMASK_MONTAGE_FRAMES
    ],
    _vol(
        "brainmask_dbg_out",
        "Brain mask: debug output",
        "04_brainmasking/dbgmaskout.mha",
    ),
    _vol(
        "brainmask_distance",
        "Brain mask: distance map",
        "04_brainmasking/mask_distance.mha",
    ),
    _vol("brainmask_sigmoid", "Brain mask: sigmoid", "04_brainmasking/sigmoid.mha"),
    _vol(
        "brainmask_refined_bmask",
        "Brain mask: refined bmask",
        "04_brainmasking/refined_bmask.nii.gz",
    ),
    _vol(
        "brainmask_refined_mask",
        "Brain mask: refined mask",
        "04_brainmasking/refined_mask.nii",
    ),
    # 04 ICV + CSF network on the native image (replaced the level-set masker)
    _vol("icv_mask_ipsi", "ICV mask: ipsi", "04_brainmasking/ipsi_icv_mask.nii.gz"),
    _vol("icv_prob_ipsi", "ICV prob: ipsi", "04_brainmasking/ipsi_icv_prob.nii.gz"),
    _vol("csf_prob_ipsi", "CSF prob: ipsi", "04_brainmasking/ipsi_csf_prob.nii.gz"),
    _png("nn_seg_ipsi_ncct", "NN seg ipsi: NCCT", "04_brainmasking/ipsi_A_ncct.png"),
    _png("nn_seg_ipsi_icv", "NN seg ipsi: ICV", "04_brainmasking/ipsi_B_icv.png"),
    _png("nn_seg_ipsi_csf", "NN seg ipsi: CSF", "04_brainmasking/ipsi_C_csf.png"),
    # 05 mirroring
    _png("mirror_self", "Mirroring: self", "05_mirroring/A_flipped2self_self.png"),
    _png(
        "mirror_mirror", "Mirroring: mirror", "05_mirroring/B_flipped2self_mirror.png"
    ),
    _png(
        "mirror_self_c", "Mirroring: self (C)", "05_mirroring/C_flipped2self_self.png"
    ),
    _png(
        "mirror_affine",
        "Mirroring: affine-only mirror",
        "05_mirroring/D_flipped2self_affinemirror.png",
    ),
    _png(
        "mirror_init",
        "Mirroring: initial transform",
        "05_mirroring/E_flipped2self_init.png",
    ),
    _png(
        "mirror_axis",
        "Mirroring: midline axis",
        "05_mirroring/pre_xfm_A_debug_transformed_axis.png",
    ),
    _png(
        "mirror_axis_flipped",
        "Mirroring: midline axis (flipped)",
        "05_mirroring/pre_xfm_B_debug_transformed_axis_flipped.png",
    ),
    _vol(
        "mirror_flipped_brain",
        "Mirroring: flipped brain",
        "05_mirroring/flipped_brain.nii",
    ),
    _vol(
        "mirror_flipped_brain_usereg",
        "Mirroring: flipped brain (reg input)",
        "05_mirroring/flipped_brain_usereg.nii",
    ),
    _vol(
        "mirror_ncct_usereg",
        "Mirroring: NCCT (reg input)",
        "05_mirroring/ncct_usereg.nii",
    ),
    _vol(
        "mirror_mask", "Mirroring: mirrored mask", "05_mirroring/flip2selfimg_mask.nii"
    ),
    _xfm("xfm_mirror_init", "Mirror: initial", "05_mirroring/flip_to_self_init.txt"),
    _xfm("xfm_mirror_affine", "Mirror: affine", "05_mirroring/flip_to_self_affine.txt"),
    _xfm("xfm_mirror_nlin", "Mirror: non-linear", "05_mirroring/flip_to_self_nlin.txt"),
    # 06 CSF segmentation
    _vol("csf_seg_ipsi", "CSF seg: ipsi", "06_csf_seg/ipsi_csfsegmentation.nii.gz"),
    _vol(
        "csf_seg_mirror", "CSF seg: mirror", "06_csf_seg/mirror_csfsegmentation.nii.gz"
    ),
    _png("csf_mask_mirror_a", "CSF mask: mirror A", "06_csf_seg/mirror_A_csfmask.png"),
    _png("csf_mask_mirror_b", "CSF mask: mirror B", "06_csf_seg/mirror_B_csfmask.png"),
    # 06 CSF network on the mirror image (replaced the level-set masker)
    _vol("csf_prob_mirror", "CSF prob: mirror", "06_csf_seg/mirror_csf_prob.nii.gz"),
    _vol("icv_prob_mirror", "ICV prob: mirror", "06_csf_seg/mirror_icv_prob.nii.gz"),
    _png("nn_seg_mirror_ncct", "NN seg mirror: NCCT", "06_csf_seg/mirror_A_ncct.png"),
    _png("nn_seg_mirror_icv", "NN seg mirror: ICV", "06_csf_seg/mirror_B_icv.png"),
    _png("nn_seg_mirror_csf", "NN seg mirror: CSF", "06_csf_seg/mirror_C_csf.png"),
    # 07 refine CSF mask
    _vol(
        "tissue_mask_ipsi",
        "Refined tissue mask: ipsi",
        "07_refine_csf_mask/ipsi_refined_tissue_mask.nii.gz",
    ),
    _vol(
        "tissue_mask_mirror",
        "Refined tissue mask: mirror",
        "07_refine_csf_mask/mirror_refined_tissue_mask.nii.gz",
    ),
    _png(
        "refined_csf_ipsi_a",
        "Refined CSF mask: ipsi A",
        "07_refine_csf_mask/ipsi_A_refinedcsfmask.png",
    ),
    _png(
        "refined_csf_ipsi_b",
        "Refined CSF mask: ipsi B",
        "07_refine_csf_mask/ipsi_B_refinedcsfmask.png",
    ),
    _png(
        "refined_csf_mirror_a",
        "Refined CSF mask: mirror A",
        "07_refine_csf_mask/mirror_A_refinedcsfmask.png",
    ),
    _png(
        "refined_csf_mirror_b",
        "Refined CSF mask: mirror B",
        "07_refine_csf_mask/mirror_B_refinedcsfmask.png",
    ),
    # 08 smoothing
    _vol("smoothed_ipsi", "Smoothed: ipsi", "08_smooth/ipsi_smoothed.nii.gz"),
    _vol("smoothed_mirror", "Smoothed: mirror", "08_smooth/mirror_smoothed.nii.gz"),
    _png("smooth_ipsi_in", "Smoothing ipsi: input", "08_smooth/ipsi_smoothedAin.png"),
    _png(
        "smooth_ipsi_out",
        "Smoothing ipsi: output",
        "08_smooth/ipsi_smoothedBsmoothedout.png",
    ),
    _png(
        "smooth_ipsi_mask", "Smoothing ipsi: mask", "08_smooth/ipsi_smoothedCmaskin.png"
    ),
    _png(
        "smooth_mirror_in",
        "Smoothing mirror: input",
        "08_smooth/mirror_smoothedAin.png",
    ),
    _png(
        "smooth_mirror_out",
        "Smoothing mirror: output",
        "08_smooth/mirror_smoothedBsmoothedout.png",
    ),
    _png(
        "smooth_mirror_mask",
        "Smoothing mirror: mask",
        "08_smooth/mirror_smoothedCmaskin.png",
    ),
    # 09 ratio
    _vol("pct_depression", "% depression", "09_ratio/pct_depression.nii.gz"),
    # 10 depression RGB
    _png("rncct_a", "rNCCT A (depression map)", "10_depression_rgb/rNCCT_A.png"),
    _png("rncct_b", "rNCCT B (input CT)", "10_depression_rgb/rNCCT_B.png"),
    _vol("rncct_rgb", "rNCCT RGB volume", "10_depression_rgb/rncct_rgb.nii"),
    # 11 lesion masks
    _png(
        "lesion_overlay", "Lesion mask overlay", "11_lesion_masks/masks_RGB_overlay.png"
    ),
    # 12 CSF asymmetry check (review aid)
    _vol("one_sided_csf", "One-sided CSF", "12_csf_check/one_sided_csf.nii.gz"),
    _png(
        "one_sided_csf_overlay",
        "One-sided CSF overlay",
        "12_csf_check/A_one_sided_csf.png",
    ),
    _vol(
        "pct_depression_no_one_sided_csf",
        "% depression, one-sided CSF kept",
        "12_csf_check/pct_depression.nii.gz",
    ),
]

ARTIFACTS_BY_KEY: dict[str, Artifact] = {a.key: a for a in ARTIFACTS}
assert len(ARTIFACTS_BY_KEY) == len(ARTIFACTS), "duplicate artifact key"
