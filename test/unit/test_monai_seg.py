"""ncct_utils.monai_seg: checkpoint loading, input checks, and parity with ncct_seg.

The parity test runs ncct_seg's own Predictor in the monai_ncct environment
(~/CODE/monai_ncct, or $MONAI_NCCT_DIR) and compares probabilities with
monai_seg on the same image. It is skipped when that repository is absent.
"""

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from ncct_utils import monai_seg

MONAI_NCCT_DIR = Path(
    os.environ.get("MONAI_NCCT_DIR", "~/CODE/monai_ncct")
).expanduser()

REFERENCE_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import SimpleITK as sitk
    from ncct_seg.infer import Predictor

    ckpt, image_path, out_prefix = sys.argv[1:4]
    predictor = Predictor(ckpt)
    img = sitk.ReadImage(image_path)
    _, probs = predictor.predict(image_path)  # (n_labels, X, Y, Z) on the file's grid
    for i, name in enumerate(predictor.cfg.data.label_names):
        a = sitk.GetImageFromArray(np.ascontiguousarray(probs[i].numpy().transpose(2, 1, 0)))
        a.CopyInformation(img)
        np.save(f"{out_prefix}_{name}.npy", sitk.GetArrayFromImage(sitk.DICOMOrient(a, "LPS")))
    """
)


def _pipeline_like(img: sitk.Image) -> sitk.Image:
    """What standardize_input hands the network: LPS, float32, identity direction."""
    out = sitk.Cast(sitk.DICOMOrient(img, "LPS"), sitk.sitkFloat32)
    out.SetDirection([1, 0, 0, 0, 1, 0, 0, 0, 1])
    return out


def test_checkpoint_loads_lps_with_icv_and_csf() -> None:
    model = monai_seg.load_model()
    assert {"icv", "csf"} <= set(model.label_names)
    assert model.constrain_inside.get("csf") == "icv"


def test_rejects_non_identity_direction(symmetric_image: sitk.Image) -> None:
    img = sitk.DICOMOrient(symmetric_image, "RAI")
    with pytest.raises(ValueError, match="identity direction"):
        monai_seg.segment(img)


@pytest.mark.slow
def test_segment_outputs_on_input_grid(symmetric_image: sitk.Image) -> None:
    seg = monai_seg.segment(_pipeline_like(symmetric_image))
    for img in seg.values():
        assert img.GetSize() == symmetric_image.GetSize()
        assert np.allclose(img.GetSpacing(), symmetric_image.GetSpacing())
    icv = sitk.GetArrayFromImage(seg["icv"])
    csf = sitk.GetArrayFromImage(seg["csf_prob"])
    assert icv.any(), "no ICV found in the simulated head"
    assert not csf[icv == 0].any(), "CSF probability must be zero outside the ICV"


@pytest.mark.slow
@pytest.mark.skipif(
    not (MONAI_NCCT_DIR / "src" / "ncct_seg").is_dir() or shutil.which("uv") is None,
    reason=f"monai_ncct repository not found at {MONAI_NCCT_DIR}",
)
def test_parity_with_ncct_seg(symmetric_image: sitk.Image, tmp_path: Path) -> None:
    # a non-LPS file, so the orientation round trip on both sides is exercised
    image_path = tmp_path / "input_rai.nii.gz"
    sitk.WriteImage(sitk.DICOMOrient(symmetric_image, "RAI"), str(image_path))
    script = tmp_path / "reference.py"
    script.write_text(REFERENCE_SCRIPT)
    subprocess.run(
        [
            "uv",
            "run",
            "--directory",
            str(MONAI_NCCT_DIR),
            "python",
            str(script),
            monai_seg.load_model().checkpoint,
            str(image_path),
            str(tmp_path / "ref"),
        ],
        check=True,
    )

    ours = monai_seg.predict_probabilities(
        _pipeline_like(sitk.ReadImage(str(image_path)))
    )
    for name, prob in ours.items():
        ref = np.load(tmp_path / f"ref_{name}.npy")
        assert prob.shape == ref.shape
        # bf16 autocast on GPU is not bit-reproducible between processes
        assert np.abs(prob - ref).mean() < 1e-3, name
        assert ((prob > 0.5) == (ref > 0.5)).mean() > 0.9995, name
        # and clearly closer than the left-right mirrored reference
        assert np.abs(prob - ref).mean() < 0.1 * np.abs(prob - ref[:, :, ::-1]).mean()
