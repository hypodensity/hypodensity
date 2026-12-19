import numpy as np
import pytest
import SimpleITK as sitk

from ncct_utils.rNCCTfunctions import mirror_crop_box


def _mask(arr: np.ndarray, spacing=(0.5, 0.5, 5.0)) -> sitk.Image:
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.SetSpacing(spacing)
    return img


def test_box_is_symmetric_under_flip_and_has_margin():
    arr = np.zeros((30, 200, 200), dtype=bool)  # z, y, x
    arr[10:20, 60:140, 30:90] = True  # off-centre in x
    index, size = mirror_crop_box(_mask(arr), margin_mm=20.0)

    # x: union of [30-40, 89+40] and its flip about the array centre
    lo_x, hi_x = index[0], index[0] + size[0] - 1
    assert lo_x == 0  # 30 - 40 clipped
    assert hi_x == 199 - lo_x  # symmetric
    # y: 20 mm / 0.5 mm = 40 voxels
    assert (index[1], size[1]) == (20, 160)
    # z: 20 mm / 5 mm = 4 slices
    assert (index[2], size[2]) == (6, 18)

    flipped = np.flip(arr, axis=2)
    crop = (
        slice(index[2], index[2] + size[2]),
        slice(index[1], index[1] + size[1]),
        slice(index[0], index[0] + size[0]),
    )
    assert arr[crop].sum() == arr.sum()
    assert flipped[crop].sum() == flipped.sum()


def test_empty_mask_raises():
    with pytest.raises(ValueError):
        mirror_crop_box(_mask(np.zeros((5, 10, 10), dtype=bool)))
