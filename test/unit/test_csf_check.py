"""one_sided_csf: registration tolerance and minimum cluster size."""

import numpy as np

from ncct_utils.rNCCTfunctions import one_sided_csf

SPACING = (0.5, 0.5, 5.0)  # x, y, z mm -> 1.25 ul voxels


def _volumes():
    shape = (10, 100, 100)  # z, y, x
    icv = np.ones(shape, bool)
    ipsi = np.zeros(shape, bool)
    mirror = np.zeros(shape, bool)
    return icv, ipsi, mirror


def test_shifted_csf_within_tolerance_is_not_one_sided() -> None:
    icv, ipsi, mirror = _volumes()
    ipsi[:, 40:60, 40:44] = True  # sulcus
    mirror[:, 40:60, 44:48] = True  # same sulcus, 2 mm off after registration
    assert not one_sided_csf(icv, ipsi, mirror, SPACING, tolerance_mm=3.0).any()


def test_large_unmatched_region_is_one_sided() -> None:
    icv, ipsi, mirror = _volumes()
    ipsi[2:8, 20:60, 20:60] = True  # 6 * 40 * 40 voxels = 12 ml
    out = one_sided_csf(icv, ipsi, mirror, SPACING, min_cluster_ml=0.5)
    assert out.sum() == ipsi.sum()


def test_small_clusters_and_outside_icv_are_dropped() -> None:
    icv, ipsi, mirror = _volumes()
    ipsi[5, 10:14, 10:14] = True  # 16 voxels = 0.02 ml
    ipsi[2:8, 50:90, 50:90] = True
    icv[:, :, 50:] = False  # the large region is outside the ICV
    assert not one_sided_csf(icv, ipsi, mirror, SPACING, min_cluster_ml=0.5).any()
