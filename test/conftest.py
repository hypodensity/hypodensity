import sys
from pathlib import Path

import pytest
import SimpleITK as sitk


# Add test/ to sys.path so fixtures.sim_lesion can be imported
test_dir = Path(__file__).parent
if str(test_dir) not in sys.path:
    sys.path.insert(0, str(test_dir))

SYMMETRIC_IMAGE_PATH = test_dir / "data" / "SIM" / "C_resampled_symmetric.nii.gz"

@pytest.fixture(scope="session")
def symmetric_image() -> sitk.Image:
    """Return only the symmetric image for tests that don't need the mask."""
    return sitk.ReadImage(str(SYMMETRIC_IMAGE_PATH))


