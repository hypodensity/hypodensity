"""Turn on-disk artifacts (pre-rendered PNGs, NIfTI volumes) into images.

Every image handed to the browser -- whether a passthrough PNG or a
rendered volume slice -- goes out as a base64 data URI generated inside a
Dash callback. There is no Flask static-file route serving paths off the
NAS, so there is no path-traversal surface to defend.
"""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

_MISSING_IMAGE_SIZE = (256, 256)


def _missing_image(message: str) -> Image.Image:
    img = Image.new("L", _MISSING_IMAGE_SIZE, color=32)
    return img


def load_png(path: Path) -> Image.Image:
    if not path.is_file():
        return _missing_image(f"missing: {path}")
    return Image.open(path).convert("RGB")


def _read_volume(path: Path) -> sitk.Image | None:
    if not path.is_file():
        return None
    return sitk.ReadImage(str(path))


def nifti_slice_count(path: Path, axis: int = 2) -> int:
    volume = _read_volume(path)
    if volume is None:
        return 0
    return volume.GetSize()[axis]


def load_nifti_slice(path: Path, slice_index: int, axis: int = 2) -> Image.Image:
    volume = _read_volume(path)
    if volume is None:
        return _missing_image(f"missing: {path}")

    array = sitk.GetArrayFromImage(volume)  # z, y, x order
    array_axis = 2 - axis
    slice_index = max(0, min(slice_index, array.shape[array_axis] - 1))
    slice_2d = np.take(array, slice_index, axis=array_axis).astype(np.float32)

    lo, hi = np.percentile(slice_2d, [1, 99])
    if hi <= lo:
        hi = lo + 1
    normalized = np.clip((slice_2d - lo) / (hi - lo), 0, 1)
    pixels = (normalized * 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def image_to_data_uri(img: Image.Image) -> str:
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
