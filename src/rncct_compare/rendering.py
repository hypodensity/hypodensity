"""Turn on-disk artifacts (pre-rendered PNGs, volumes) into images.

Every image handed to the browser -- whether a passthrough PNG or a
rendered volume slice -- goes out as a base64 data URI generated inside a
Dash callback. There is no Flask static-file route serving paths off the
NAS, so there is no path-traversal surface to defend.
"""

import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

_MESSAGE_IMAGE_SIZE = (360, 240)


def message_image(message: str) -> Image.Image:
    """Placeholder image carrying a short message, e.g. for a missing file."""
    img = Image.new("RGB", _MESSAGE_IMAGE_SIZE, color=(40, 40, 40))
    ImageDraw.Draw(img).multiline_text((16, 16), message, fill=(220, 220, 220))
    return img


def read_png_bytes(path: Path) -> bytes | Image.Image:
    """The PNG file as is (no decode/re-encode), or a placeholder if missing."""
    if not path.is_file():
        return message_image(f"missing:\n{path.name}")
    return path.read_bytes()


@lru_cache(maxsize=4)
def _read_array(path: Path, mtime: float) -> np.ndarray:
    """Volume as a z, y, x (, channel) array; cached per file version."""
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def _volume_array(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return _read_array(path, path.stat().st_mtime)


def nifti_slice_count(path: Path, axis: int = 2) -> int:
    array = _volume_array(path)
    if array is None:
        return 0
    return array.shape[2 - axis]


def load_nifti_slice(path: Path, slice_index: int, axis: int = 2) -> Image.Image:
    """One slice of a scalar or RGB volume, intensity-windowed for display."""
    array = _volume_array(path)
    if array is None:
        return message_image(f"missing:\n{path.name}")

    array_axis = 2 - axis
    slice_index = max(0, min(slice_index, array.shape[array_axis] - 1))
    slice_2d = np.take(array, slice_index, axis=array_axis)

    if slice_2d.ndim == 3 and slice_2d.shape[-1] in (3, 4):  # RGB(A) volume
        rgb = slice_2d[..., :3]
        if rgb.dtype != np.uint8:
            hi = float(rgb.max()) or 1.0
            rgb = np.clip(rgb / hi * 255, 0, 255)
        return Image.fromarray(rgb.astype(np.uint8), mode="RGB")

    slice_2d = slice_2d.astype(np.float32)
    lo, hi = np.percentile(slice_2d, [1, 99])
    if hi <= lo:
        lo, hi = float(slice_2d.min()), float(slice_2d.max())
    if hi <= lo:
        hi = lo + 1
    normalized = np.clip((slice_2d - lo) / (hi - lo), 0, 1)
    pixels = (normalized * 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def image_to_data_uri(img: Image.Image | bytes) -> str:
    """PNG data URI from a PIL image or from already-encoded PNG bytes."""
    if isinstance(img, bytes):
        png = img
    else:
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        png = buffer.getvalue()
    encoded = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{encoded}"
