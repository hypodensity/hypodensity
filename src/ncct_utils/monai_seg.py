"""ICV + CSF segmentation with the 2.5D MONAI UNet trained in ~/CODE/monai_ncct (ncct_seg).

Inference only, re-implemented here so hypodensity does not depend on the ncct_seg
package. It must reproduce ncct_seg's STAGE 2 (orientation + HU windows) and STAGE 6
(2.5D stacking + 2D sliding window + sigmoid) exactly; test/unit/test_monai_seg.py
checks that against ncct_seg when that repo is available.

Orientation: the network is trained on images reoriented to cfg.data.orientation
(permute/flip only) with arrays in (x, y, z) order. The pipeline images are LPS with
identity direction cosines, so for an "LPS" checkpoint the network array is simply
the transpose of SimpleITK's (z, y, x) array. Any other orientation is refused.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet

from ncct_utils import ncct_paths

SUPPORTED_ORIENTATION = "LPS"


@dataclass(frozen=True)
class SegModel:
    net: torch.nn.Module
    device: torch.device
    label_names: tuple[str, ...]
    hu_windows: tuple[tuple[float, float], ...]
    context_slices: int
    roi_size: tuple[int, int]
    sw_batch_size: int
    overlap: float
    slice_batch_size: int
    amp: bool
    constrain_inside: dict[str, str]
    checkpoint: str
    epoch: int | None


@functools.cache
def load_model(checkpoint: str = ncct_paths.ncct_seg_checkpoint) -> SegModel:
    """Load the checkpoint once per process (GPU if available)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    data, model_cfg, infer = cfg["data"], cfg["model"], cfg["infer"]

    orientation = data.get("orientation", "RAS")  # pre-orientation checkpoints were RAS
    if orientation != SUPPORTED_ORIENTATION:
        raise ValueError(
            f"{checkpoint}: network orientation is {orientation}, "
            f"only {SUPPORTED_ORIENTATION} is supported"
        )
    label_names = tuple(lab["name"] for lab in data["labels"])
    trained = ckpt.get("trained_labels", list(label_names))
    for needed in ("icv", "csf"):
        if needed not in trained:
            raise ValueError(f"{checkpoint}: label {needed!r} was not trained")

    hu_windows = tuple((float(lo), float(hi)) for lo, hi in data["hu_windows"])
    k = int(data["context_slices"])
    net = UNet(
        spatial_dims=2,
        in_channels=len(hu_windows) * (2 * k + 1),
        out_channels=len(label_names),
        channels=model_cfg["channels"],
        strides=model_cfg["strides"],
        num_res_units=model_cfg["num_res_units"],
        dropout=model_cfg["dropout"],
        norm="instance",
    )
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    return SegModel(
        net=net,
        device=device,
        label_names=label_names,
        hu_windows=hu_windows,
        context_slices=k,
        roi_size=(int(infer["roi_size"][0]), int(infer["roi_size"][1])),
        sw_batch_size=int(infer["sw_batch_size"]),
        overlap=float(infer["overlap"]),
        slice_batch_size=int(infer["slice_batch_size"]),
        amp=bool(cfg.get("train", {}).get("amp", True)),
        constrain_inside=dict(infer.get("constrain_inside", {})),
        checkpoint=str(checkpoint),
        epoch=ckpt.get("epoch"),
    )


def _check_lps(img: sitk.Image) -> None:
    if not np.allclose(img.GetDirection(), np.eye(3).ravel(), atol=1e-6):
        raise ValueError(
            "segment() expects an LPS image with identity direction cosines "
            f"(got direction {img.GetDirection()})"
        )


def _windows(hu: torch.Tensor, windows) -> torch.Tensor:
    """(X, Y, Z) HU -> (n_windows, X, Y, Z) in [0, 1]; ncct_seg MultiWindowd."""
    return torch.stack([(hu.clamp(lo, hi) - lo) / (hi - lo) for lo, hi in windows])


def _stack(volume: torch.Tensor, z: int, k: int) -> torch.Tensor:
    """(C, X, Y, Z) -> (C*(2k+1), X, Y) centred on slice z, edges clamped; ncct_seg stack_neighbors."""
    depth = volume.shape[-1]
    idx = [min(max(z + o, 0), depth - 1) for o in range(-k, k + 1)]
    c, h, w, _ = volume.shape
    return volume[..., idx].permute(0, 3, 1, 2).reshape(c * len(idx), h, w)


@torch.no_grad()
def predict_probabilities(
    img: sitk.Image, model: SegModel | None = None
) -> dict[str, np.ndarray]:
    """-> {label: sigmoid probability} as float32 arrays in SimpleITK (z, y, x) order on img's grid."""
    model = model or load_model()
    _check_lps(img)
    hu = torch.from_numpy(
        np.ascontiguousarray(sitk.GetArrayFromImage(img).transpose(2, 1, 0)).astype(
            np.float32
        )
    )  # (X, Y, Z) - the network's LPS array order
    image = _windows(hu, model.hu_windows)
    depth = image.shape[-1]
    probs = torch.zeros((len(model.label_names), *image.shape[1:]), dtype=torch.float32)
    use_amp = model.amp and model.device.type == "cuda"

    for start in range(0, depth, model.slice_batch_size):
        zs = range(start, min(start + model.slice_batch_size, depth))
        batch = torch.stack([_stack(image, z, model.context_slices) for z in zs]).to(
            model.device
        )
        with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = sliding_window_inference(
                batch,
                roi_size=model.roi_size,
                sw_batch_size=model.sw_batch_size,
                predictor=model.net,
                overlap=model.overlap,
                mode="gaussian",
            )
        p = torch.sigmoid(torch.as_tensor(logits).float()).cpu()  # (B, n_labels, X, Y)
        for b, z in enumerate(zs):
            probs[:, :, :, z] = p[b]

    out = {
        name: np.ascontiguousarray(probs[i].numpy().transpose(2, 1, 0))
        for i, name in enumerate(model.label_names)
    }
    return out


def segment(img: sitk.Image, model: SegModel | None = None) -> dict[str, sitk.Image]:
    """ICV mask (uint8) and soft CSF / ICV probabilities (float32) on img's grid.

    Returns {"icv": mask, "icv_prob": prob, "csf_prob": prob}. CSF probability is set
    to 0 outside the ICV mask when the checkpoint asks for csf-inside-icv nesting
    (ncct_seg postprocess applies the same rule to its thresholded masks).
    """
    model = model or load_model()
    probs = predict_probabilities(img, model)
    icv = (probs["icv"] > 0.5).astype(np.uint8)
    csf = probs["csf"]
    if model.constrain_inside.get("csf") == "icv":
        csf = np.where(icv > 0, csf, 0.0).astype(np.float32)

    def to_img(arr: np.ndarray) -> sitk.Image:
        out = sitk.GetImageFromArray(arr)
        out.CopyInformation(img)
        return out

    return {
        "icv": to_img(icv),
        "icv_prob": to_img(probs["icv"]),
        "csf_prob": to_img(csf),
    }


def checkpoint_info(model: SegModel | None = None) -> dict[str, object]:
    model = model or load_model()
    return {
        "checkpoint": Path(model.checkpoint).name,
        "epoch": model.epoch,
        "device": str(model.device),
    }
