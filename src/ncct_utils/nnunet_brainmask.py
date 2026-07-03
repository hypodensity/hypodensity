from __future__ import annotations

import os
import pickle

import numpy as np
import SimpleITK as sitk


def _post_process(pp_folder: str, seg: np.ndarray) -> np.ndarray | None:
    pp_file = os.path.join(pp_folder, "postprocessing.pkl")
    if not os.path.isfile(pp_file):
        print(f"No postprocessing file found at {pp_file}")
        return None
    with open(pp_file, "rb") as f:
        pp_fns, pp_kwargs = pickle.load(f)
    seg_pp = seg
    for fn, kwargs in zip(pp_fns, pp_kwargs, strict=True):
        seg_pp = fn(seg_pp, **kwargs)
    return seg_pp


def run_inference_single_image(
    model_folder: str,
    image: sitk.Image | str,
    folds: tuple = (0, 1, 2, 3, 4),
    output_path: str | None = None,
    device=None,
) -> sitk.Image:
    """Run nnUNetv2 inference on a single 3D image.

    Args:
        model_folder: Path to the nnUNetv2 trainer model folder
                      (e.g. .../nnUNetTrainer__nnUNetPlans__3d_fullres).
        image: SimpleITK image or path to a NIfTI file.
        folds: Fold indices to ensemble (default: all 5).
        output_path: If given, save the result to this path.
        device: torch.device or None (auto-detects CUDA, falls back to CPU).
    """
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=device,
    )
    predictor.initialize_from_trained_model_folder(
        model_folder,
        use_folds=folds,
        checkpoint_name="checkpoint_best.pth",
    )

    img = sitk.ReadImage(image) if isinstance(image, str) else image
    data = sitk.GetArrayFromImage(img)  # (Z, Y, X)

    if data.ndim == 3:
        data = data[None]  # (C, Z, Y, X)
    elif data.ndim == 4:
        data = np.moveaxis(data, -1, 0)

    image_properties = {
        "sitk_prop": {
            "origin": img.GetOrigin(),
            "spacing": img.GetSpacing(),
            "direction": img.GetDirection(),
        },
        "spacing": img.GetSpacing()[::-1],  # nnUNet expects (z, y, x) order
        "shape": data.shape[1:],
    }

    seg = predictor.predict_single_npy_array(data, image_properties)

    try:
        pp_folder = os.path.join(model_folder, "crossval_results_folds_0_1_2_3_4")
        seg_pp = _post_process(pp_folder, seg)
        if seg_pp is not None:
            seg = seg_pp
            print("Post-processing complete.")
    except FileNotFoundError:
        print("No postprocessing found, skipping.")

    result = sitk.GetImageFromArray(seg.astype(np.uint8))
    result.CopyInformation(img)

    if output_path is not None:
        sitk.WriteImage(result, output_path)

    return result
