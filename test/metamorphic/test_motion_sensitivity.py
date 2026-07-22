import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import SimpleITK as sitk

from fixtures.sim_lesion import simcases
from ncct_utils.rncct_config import rNCCTConfig
from ncct_utils.rncct_process import process


@pytest.mark.slow
def test_motion_perturbation_on_sim_lesions(
    tmp_path: Path, symmetric_image: sitk.Image
) -> None:
    """
    Test the rNCCT pipeline on simulated lesions with varying poses.

    This test:
    1. Generates 35 simulated lesion images with different rotations and depression values
    2. Runs the full rNCCT pipeline on each simulated image
    3. Captures the pipeline outputs
    4. Performs cross-case analysis (placeholder for implementation)

    Args:
        tmp_path: Pytest temporary directory for outputs
        symmetric_image: Session fixture providing the symmetric template image
    """
    # Motion scheme: 7 z-rotations × 5 y-rotations = 35 combinations
    z_rotations: list[int] = [0, -45, -30, -15, 15, 30, 45]
    y_rotations: list[int] = [0, -20, -10, 10, 20]

    # the reference index is the pertubation (often no pertubation) that is used as reference value for this test

    motionscheme = [
        (0, y_rot, z_rot, 0, 0, 0) for z_rot in z_rotations for y_rot in y_rotations
    ]
    reference_index = 0
    depression = 3
    radius = 10

    # Lesion coordinate - manually chosen
    coord_x_y_z = (162, 237, symmetric_image.GetSize()[2] // 2)

    # Generate simulated lesions
    sim_imgs = simcases(
        symmetric_image,
        depression=depression,
        radius=radius,
        vcoord_x_y_z=coord_x_y_z,
        motionscheme=motionscheme,
    )

    # Sanity check: ensure we have the expected number of simulations
    # assert len(sim_imgs) == 35, f"Expected 35 simulations, got {len(sim_imgs)}"

    # --- RUN LOOP: Process each simulated case through the pipeline ---
    results = {}

    for sim_name, (sim_img, _sim_mask, _) in sim_imgs.items():
        # Write simulated image to disk
        case_dir = tmp_path / sim_name
        case_dir.mkdir(parents=True, exist_ok=True)
        input_path = case_dir / "input.nii.gz"
        sitk.WriteImage(sim_img, str(input_path))

        # Configure and run pipeline
        config = rNCCTConfig(
            input=str(input_path),
            output=str(case_dir / "rncct"),
            caching=False,
            debug=True,
            thin2thick=False,
            thresholds="1,3,5",
        )
        process(config)

        # Capture lesion_volumes from processing_summary.json
        summary_path = Path(config.output) / "processing_summary.json"
        with open(summary_path) as f:
            summary = json.load(f)
        results[sim_name] = summary["lesion_volumes"]

    # --- ANALYSIS SECTION: Bar plot + robustness assertion ---
    sim_names = list(results.keys())
    thresholds = list(
        next(iter(results.values())).keys()
    )  # e.g. ["1.00", "3.00", "5.00"]
    n_cases = len(sim_names)
    n_cats = len(thresholds)

    volumes: dict[str, list[float]] = {
        cat: [results[name][cat] for name in sim_names] for cat in thresholds
    }

    # Bar plot: 3 threshold categories × 35 motion poses
    fig, ax = plt.subplots(figsize=(max(14, n_cases * 0.6), 6))
    x = np.arange(n_cases)
    width = 0.8 / n_cats
    for i, cat in enumerate(thresholds):
        offsets = x + i * width - (n_cats - 1) * width / 2
        ax.bar(offsets, volumes[cat], width, label=f"threshold {cat}")
    ax.set_xticks(x)
    ax.set_xticklabels(sim_names, rotation=90, fontsize=6)
    ax.set_ylabel("Lesion volume (mL)")
    ax.set_title("Lesion volumes across simulated motion poses (3 thresholds)")
    ax.legend()
    plt.tight_layout()
    plot_path = tmp_path / "lesion_volumes_barplot.png"

    breakers = []
    # Pass/fail: volume must not vary more than 20% from the reference value for each threshold category
    for cat in thresholds:
        vals = volumes[cat]
        reference_val = vals[reference_index]
        min_v, max_v = min(vals), max(vals)

        variation = (
            abs(max_v - reference_val) / reference_val if reference_val > 0 else 0.0
        )
        if variation > 0.20:
            breakers.append(
                f"Threshold {cat}: volume variation {variation:.1%} exceeds 20% "
                f"(reference={reference_val:.2f}, min={min_v:.2f}, max={max_v:.2f} mL)"
            )
        # plot mean and variation lines
        ax.axhline(reference_val, color="gray", linestyle="--", linewidth=0.8)
        ax.fill_between(
            x=[-1, n_cases],
            y1=reference_val * (1 - 0.20),
            y2=reference_val * (1 + 0.20),
            color="gray",
            alpha=0.2,
        )

    plt.savefig(str(plot_path), dpi=600)
    plt.close(fig)

    if breakers:
        raise AssertionError("\n".join(breakers))
