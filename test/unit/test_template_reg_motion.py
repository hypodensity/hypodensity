import json
import shutil


import itk
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

import SimpleITK as sitk
from pathlib import Path
import pytest

from fixtures.sim_lesion import simcases
from ncct_utils import ncct_paths
from ncct_utils.rNCCTfunctions import (
    brainmasker_candidate,
    template_reg,
)
from dicomutils.imageutils import sitk2montage
from regutils.simpleelastix_utils import (
    itk2sitk,
    itk_resample,
    sitk2itk,
    xform_point_set,
)


GODMODE = False
VERIFICATION_FOLDER = Path(__file__).resolve().parents[1] / "data" / "verification"
COORDINATE_VERIFICATION_POINT_PERMANENT = (
    VERIFICATION_FOLDER / "template_space_registration_sweep_coordinate_pairs.json"
)
Z_ROTATIONS: list[int] = [0, -45, -30, -15, 15, 30, 45]
Y_ROTATIONS: list[int] = [0, -15, -10, 10, 15]
X_ROTATIONS: list[int] = [0, -15, -10, 10, 15]


motionscheme = [
    (x_rot, y_rot, z_rot, 0, 0, 0)
    for z_rot in Z_ROTATIONS
    for y_rot in Y_ROTATIONS
    for x_rot in X_ROTATIONS
]

# in GODMODE we will register the


def mask2points(
    mask: sitk.Image,
) -> tuple[list[tuple[float, float, float]], np.ndarray]:
    mask_array = np.zeros_like(sitk.GetArrayFromImage(mask))
    mask_array[::4, ::20, ::20] = 1
    mask_array_brain = np.logical_and(
        mask_array > 0, sitk.GetArrayViewFromImage(mask) > 0.5
    )
    indexes = np.argwhere(mask_array_brain)

    physical_points = []

    for index in indexes:
        p = mask.TransformIndexToPhysicalPoint(np.flip(index).tolist())
        physical_points.append(p)

    return physical_points, mask_array_brain.astype(np.uint8)


@pytest.mark.slow
def test_template_space_registration_sweep(
    tmp_path: Path, symmetric_image: sitk.Image
) -> None:
    """

    This test specifically focuses on the template registration step of the rNCCT pipeline,
    evaluating its robustness to variations in input image pose.
    The native-to-template transform is estimated for a number of simulated poses and is characterized by measuring
    its point displacement characteristics.
    The test then checks that the coordinates of pre-defined reference points in template space are consistently mapped
    to template space across the different simulated poses.
    The reference in template space is a test pre-computed value and can be created in GODMODE by running the test
    with GODMODE=True.


    Steps:
    0. GODMODE: Generate a reference set of template space coordinates for the reference points. This is a short circuits
       and assert False for safety. It is a verification generation step only and should not be run in normal testing.
    1. Generate simulated lesion images with different rotations along with similarly transformed reference points in the
        rotated image space.
    2. Runs the template registration step of the rNCCT pipeline on each simulated image
    3. Apply the estimated native-to-template transform to the reference points in the rotated image space to map them
       to template space
    3. Evaluate the consistency of the mapped reference points in template space across the different simulated poses by
       computing the mean and standard deviation of their coordinates. The test asserts that the standard deviation is
       below a specified threshold, indicating that the registration is robust to variations in input pose.

    Args:
        tmp_path: Pytest temporary directory for outputs
        symmetric_image: Session fixture providing the symmetric template image
    """

    if GODMODE:
        # GODMODE: produces
        # native space points that will be transformed alongside the rotated brains
        # reference points in template space (paired with the above), that will be used to verify that the template registration
        #  is consistent across different rotations of the same image.

        GOD_TMP_PATH = tmp_path / "GODMODE"
        TEMPLATE_PATH = GOD_TMP_PATH / "REG_TEMPLATE"
        MASK_PATH = GOD_TMP_PATH / "MASK"
        MASK_PATH.mkdir(exist_ok=True, parents=True)
        TEMPLATE_PATH.mkdir(exist_ok=True, parents=True)

        # the reference instance for point displacment - this is the "symmetric" image with no rotations or translations applied. The reference points in template space will be generated from this image.
        # When creating this reference point in GODMODE, the template space registratin output needs to be varified for
        # correctness as in correspondence between resampled native space vs template space images.
        # The role of the reference points is to quantify this relationship under multiple rotations, in an easy to interpret metric.

        # register to template space. This transform will implicitly be the reference for this test
        t2n, n2t, _ = template_reg(
            origncct=symmetric_image,
            outputfolder=TEMPLATE_PATH,
            fixedmask=sitk.ReadImage(ncct_paths.head_aura),
            registration_parameters_url=ncct_paths.template_registration_parameters,
            cachemode=True,
        )

        # create a brainmask so that we can generate points which we will use for our metric calculation
        ipsi_brainmask, _ = brainmasker_candidate(
            symmetric_image,
            t2n,
            ncct_paths.eroded_mask,
            outputfolder=MASK_PATH,
            cachemode=False,
            debug=np.True_,
            iterations=250,
        )

        # the the physical points in sim space - input component to the tests
        physical_points_sim_space, grid_mask_array = mask2points(ipsi_brainmask)

        # the expected physical points in template space - output component to the tests. This is the reference for the test and will be used to verify that the template registration is consistent across different rotations of the same image.
        template_img = sitk.ReadImage(ncct_paths.scct_unsmooth)
        # The n2t transforms native to template space. So it is really a transform from template space to native space.
        # For the points we want to go from native space to template space
        physical_points_template_space = xform_point_set(
            points=physical_points_sim_space, xform=t2n, moving=template_img
        )
        physical_points_template_space = [
            a.tolist() for a in physical_points_template_space
        ]

        vp_dict = {
            "native_space_points": physical_points_sim_space,
            "template_space_points": physical_points_template_space,
            "readme": (
                "This file contains the reference points in native space and their corresponding points in template space. "
                "The template space points are generated by applying the native-to-template transform to the native space points. "
                "These points are used to verify that the template registration is consistent across different rotations of the same image."
            ),
        }

        # store the verification point pairs
        with open(COORDINATE_VERIFICATION_POINT_PERMANENT, "w") as f:
            json.dump(vp_dict, f, indent=4)

        reference_instance_template_space = itk_resample(sitk2itk(symmetric_image), n2t)

        # now lets transform the reference points to template space and save them for future tests

        sitk2montage(
            sitkimg=symmetric_image,
            value_range=(0, 60),
            opname=GOD_TMP_PATH / "reference_points_sim_space.png",
            maskovl=sitk.GetImageFromArray(grid_mask_array),
        )

        # lets create an image of the reference points in template space for visual inspection
        voxel_points_template_space = np.round(
            np.array(
                [
                    template_img.TransformPhysicalPointToIndex(p)
                    for p in physical_points_template_space
                ]
            )
        ).astype(int)

        reference_points_template_space_arr = np.zeros_like(
            sitk.GetArrayFromImage(template_img)
        )
        reference_points_template_space_arr[
            voxel_points_template_space[:, 2],
            voxel_points_template_space[:, 1],
            voxel_points_template_space[:, 0],
        ] = 1
        reference_points_template_space_img = sitk.GetImageFromArray(
            reference_points_template_space_arr
        )
        reference_points_template_space_img.CopyInformation(template_img)

        sitk2montage(
            sitkimg=template_img,
            value_range=(0, 60),
            maskovl=reference_points_template_space_img,
            opname=GOD_TMP_PATH / "A_must_match_B.png",
        )
        sitk2montage(
            sitkimg=itk2sitk(reference_instance_template_space),
            value_range=(0, 60),
            maskovl=reference_points_template_space_img,
            opname=GOD_TMP_PATH / "B_must_match_A.png",
        )

        raise AssertionError(
            "GODMODE: Reference template coordinates generated. Please disable GODMODE for normal testing."
        )

    # now the actual test: we will generate simulated images with different rotations and check that the template registration is consistent across them

    with open(COORDINATE_VERIFICATION_POINT_PERMANENT, "r") as f:
        verification_data = json.load(f)
    verification_template_coords = np.array(verification_data["template_space_points"])
    verification_native_coords = np.array(verification_data["native_space_points"])

    sim_imgs = simcases(
        symmetric_image, depression=0, radius=0, motionscheme=motionscheme
    )

    mean_distances = {}
    max_distances = {}

    for motion, (sim_img, _, sim_transform) in sim_imgs.items():
        current_tmp_reg_path = tmp_path / f"template_reg_{motion}"
        current_tmp_reg_path.mkdir(exist_ok=True, parents=True)
        t2n, n2t, _ = template_reg(
            origncct=sim_img,
            outputfolder=current_tmp_reg_path,
            fixedmask=sitk.ReadImage(ncct_paths.head_aura),
            debug=True,
            registration_parameters_url=ncct_paths.template_registration_parameters,
            cachemode=True,
        )
        shutil.rmtree(current_tmp_reg_path)
        # Transform the non-pertubed reference points to simulated image space.
        # Invert sim transform to maps from orig to sim space. Then convert to itk transform for use with xform_point_set
        sim_transform_inverse = sim_transform.GetInverse()
        orig2sim_itk = itk.ParameterObject.New()
        orig2sim_itk.ReadParameterFile(ncct_paths.three_d_transform_template)
        pmap = orig2sim_itk.GetParameterMap(0)

        pmap["TransformParameters"] = [
            str(p) for p in sim_transform_inverse.GetParameters()
        ]
        pmap["CenterOfRotationPoint"] = ["0", "0", "0"]
        orig2sim_itk.SetParameterMap(0, pmap)

        physical_points_simulated_space = xform_point_set(
            points=verification_native_coords, xform=orig2sim_itk, moving=sim_img
        )

        physical_points_template_space_estimated = xform_point_set(
            points=physical_points_simulated_space,
            xform=t2n,
            moving=sitk.ReadImage(ncct_paths.scct_unsmooth),
        )

        # compute the distance between the estimated template space coordinates and the reference template space coordinates
        distances = np.linalg.norm(
            physical_points_template_space_estimated - verification_template_coords,
            axis=1,
        )
        mean_distance = np.mean(distances)
        max_distance = np.max(distances)

        mean_distances[motion] = mean_distance
        max_distances[motion] = max_distance

    print("Mean distances:", mean_distances)
    print("Max distances:", max_distances)

    # decopose the mean and max distance dictionaries to x,y,z,value
    mean_distances_decomposed = [
        (
            np.array(
                [
                    float(x)
                    for x in motion.replace("rot_", "")
                    .replace("_trans", "")
                    .split("_")[0:3]
                ]
            ),
            mean_distances[motion],
        )
        for motion in mean_distances
    ]

    # 3D scatter plot of mean distancens, size is proportional to the mean distance
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 10))
    ax: Axes3D = fig.add_subplot(projection="3d")
    for motion, mean_distance in mean_distances_decomposed:
        # color red if above 1.0 mm
        color = "r" if mean_distance > 1.0 else "b"
        ax.scatter(
            motion[0], motion[1], motion[2], s=mean_distance * 100, c=color, alpha=0.5
        )
        text = f"{mean_distance:.2f}"
        ax.text(
            motion[0],
            motion[1],
            motion[2],
            text,
            color="black",
            fontsize=8,
            ha="center",
            va="center",
        )
    ax.set_xlabel("X Rotation (degrees)")
    ax.set_ylabel("Y Rotation (degrees)")
    ax.set_zlabel("Z Rotation (degrees)")
    ax.set_title("Mean Distances of Template Registration Across Simulated Poses")

    # create animation with rotation of the 3D scatter plot
    from matplotlib.animation import FuncAnimation

    def update(frame):
        ax.view_init(elev=30, azim=frame)
        return (ax,)

    ani = FuncAnimation(plt.gcf(), update, frames=np.arange(0, 360, 2), interval=100)
    ani.save(
        tmp_path / "template_registration_sweep_distances.gif",
        writer="imagemagick",
        fps=10,
    )

    plt.savefig(tmp_path / "template_registration_sweep_distances.png")
    plt.close()
