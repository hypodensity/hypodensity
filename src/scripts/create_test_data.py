from pathlib import Path
import numpy as np
import SimpleITK as sitk
from ncct_utils.rNCCTfunctions import template_reg
from regutils.simpleelastix_utils import itk2sitk, itk_resample, sitk2itk
from dicomutils.imageutils import sitk2montage
from ncct_utils import ncct_paths


def subject_symmetry():
    # read in case with this slices, register to template space with affine. Flip unaffected hemisphere to affected.
    cases_folder = Path("EXTERNAL_DATA")
    outputfolder = Path("EXTERNAL_DATA") / "sims"
    outputfolder.mkdir(exist_ok=True, parents=True)
    laterality = ["L", "L", "R"]
    template_image = sitk.ReadImage(ncct_paths.scct_unsmooth)
    template_center = template_image.TransformContinuousIndexToPhysicalPoint(
        [s / 2 for s in template_image.GetSize()]
    )
    for indx, case in enumerate(sorted(cases_folder.glob("C*nii"))):
        img = sitk.ReadImage(case)
        oututfolder_reg = outputfolder / f"{case.stem}_template_reg"
        oututfolder_reg.mkdir(exist_ok=True, parents=True)
        t2n_xfm, n2t_xfm, _ = template_reg(
            origncct=img,
            cachemode=False,
            fixedmask=sitk.ReadImage(ncct_paths.head_aura),
            outputfolder=oututfolder_reg,
            registration_parameters_url=ncct_paths.template_registration_parameters,
        )
        # cast to float
        img = sitk.Cast(img, sitk.sitkFloat32)
        # transform to template space, but keep the original spacing and size of the image.
        # the native FOV is larger, so we need to recalculate the origin to maintain the image centered in template space.
        # The fix point is the center of the image in template space and the FOV of the original image.

        # the directions are orthonormal so we can use the spacing and size to calculate the origin in template space.
        origin_in_template_space = (
            template_center - np.array(img.GetSize()) * np.array(img.GetSpacing()) / 2
        )

        n2t_xfm.SetParameter(
            0,
            "Spacing",
            [
                f"{img.GetSpacing()[0]}",
                f"{img.GetSpacing()[1]}",
                f"{img.GetSpacing()[2]}",
            ],
        )
        n2t_xfm.SetParameter(
            0,
            "Size",
            [f"{img.GetSize()[0]}", f"{img.GetSize()[1]}", f"{img.GetSize()[2]}"],
        )
        n2t_xfm.SetParameter(
            0,
            "Origin",
            [
                f"{origin_in_template_space[0]}",
                f"{origin_in_template_space[1]}",
                f"{origin_in_template_space[2]}",
            ],
        )
        # lets set affine and scale components to zero
        transform_parameters = list(n2t_xfm.GetParameter(0, "TransformParameters"))
        transform_parameters[3:6] = ["0", "0", "0"]
        transform_parameters[6:9] = ["1", "1", "1"]
        n2t_xfm.SetParameter(0, "TransformParameters", transform_parameters)

        img_resampled = itk_resample(sitk2itk(img), n2t_xfm)
        img_resampled_sitk = sitk.DICOMOrient(itk2sitk(img_resampled))

        sitk2montage(
            sitkimg=img_resampled_sitk,
            opname=outputfolder / f"{case.stem}_resampled_CASE.png",
            value_range=(0, 60),
            every_nth_slice=5,
        )
        sitk2montage(
            sitkimg=template_image,
            opname=outputfolder / f"{case.stem}_resampled_REFR.png",
            value_range=(0, 60),
            every_nth_slice=5,
        )

        img_resampled_arr = sitk.GetArrayFromImage(img_resampled_sitk)
        if laterality[indx] == "L":
            img_resampled_arr[:, :, (img_resampled_arr.shape[2] // 2) :] = np.flip(
                img_resampled_arr[:, :, 0 : img_resampled_arr.shape[2] // 2], axis=2
            )
        else:
            img_resampled_arr[:, :, 0 : img_resampled_arr.shape[2] // 2] = np.flip(
                img_resampled_arr[:, :, img_resampled_arr.shape[2] // 2 :], axis=2
            )

        img_resampled_mirr_sitk = sitk.GetImageFromArray(img_resampled_arr)
        img_resampled_mirr_sitk.CopyInformation(img_resampled_sitk)
        sitk2montage(
            sitkimg=img_resampled_mirr_sitk,
            opname=outputfolder / f"{case.stem}_resampled_MIRR.png",
            value_range=(0, 60),
            every_nth_slice=5,
        )

        sitk.WriteImage(
            img_resampled_mirr_sitk,
            outputfolder / "SYMMETRIC" / f"{case.stem}_resampled_symmetric.nii.gz",
        )


if __name__ == "__main__":
    subject_symmetry()
