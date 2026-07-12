
import imageio


import itk
import numpy as np
import SimpleITK as sitk

from dicomutils.dicomutils import sitk2generic_ct
from ncct_utils import ncct_paths

from ncct_utils.rNCCTfunctions import import_input, template_reg
from regutils.simpleelastix_utils import itk2sitk, itk_resample, sitk2itk
from dicomutils.imageutils import sitk2montage
from pathlib import Path
from ncct_utils.rncct_config import rNCCTConfig
from ncct_utils.rncct_process import  process


NCCT_PATH = ""


def voxel_coord_to_lesion(vcoord_x_y_z: tuple[int, int, int], radius: float, ncct: sitk.Image) -> np.array:
    spacing = ncct.GetSpacing()
    size = ncct.GetSize()
    z, y, x = np.meshgrid(
        np.arange(0, size[2]),
        np.arange(0, size[1]),
        np.arange(0, size[0]),
        indexing="ij",
    )


    dist = np.sqrt((
    np.square(spacing[2] * (z - vcoord_x_y_z[2]))
    + np.square(spacing[1] * (y - vcoord_x_y_z[1]))
    + np.square(spacing[0] * (x - vcoord_x_y_z[0]))
    ))
    #dist[point_index_pertubation[2] , point_index_pertubation[1] , point_index_pertubation[0] ]
    ball_mask = dist < radius
    return ball_mask
    
def simcases(ncct: sitk.Image, depression: float, radius: float = 10,vcoord_x_y_z = (142, 237, 10),
            motionscheme: list[tuple[float,float,float,float,float,float]] =((0,0,0,0,0,0),)) -> dict[str,tuple[sitk.Image,sitk.Image,itk.Euler3DTransform]]:
    motion_img_dict = {}

    lesion_mask = voxel_coord_to_lesion(vcoord_x_y_z,radius,ncct)
    lesion_mask_img = sitk.GetImageFromArray(lesion_mask.astype(np.uint8))
    lesion_mask_img.CopyInformation(ncct)



    for motion in motionscheme:
        euler_transform = sitk.Euler3DTransform()
        euler_transform.SetRotation(np.deg2rad(motion[0]), np.deg2rad(motion[1]), np.deg2rad(motion[2]))
        euler_transform.SetTranslation((motion[3], motion[4], motion[5]))

        print(f"Rotation: {motion[0:3]}, Translation: {motion[3:6]}")

        ncct_hu4_img_rot = sitk.Resample(ncct, euler_transform, sitk.sitkLinear, -1024, ncct.GetPixelID(  ))
        lesion_mask_rot = sitk.Resample(lesion_mask_img, euler_transform, sitk.sitkNearestNeighbor, 0, lesion_mask_img.GetPixelID())
        ncct_hu4_img_rot_arr = sitk.GetArrayFromImage(ncct_hu4_img_rot)
        lesion_mask_rot_arr = sitk.GetArrayFromImage(lesion_mask_rot)
        ncct_hu4_img_rot_arr[lesion_mask_rot_arr > 0] = ncct_hu4_img_rot_arr[lesion_mask_rot_arr > 0] - depression
        ncct_hu4_img_rot = sitk.GetImageFromArray(ncct_hu4_img_rot_arr)
        ncct_hu4_img_rot.CopyInformation(ncct)
    
        motion_img_dict[f"rot_{motion[0]}_{motion[1]}_{motion[2]}_trans_{motion[3]}_{motion[4]}_{motion[5]}"] = (ncct_hu4_img_rot, lesion_mask_rot, euler_transform)
    return motion_img_dict


def template_sim():
    tdir = Path("/home/sorenc/Desktop/NCCT_SIM/")
    tdir.mkdir(exist_ok=True)
    # read in case
    dicom_url = Path(NCCT_PATH)

    ncct_imported, _ = import_input(dicom_url, output_path=tdir)
    ncct_itk = sitk2itk(ncct_imported)
    # register to template
    t2n, n2t, _ = template_reg(
        origncct=ncct_imported, outputfolder=tdir, cachemode=True
    )

    t2n.SetParameter("DefaultPixelValue", "-1024")
    template_like_native = itk_resample(
        sitk2itk(sitk.ReadImage(ncct_paths.scct_unsmooth)), t2n
    )

    template_like_native_sitk = itk2sitk(template_like_native)

    sitkimg, _, _ = simcases(template_like_native_sitk, depression=2, radius=10)

    sitk.WriteImage(sitkimg, tdir / "simulated_lesion.nii.gz")

    sitk2generic_ct(sitkimg, tdir / "DCM")



def symmetry_lesion_sim():
    z_rotations: list[int] = [-45,-30,-15,0,15,30,45]
    y_rotations: list[int] = [-20,-10,0,10,20]

    motionscheme = [(0, y_rot, z_rot, 0, 0, 0) for z_rot in z_rotations for y_rot in y_rotations]
    depression = 3
    for case in sorted(Path("EXTERNAL_DATA/sims/SYMMETRIC/").glob("*resampled_symmetric.nii.gz")):
        img = sitk.ReadImage(case)

        coord_x_y_z = (162, 237,img.GetSize()[2]//2) 



        sim_imgs = simcases(img, depression=depression, radius=10,vcoord_x_y_z=coord_x_y_z,motionscheme=motionscheme)
        
        for sim_name, (sim_img, sim_mask) in sim_imgs.items():
            sitk.WriteImage(sim_img, case.parent / f"{case.stem[0]}_{sim_name}.nii.gz")
            sitk2montage(sitkimg=sim_img, opname= case.parent.parent / f"{case.stem[0]}_{sim_name}.png",
                            value_range=(0, 60),every_nth_slice=5)
            sitk2montage(sitkimg=sim_img, value_range=(0, 60), maskovl=sim_mask, opname= case.parent.parent / f"{case.stem[0]}_{sim_name}_mask.png",
                            every_nth_slice=5)



def run_symmetric_with_lesion():
    for case in sorted(Path("EXTERNAL_DATA/sims").glob("*_rot*trans*.nii.gz")):

        runconfig = rNCCTConfig(input=str(case), output=str(case.parent / f"{case.stem}_rncct"), caching=True,thin2thick=True, debug=True)
        process(runconfig)


def movie():

    for case in ["A","B","C"]:
        vid =  imageio.get_writer(f'/home/sorenc/CODE/hypodensity/EXTERNAL_DATA/{case}_video.mp4', fps=4,codec="libx264",
format="FFMPEG")
        for sim in sorted(Path("EXTERNAL_DATA/sims").glob(f"{case}_*rncct")):
            rncct_w_ovl = imageio.imread(str(sim / "10_depression_rgb" / "rNCCT_A.png"))
            vid.append_data(rncct_w_ovl)
        vid.close()

if __name__ == "__main__":
    pass
    #template_sim()
    #subject_symmetry()
    #symmetry_lesion_sim()
    #run_symmetric_with_lesion()
    #movie()