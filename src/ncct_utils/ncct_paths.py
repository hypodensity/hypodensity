import os
from importlib import resources

resources_path = str(resources.files("ncct_utils").joinpath("resources"))
datafolder = str(resources.files("regutils").joinpath("data"))
scct_unsmooth = os.path.join(resources_path, "scct_unsmooth_RAI_C.nii.gz")
head_aura = os.path.join(resources_path, "template_mask_RAI_C.nii.gz")
affine_transform_template = os.path.join(
    resources_path, "affine_transform_template.txt"
)

two_d_transform_template = os.path.join(resources_path, "2dtrans_ident.txt")
three_d_transform_template = os.path.join(resources_path, "3dtrans_ident.txt")


template_registration_parameters = os.path.join(
    resources_path, "affineDTI_template.txt"
)

affine_param_map = os.path.join(resources_path, "affine_param_map.txt")
bspline_param_map = os.path.join(resources_path, "bspline_param_map.txt")

# ICV + CSF network (2.5D MONAI UNet, ~/CODE/monai_ncct run finished_v6_20261218_234603,
# last.pt, LPS orientation). sha256 36ade9cdabbe21a571e844d5cffd7cbb465818e3b12985a97b886a1f84f9b70d
ncct_seg_checkpoint = os.path.join(resources_path, "ncct_seg_finished_v6.pt")
