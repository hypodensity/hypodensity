# Hypodensity maps

This repo enables Non-contrast CT (NCCT) hypodensity quantification relative to the contralateral mirror region.

Given a head NCCT scan, `hypodensity` computes a 3D mirror registration, and produces a map of Hounsfield Unit (HU) depression relative to the contralateral hemisphere. The pipeline is designed for stroke-related analysis and outputs lesion volume estimates at configurable HU thresholds.

## Key Output
The main output is the pct_depression.nii.gz map which is a scalar image that reflects the relative depression in percent, relative to the contralateral mirror region. For example, a value of 5.4 in this image means that this location is 5.3% lower than the mirror location.
This output is also easily viewed from the rNCCT_A.png file which can be toggled with rNCCT_B.png to compare the calculated hypodensity precentages with the non contrast CT input image. 
![Toggle between the relative hypodensity and the original non-contrast CT image](images/toggle.gif)

Secondarily, the realtive hypodensity image is also output in a version that can be configured with arbitrary thresholds of the relative hypodensity value. The defaults are 1% and 4.9% relative hypodensity and for the above case the thresholded lesion map will appear as below. Note, the 1% threshold will typically contain large regions without pathology simply because of natural anatomical variation and/or image noise effects, but conversely it is very sensitive to subtle pathological changes too.
![Thresholded lesion overlay along with lesion volume quantification](images/masks_RGB_overlay.png)

## Interpretation

The relative hypodensity map is a quantitative (HU ratio, unitless) map with the following properties:
- Each voxel value represents a ratio between an area centered on the voxel with a an area centered on the contralateral voxel
- The map values are quantitative, it is not based on an AI model
- The map values are sensitive to natural assymetry, old lesions, artefacts, high levels of image noise. So in these situation you will see larger relative hypodensities not related to pathology. The posterior fossa often has assymetric artefacts.  
- The mirroring has been performed using a non-linear registration [Klein et al., 2010](#citation)


## Pipeline overview

DICOM/NIfTI input → template registration → brain masking → flip-to-self registration → CSF-aware masking → Gaussian smoothing → HU depression map → lesion volume summaries

## Installation

Requires Python 3.10 or later.

```bash
git clone git@github.com:hypodensity/hypodensity.git
cd hypodensity
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

```bash
run_rncct -i /path/to/dicom_folder -o /path/to/output_folder
```

NIfTI input is also supported:

```bash
run_rncct -i /path/to/scan.nii.gz -o /path/to/output_folder
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `-i` | — | Input: DICOM folder (single series) or NIfTI file |
| `-o` | — | Output folder (DICOM format) |
| `-t` | off | Resample thin slices (<3 mm) to ~5 mm spacing |
| `--thresholds` | `1,4.9` | Comma-separated HU depression thresholds for volume calculation |
| `--colormap_range` | `3,10` | Colormap percentile range for overlay rendering |
| `--xy_std` | `5.0` | Gaussian smoothing sigma in the XY plane (in mm) |
| `--z_std` | `5.0` | Gaussian smoothing sigma along Z (in mm) |
| `--max_accept_HU` | `45.0` | Ignore voxels above this HU value |
| `-d` | off | Debug mode: produce additional outputs (e.g. registration movies) |
| `--version` | — | Print version and exit |

## Output

The output folder contains a DICOM series with the HU depression overlay alongside a summary of lesion volumes at each configured threshold.

## Citation

If you use this software in research, please cite:

- Christensen, S. et al. *Semiautomated Detection of Early Infarct Signs on Noncontrast CT Improves Interrater Agreement.* Stroke, 54(12):3090–3096, 2023. [DOI: 10.1161/STROKEAHA.123.044058](https://doi.org/10.1161/STROKEAHA.123.044058)


## References

- Klein, S. et al. *elastix: a toolbox for intensity-based medical image registration.* IEEE Transactions on Medical Imaging, 29(1):196–205, January 2010.


## Help
Please use the dscussion tab in the github link


## Development: Performance Characterization

Use the repository script below to run a reproducible performance characterization against a reference run.

```bash
python scripts/perf_characterize.py --repo-root <repo_root> --test-case-parent-folder <test_case_parent_folder> --reference-result-folder <reference_result_folder> [--case-regex REGEX]
```

Example:

```bash
python scripts/perf_characterize.py \
  --repo-root /home/sorenc/CODE/hypodensity \
  --test-case-parent-folder /mnt/NAS/DATABASES/SOURCE_DATA \
  --reference-result-folder /mnt/NAS/DATABASES/RUNS/HYPODENSITY/0.1.dev19+g819909947.d20260716

# Run only cases matching the regex
python scripts/perf_characterize.py \
  --repo-root /home/sorenc/CODE/hypodensity \
  --test-case-parent-folder /mnt/NAS/DATABASES/SOURCE_DATA \
  --reference-result-folder /mnt/NAS/DATABASES/RUNS/HYPODENSITY/0.1.dev19+g819909947.d20260716 \
  --case-regex '^C(01|02|10)$'
```

The script will:

1. Verify there are no uncommitted tracked changes in the repository.
2. Build the package with `uv build`.
3. Run `run_performance_cases` on the provided test-case folder.
4. If `--case-regex` is supplied, only matching case IDs are processed.
5. Run `summarize_performance` comparing the reference folder and the newly generated run folder.


## License

MIT — see [LICENSE](LICENSE).

This project uses data from [neurolabusc/Clinical](https://github.com/neurolabusc/Clinical), which is licensed under the BSD 2-Clause License (Copyright © 2021 Chris Rorden). See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for the full text.

## 