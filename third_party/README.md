# Third-party components

RAMPS bundles SynthStrip and SynthSeg. All files are unmodified copies of the originals listed below.

## SynthStrip (`synthstrip/`)

Hoopes A, Mora JS, Dalca AV, Fischl B, Hoffmann M. SynthStrip: skull-stripping for any
brain image. NeuroImage. 2022:119474. https://doi.org/10.1016/j.neuroimage.2022.119474

| File | Source | Licence | SHA-256 |
|---|---|---|---|
| `mri_synthstrip` | https://github.com/freesurfer/freesurfer/blob/7eb846079b0dc0c92e8313205a3d2387b5c7a354/mri_synthstrip/mri_synthstrip | FreeSurfer Software License, see `synthstrip/LICENSE-FreeSurfer.txt` | `d674926f56393e3ead4eeb4a53a3b41de16f822469d653e33cdfe9d69c3185a2` |
| `synthstrip.1.pt` | https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/requirements/synthstrip.1.pt | CC BY 4.0, https://creativecommons.org/licenses/by/4.0  | `37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33` |

## SynthSeg (`SynthSeg/`)

Billot B, Greve DN, Puonti O, et al. SynthSeg: Segmentation of brain MRI scans of any
contrast and resolution without retraining. Medical Image Analysis. 2023;86:102789.
https://doi.org/10.1016/j.media.2023.102789

Billot B, Magdamo C, Cheng Y, Arnold SE, Das S, Iglesias JE. Robust machine learning
segmentation for large-scale analysis of heterogeneous clinical brain MRI datasets.
PNAS. 2023;120(9):e2216399120. https://doi.org/10.1073/pnas.2216399120

| File | Source | Licence | SHA-256 |
|---|---|---|---|
| All files except `models/` | https://github.com/BBillot/SynthSeg/tree/2a2aa3bbfccb83f8253a51ca8b329b9938a2646d | Apache 2.0 | — |
| `models/synthseg_2.0.h5` | `SynthSeg_models.zip`, https://github.com/BBillot/SynthSeg/issues/114 | Apache 2.0 | `f190bfd742f450ef3ca2c9df9ed4d2e0232b3a74471da5e51b7770bacdf80c3e` |
| `models/synthseg_parc_2.0.h5` | `SynthSeg_models.zip`, https://github.com/BBillot/SynthSeg/issues/114 | Apache 2.0 | `83bb1de76fb6f173c6dacacd433f81209fc6abb1dbc179a930ec06ecabbeb684` |

These tools are for research use only and are not approved for clinical use.
