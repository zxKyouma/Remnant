# Sources of the drawing in Figure 1A

## Mouse head: `mouse_head.json`

- Title: "mouse brain diagram", SciDraw, 23 June 2020
- Author: given in the Zenodo record as "SciDraw Test". The file itself names no author.
- Source: https://doi.org/10.5281/zenodo.3905393
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Changes: the outlines were read from the SVG file and turned so that the nose points up. The
  drawing of the brain was removed and only its position kept. In the figure, the head and the ears
  were filled with color, and the spouts and the pole were added.

## Brain surface and slice (not included here)

Both come from the Allen Mouse Brain Common Coordinate Framework, version 3 (Wang et al., 2020,
Cell 181, 936-953). They are not part of this repository. Please read the terms of use of the Allen
Institute before you share images made from them. To draw them, save three files in the folder
`allen_ccfv3` of the data folder and run `python figures/brain_images.py`:

| File | Content | Size |
|---|---|---|
| `997.obj` | Surface of the whole brain | 6.8 MB |
| `average_template_25.nrrd` | Average brain, 25 um voxels | 33 MB |
| `annotation_25.nrrd` | Areas (2017 version), 25 um voxels | 4 MB |

`python -m remnant.download atlas` fetches the first file. The two volumes are offered by the
Allen Institute with the same framework (https://atlas.brain-map.org). Without the images, Figure 1A
is drawn with the head and the trial only.
