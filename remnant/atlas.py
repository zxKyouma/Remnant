"""Surface of the mouse brain from the Allen Common Coordinate Framework, version 3."""

import urllib.request

import numpy as np

from . import config

BRAIN_SURFACE = config.DATA / "allen_ccfv3" / "997.obj"
SOURCE = (
    "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/"
    "annotation/ccf_2017/structure_meshes/997.obj"
)


def download_brain_surface():
    if not BRAIN_SURFACE.exists():
        BRAIN_SURFACE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE, BRAIN_SURFACE)


def load_brain_surface():
    """Corners (um; anterior-posterior, dorsal-ventral, left-right), triangles and normals."""
    corners, normals, triangles = [], [], []
    with open(BRAIN_SURFACE) as file:
        for line in file:
            kind, *values = line.split() or [""]
            if kind == "v":
                corners.append([float(x) for x in values])
            elif kind == "vn":
                normals.append([float(x) for x in values])
            elif kind == "f":
                triangles.append([int(x.split("/")[0]) - 1 for x in values])
    return np.array(corners), np.array(triangles), np.array(normals)
