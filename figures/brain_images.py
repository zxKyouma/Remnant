"""Images of the mouse brain for Figure 1A, made from the Allen CCFv3 (see assets/CREDITS.md).

Reads 997.obj, average_template_25.nrrd and annotation_25.nrrd from <data>/allen_ccfv3 and saves
results/brain_images.npz.
"""

import gzip

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, zoom

from remnant import atlas, config

# Atlas axes in um: front to back, top to bottom, left to right. Bregma lies at about 5400, 5700.
BREGMA_AP, MIDLINE = 5400, 5700
ALM_ANTERIOR, ALM_LATERAL = 2500, 1500
ALM_AP = BREGMA_AP - ALM_ANTERIOR
ALM_ML = (MIDLINE - ALM_LATERAL, MIDLINE + ALM_LATERAL)
LIGHT = np.array([0x23, 0x70, 0xCD]) / 255

SURFACE_WIDTH = 1000
MARGIN = 150
SPOT_RADIUS = 500
TISSUE = np.array([0.945, 0.875, 0.85])

TEMPLATE, AREAS = "average_template_25.nrrd", "annotation_25.nrrd"
VOXEL = 25
VOLUME_SHAPE = (528, 320, 456)
ENLARGE = 6
DARK_TISSUE, PALE_TISSUE = np.array([0.50, 0.43, 0.41]), np.array([0.99, 0.94, 0.92])


def unit(vectors):
    return vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-9)


def points_on_triangles(corners, normals, pixels_per_um, rng):
    """Random points on the triangles, about five per pixel, and their normals."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 * pixels_per_um**2
    count = np.clip((area * 5).astype(int) + 5, 5, 3000)
    triangle = np.repeat(np.arange(len(corners)), count)
    u, v = rng.random(len(triangle)), rng.random(len(triangle))
    outside = u + v > 1
    u[outside], v[outside] = 1 - u[outside], 1 - v[outside]
    share = np.c_[1 - u - v, u, v][:, :, None]
    return (corners[triangle] * share).sum(1), unit((normals[triangle] * share).sum(1))


def brain_from_above():
    """RGBA image of the brain surface with light on ALM in both hemispheres, and the two sites."""
    vertices, triangles, normals = atlas.load_brain_surface()
    middle = (vertices.max(0) + vertices.min(0)) / 2
    middle[2] = MIDLINE

    def to_view(points):
        """Right, front, up."""
        ap, dv, ml = (points - middle).T
        return np.column_stack([ml, -ap, -dv])

    sites = []
    for ml in ALM_ML:
        near = np.hypot(vertices[:, 0] - ALM_AP, vertices[:, 2] - ml) < 150
        sites.append([ALM_AP, vertices[near, 1].min(), ml])
    sites = to_view(np.array(sites, float))
    vertices = to_view(vertices)
    normals = np.column_stack([normals[:, 2], -normals[:, 0], -normals[:, 1]])
    low, high = vertices[:, :2].min(0) - MARGIN, vertices[:, :2].max(0) + MARGIN
    scale = SURFACE_WIDTH / (high - low)[0]
    height = int((high - low)[1] * scale)

    facing = normals[triangles].mean(1)[:, 2] > -0.05
    points, directions = points_on_triangles(
        vertices[triangles[facing]], normals[triangles[facing]], scale, np.random.default_rng(0)
    )
    column = np.clip(((points[:, 0] - low[0]) * scale).astype(int), 0, SURFACE_WIDTH - 1)
    row = np.clip((height - 1 - (points[:, 1] - low[1]) * scale).astype(int), 0, height - 1)
    from_below = np.argsort(points[:, 2], kind="stable")
    position = np.full((height, SURFACE_WIDTH, 3), np.nan)
    direction = np.zeros((height, SURFACE_WIDTH, 3))
    position[row[from_below], column[from_below]] = points[from_below]
    direction[row[from_below], column[from_below]] = directions[from_below]

    image = shade_surface(position, direction, sites)
    pixels = np.column_stack(
        [(sites[:, 0] - low[0]) * scale, height - 1 - (sites[:, 1] - low[1]) * scale]
    )
    return image, pixels


def shade_surface(position, direction, sites):
    """Colors of the surface: lit from the upper left, darker in the folds, blue around ALM."""
    seen = np.isfinite(position[..., 2])
    elevation = np.where(seen, position[..., 2], 0)

    def smooth(values, width):
        weight = np.maximum(gaussian_filter(seen.astype(float), width), 1e-6)
        return gaussian_filter(np.where(seen, values, 0), width) / weight

    normal = unit(np.dstack([smooth(direction[..., i], 2.2) for i in range(3)]))
    fine = smooth(elevation, 2)
    depth = sum(smooth(elevation, width) - fine for width in (14, 40)) / 2
    fold = np.clip(np.clip(depth / 420, -0.25, 1), 0, 1)
    lamp = np.array([-0.45, 0.55, 0.75])
    lamp /= np.linalg.norm(lamp)
    halfway = lamp + [0, 0, 1]
    halfway /= np.linalg.norm(halfway)
    diffuse = np.clip(normal @ lamp, 0, 1)[..., None]
    gloss = np.clip(normal @ halfway, 0, 1)[..., None] ** 28
    rim = (1 - np.clip(normal[..., 2], 0, 1)) ** 2.5
    brightness = 0.66 + 0.38 * diffuse[..., 0] - 0.36 * fold - 0.10 * rim
    color = TISSUE * np.clip(brightness, 0.42, 1.06)[..., None] + 0.10 * gloss

    ground = np.nan_to_num(position)
    for site in sites:
        distance = np.hypot(ground[..., 0] - site[0], ground[..., 1] - site[1])
        spot = 0.93 / (1 + np.exp((distance - SPOT_RADIUS) / 28))
        halo = 0.42 * np.exp(-(np.clip(distance - 480, 0, None) ** 2) / (2 * 330.0**2))
        light = np.where(ground[..., 2] > 0, np.maximum(spot, halo), 0)[..., None]
        color = color * (1 - light) + light * (LIGHT * (0.72 + 0.45 * diffuse) + 0.12 * gloss)
    return to_image(color, gaussian_filter(seen.astype(float), 1.2))


def to_image(color, opacity):
    return (np.dstack([np.clip(color, 0, 1), np.clip(opacity, 0, 1)]) * 255).astype(np.uint8)


def read_volume(name, kind):
    data = (atlas.BRAIN_SURFACE.parent / name).read_bytes()
    start = data.index(b"\n\n") + 2
    values = np.frombuffer(gzip.decompress(data[start:]), kind)
    return values.reshape(VOLUME_SHAPE, order="F")


def slice_through_alm():
    """RGBA image of a coronal slice with light on ALM, its two sites in pixels, um per pixel."""
    ap = ALM_AP // VOXEL
    brightness = read_volume(TEMPLATE, "<u2")[ap - 1 : ap + 2].mean(0)
    in_brain = read_volume(AREAS, "<u4")[ap] > 0
    tissue = binary_fill_holes(gaussian_filter(in_brain.astype(float), 1) > 0.5)
    rows, columns = np.where(tissue)
    top, left = rows.min() - 6, columns.min() - 6
    part = np.s_[top : rows.max() + 6, left : columns.max() + 6]
    sites = []
    for ml in ALM_ML:
        column = ml // VOXEL
        surface = np.flatnonzero(tissue[:, column])[0]
        sites.append([(column - left + 0.5) * ENLARGE, (surface - top) * ENLARGE])

    image = zoom(brightness[part], ENLARGE, order=3)
    outline = gaussian_filter(zoom(tissue[part].astype(float), ENLARGE, order=1), 2)
    opacity = np.clip((outline - 0.35) / 0.3, 0, 1)
    low, high = np.percentile(image[opacity > 0.9], [1, 99.5])
    value = np.clip((image - low) / (high - low), 0, 1)[..., None] ** 0.8
    color = DARK_TISSUE * (1 - value) + PALE_TISSUE * value
    y, x = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    pixels_per_mm = 1000 * ENLARGE / VOXEL
    for site_x, site_y in sites:
        across = (x - site_x) / (0.30 * pixels_per_mm)
        down = np.clip(y - site_y, 0, None) / (0.75 * pixels_per_mm)
        light = 0.85 * np.exp(-(across**2) - down**2)[..., None]
        color = color * (1 - light) + light * LIGHT * (0.55 + 0.6 * value)
    return to_image(color, opacity), np.array(sites, float), VOXEL / ENLARGE


def missing_files():
    folder = atlas.BRAIN_SURFACE.parent
    needed = (atlas.BRAIN_SURFACE.name, TEMPLATE, AREAS)
    return [name for name in needed if not (folder / name).exists()]


def main():
    missing = missing_files()
    if missing:
        print(f"No brain images: {', '.join(missing)} not in {atlas.BRAIN_SURFACE.parent}")
        print("figures/assets/CREDITS.md tells where to get them")
        return
    surface, surface_sites = brain_from_above()
    section, section_sites, um_per_pixel = slice_through_alm()
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.RESULTS / "brain_images.npz",
        surface=surface,
        surface_sites=surface_sites,
        section=section,
        section_sites=section_sites,
        section_um_per_pixel=um_per_pixel,
    )


if __name__ == "__main__":
    main()
