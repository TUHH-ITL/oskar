"""Pure NumPy filters used to prepare local collision clouds."""

from __future__ import annotations

import numpy as np


def transform_points(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Apply a 3x3 rotation and 3-vector translation to XYZ points."""
    points = _points(points)
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)
    return points @ rotation.T + translation


def clip_range(
    points: np.ndarray,
    sensor_origin: np.ndarray,
    min_range: float,
    max_range: float,
) -> np.ndarray:
    """Keep finite points whose distance from the sensor lies in the range."""
    points = _points(points)
    origin = np.asarray(sensor_origin, dtype=np.float64).reshape(3)
    distances = np.linalg.norm(points - origin, axis=1)
    return points[(distances >= min_range) & (distances <= max_range)]


def crop_roi(points: np.ndarray, center: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Keep points inside an axis-aligned box centered at *center*."""
    points = _points(points)
    center = np.asarray(center, dtype=np.float64).reshape(3)
    half_size = np.asarray(size, dtype=np.float64).reshape(3) / 2.0
    return points[np.all(np.abs(points - center) <= half_size, axis=1)]


def carve_target(
    points: np.ndarray,
    center: np.ndarray,
    diameter: float,
    margin: float,
) -> np.ndarray:
    """Remove points at or inside the target blossom's carve sphere."""
    points = _points(points)
    center = np.asarray(center, dtype=np.float64).reshape(3)
    radius = max(0.0, float(diameter) / 2.0 + float(margin))
    distances = np.linalg.norm(points - center, axis=1)
    return points[distances > radius]


def carve_corridor(
    points: np.ndarray,
    start: np.ndarray,
    axis: np.ndarray,
    length: float,
    radius: float,
    behind: float = 0.0,
) -> np.ndarray:
    """Remove points inside the cylinder from *start* along *axis* for *length*.

    *behind* extends the cylinder that far past *start*, against the axis.
    """
    points = _points(points)
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(axis)
    if length <= 0.0 or radius <= 0.0 or norm < 1e-12:
        return points
    axis = axis / norm
    relative = points - np.asarray(start, dtype=np.float64).reshape(3)
    along = relative @ axis
    across = np.linalg.norm(relative - np.outer(along, axis), axis=1)
    inside = (along >= -max(0.0, float(behind))) & (along <= length) & (across <= radius)
    return points[~inside]


def carve_spheres(points: np.ndarray, centers: np.ndarray, radius: float) -> np.ndarray:
    """Remove points within *radius* of any of *centers*."""
    points = _points(points)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    if radius <= 0.0 or not len(centers) or not len(points):
        return points
    from scipy.spatial import cKDTree
    distances, _ = cKDTree(centers).query(points, distance_upper_bound=radius)
    return points[distances > radius]


def depth_to_points(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    stride: int = 1,
) -> np.ndarray:
    """Back-project a metric depth image into optical-frame XYZ, every stride-th pixel."""
    depth = np.asarray(depth, dtype=np.float64)[::stride, ::stride]
    rows, cols = np.indices(depth.shape)
    u = cols * stride
    v = rows * stride
    points = np.stack([(u - cx) * depth / fx, (v - cy) * depth / fy, depth], axis=-1)
    points = points.reshape(-1, 3)
    return points[np.all(np.isfinite(points), axis=1) & (points[:, 2] > 0.0)]


def voxel_downsample(points: np.ndarray, leaf_size: float) -> np.ndarray:
    """Keep one source point nearest each voxel center, deterministically."""
    points = _points(points)
    leaf_size = float(leaf_size)
    if leaf_size <= 0.0:
        raise ValueError('leaf_size must be positive')
    if len(points) == 0:
        return points.copy()

    keys = np.floor(points / leaf_size).astype(np.int64)
    centers = (keys.astype(np.float64) + 0.5) * leaf_size
    distances = np.sum((points - centers) ** 2, axis=1)
    order = np.lexsort((np.arange(len(points)), distances,
                        keys[:, 2], keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    first_in_voxel = np.concatenate((
        [True], np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)))
    return points[order[first_in_voxel]]


def _points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return points.reshape(0, 3)
    points = points.reshape(-1, 3)
    return points[np.all(np.isfinite(points), axis=1)]


def half_width_m(wood: np.ndarray, depth: np.ndarray, fx: float) -> np.ndarray:
    """Per wood pixel, the metric half-width of the widest branch disc covering it.

    A wood pixel q is the centre of a disc of dist(q) px inside the mask, which
    is dist(q) * depth(q) / fx metres. Each pixel takes the largest such value
    among the discs covering it, so a branch cross-section shares one width.
    Radii are binned geometrically for speed.
    """
    import cv2

    dist = cv2.distanceTransform(wood.astype(np.uint8), cv2.DIST_L2, 5)
    with np.errstate(invalid='ignore'):
        metric = np.where(wood & np.isfinite(depth), dist * depth / fx, 0).astype(np.float32)
    out = np.zeros_like(metric)
    edges = np.unique(np.ceil(np.geomspace(1, max(2.0, dist.max() + 1), 24)).astype(int))
    low = 0
    for radius in edges:
        ring = (dist > low) & (dist <= radius)
        low = radius
        if ring.any():
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            out = np.maximum(out, cv2.dilate(np.where(ring, metric, 0), kernel))
    return np.where(wood, out, 0)


def thick_wood(wood: np.ndarray, depth: np.ndarray, fx: float, min_half_width_m: float,
               scale: float = 1.0) -> np.ndarray:
    """Wood pixels with finite depth on branches at least min_half_width_m thick.

    scale < 1 measures the width on a downscaled mask, which is much faster.
    """
    import cv2

    wood = wood & np.isfinite(depth)
    if min_half_width_m <= 0:
        return wood
    h, w = wood.shape
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = cv2.resize(wood.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        small_depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        widths = half_width_m(small, small_depth, fx * scale)
        widths = cv2.resize(widths, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        widths = half_width_m(wood, depth, fx)
    return wood & (widths >= min_half_width_m)


def wood_chord_m(wood: np.ndarray, depth: np.ndarray, fx: float, scale: float = 1.0) -> np.ndarray:
    """Per wood pixel, how deep a round branch reaches behind the seen surface (m).

    A pixel e metres in from the mask edge of a branch w metres in half-width sees
    the branch at w - e off its axis, where the cross-section is
    2 * sqrt(w^2 - (w - e)^2) deep: 2w on the axis, nothing at the edge.
    """
    import cv2

    wood = wood & np.isfinite(depth)
    h, w = wood.shape
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = cv2.resize(wood.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        small_depth = cv2.resize(np.where(wood, depth, np.nan).astype(np.float32), size,
                                 interpolation=cv2.INTER_NEAREST)
        chord = wood_chord_m(small, small_depth, fx * scale)
        return np.where(wood, cv2.resize(chord, (w, h), interpolation=cv2.INTER_NEAREST), 0)
    half = half_width_m(wood, depth, fx)
    dist = cv2.distanceTransform(wood.astype(np.uint8), cv2.DIST_L2, 5)
    with np.errstate(invalid='ignore'):
        edge = np.where(wood, np.minimum(dist * depth / fx, half), 0)
    chord = 2.0 * np.sqrt(np.clip(half ** 2 - (half - edge) ** 2, 0.0, None))
    return np.where(wood, chord, 0).astype(np.float32)


def filled_depths(depth: np.ndarray, chord: np.ndarray, step: float, limit: float):
    """Depth images step, 2 step, ... behind the surface, each kept where the
    branch reaches that deep (chord), up to limit."""
    layers = []
    for k in range(1, int(limit / step + 1e-9) + 1):
        offset = k * step
        reach = chord >= offset
        if not reach.any():
            break
        layers.append(np.where(reach, depth + offset, np.nan))
    return layers
