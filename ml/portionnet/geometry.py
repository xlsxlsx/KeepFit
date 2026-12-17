"""Lossless-to-float-tolerance shape/scale separation in source coordinates.

Native lengths are not metres unless independently verified. Targets are never
used to derive dimensions, normalize a cloud, or calibrate coordinate units.
"""
import numpy as np

SCALE_FIELDS = ['radius_native', 'extent_x_native', 'extent_y_native', 'extent_z_native']


def separate_shape_scale(points):
    points = np.array(points, dtype=np.float32, copy=True)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError('Expected finite XYZ point cloud')
    extent = np.ptp(points, axis=0)
    centroid = points.mean(axis=0)
    centered = points - centroid
    radius = np.linalg.norm(centered, axis=1).max()
    if radius <= 0 or np.any(extent <= 0):
        raise ValueError('Degenerate point cloud')
    normalized = centered / radius
    scale = np.concatenate([np.array([radius], dtype=np.float32), extent])
    return normalized, scale, centroid


def reconstruct_native(normalized, scale, centroid):
    return normalized * scale[0] + centroid
