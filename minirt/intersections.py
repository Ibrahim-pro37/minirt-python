"""Пересечения пакета единичных лучей. Промах обозначается +inf."""

import numpy as np
from numpy.typing import NDArray

from .scene import Object, Plane, Sphere, Vec
from .vectors import dot, normalize

EPS = 1e-4
PARALLEL = 1e-12


def intersect_sphere(origins: Vec, directions: Vec, obj: Sphere) -> Vec:
    oc = origins - obj.center
    b = dot(oc, directions)
    disc = b * b - dot(oc, oc) + obj.radius**2
    root = np.sqrt(np.maximum(disc, 0))
    near, far = -b - root, -b + root
    return np.where((disc >= 0) & (far > EPS), np.where(near > EPS, near, far), np.inf)


def intersect_plane(origins: Vec, directions: Vec, obj: Plane) -> Vec:
    denominator = dot(directions, obj.normal)
    valid = np.abs(denominator) > PARALLEL
    t = dot(obj.point - origins, obj.normal) / np.where(valid, denominator, 1.0)
    return np.where(valid & (t > EPS), t, np.inf)


def intersect(origins: Vec, directions: Vec, obj: Object) -> Vec:
    if isinstance(obj, Sphere):
        return intersect_sphere(origins, directions, obj)
    if isinstance(obj, Plane):
        return intersect_plane(origins, directions, obj)
    raise NotImplementedError("цилиндр")


def normal_at(obj: Object, points: Vec) -> Vec:
    if isinstance(obj, Sphere):
        return normalize(points - obj.center)
    if isinstance(obj, Plane):
        return np.broadcast_to(obj.normal, points.shape)
    raise NotImplementedError("цилиндр")


def closest_hit(
    origins: Vec, directions: Vec, objects: list[Object]
) -> tuple[Vec, NDArray[np.intp]]:
    """Расстояние и индекс ближайшей поверхности, при промахе индекс -1."""
    best = np.full(directions.shape[:-1], np.inf)
    index = np.full(best.shape, -1, dtype=np.intp)
    for i, obj in enumerate(objects):
        t = intersect(origins, directions, obj)
        nearer = t < best
        index[nearer] = i
        np.minimum(best, t, out=best)
    return best, index
