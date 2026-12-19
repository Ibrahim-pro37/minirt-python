"""Пересечения пакета единичных лучей. Промах обозначается +inf."""

import numpy as np
from numpy.typing import NDArray

from .scene import Cone, Cylinder, Object, Plane, Sphere, Vec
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


def _roots(a: Vec, b: Vec, c: Vec) -> tuple[Vec, Vec]:
    """Решаем a*t² + 2*b*t + c = 0. Отсеивание по высоте выполняется позже."""
    disc = b * b - a * c
    valid = (np.abs(a) > PARALLEL) & (disc >= 0)
    root = np.sqrt(np.maximum(disc, 0.0))
    denom = np.where(valid, a, 1.0)
    first = np.where(valid, (-b - root) / denom, np.inf)
    second = np.where(valid, (-b + root) / denom, np.inf)
    # У конуса луч может быть параллелен образующей, тогда уравнение линейно.
    linear = (np.abs(a) <= PARALLEL) & (np.abs(b) > PARALLEL)
    first = np.where(linear, -c / (2 * np.where(linear, b, 1.0)), first)
    return first, second


def _bounded(t: Vec, m: Vec, dm: Vec, low: float, high: float) -> Vec:
    height = m + np.where(np.isfinite(t), t, 0.0) * dm
    return np.where((t > EPS) & (height >= low) & (height <= high), t, np.inf)


def _disk(v: Vec, d: Vec, m: Vec, dm: Vec, level: float, radius: float) -> Vec:
    valid = np.abs(dm) > PARALLEL
    t = (level - m) / np.where(valid, dm, 1.0)
    radial = v + t[..., None] * d
    return np.where(valid & (t > EPS) & (dot(radial, radial) <= radius**2), t, np.inf)


def _split(v: Vec, axis: Vec) -> tuple[Vec, Vec]:
    m = dot(v, axis)
    return m, v - m[..., None] * axis


def intersect_cylinder(origins: Vec, directions: Vec, obj: Cylinder) -> Vec:
    m, v = _split(origins - obj.center, obj.axis)
    dm, d = _split(directions, obj.axis)
    half = obj.height / 2
    roots = _roots(dot(d, d), dot(d, v), dot(v, v) - obj.radius**2)
    side = np.minimum(
        _bounded(roots[0], m, dm, -half, half), _bounded(roots[1], m, dm, -half, half)
    )
    top = _disk(v, d, m, dm, half, obj.radius)
    bottom = _disk(v, d, m, dm, -half, obj.radius)
    return np.asarray(np.minimum(side, np.minimum(top, bottom)), dtype=np.float64)


def cylinder_normal(obj: Cylinder, points: Vec) -> Vec:
    m, radial = _split(points - obj.center, obj.axis)
    on_cap = np.abs(np.abs(m) - obj.height / 2) <= 1e-8
    return np.where(on_cap[..., None], np.sign(m)[..., None] * obj.axis, normalize(radial))


def intersect_cone(origins: Vec, directions: Vec, obj: Cone) -> Vec:
    """Радиус на высоте m от вершины равен m * r / h."""
    m, v = _split(origins - obj.apex, obj.axis)
    dm, d = _split(directions, obj.axis)
    k = (obj.radius / obj.height) ** 2
    roots = _roots(dot(d, d) - k * dm * dm, dot(d, v) - k * m * dm, dot(v, v) - k * m * m)
    t0 = _bounded(roots[0], m, dm, 0.0, obj.height)
    t1 = _bounded(roots[1], m, dm, 0.0, obj.height)
    base = _disk(v, d, m, dm, obj.height, obj.radius)
    return np.asarray(np.minimum(np.minimum(t0, t1), base), dtype=np.float64)


def cone_normal(obj: Cone, points: Vec) -> Vec:
    m, radial = _split(points - obj.apex, obj.axis)
    gradient = radial - (obj.radius / obj.height) ** 2 * m[..., None] * obj.axis
    # В вершине нормаль неоднозначна. Для осевого луча берём направление к вершине.
    side = np.where((np.abs(m) < 1e-12)[..., None], -obj.axis, normalize(gradient))
    return np.where((np.abs(m - obj.height) <= 1e-8)[..., None], obj.axis, side)


def intersect(origins: Vec, directions: Vec, obj: Object) -> Vec:
    if isinstance(obj, Sphere):
        return intersect_sphere(origins, directions, obj)
    if isinstance(obj, Plane):
        return intersect_plane(origins, directions, obj)
    if isinstance(obj, Cone):
        return intersect_cone(origins, directions, obj)
    return intersect_cylinder(origins, directions, obj)


def normal_at(obj: Object, points: Vec) -> Vec:
    if isinstance(obj, Sphere):
        return normalize(points - obj.center)
    if isinstance(obj, Plane):
        return np.broadcast_to(obj.normal, points.shape)
    if isinstance(obj, Cone):
        return cone_normal(obj, points)
    return cylinder_normal(obj, points)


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
