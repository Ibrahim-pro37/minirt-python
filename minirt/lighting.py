"""Фоновый и диффузный свет. Все массивы цветов здесь вещественные."""

import numpy as np
from numpy.typing import NDArray

from .intersections import intersect
from .scene import Object, Scene, Vec
from .vectors import dot, normalize

BIAS = 1e-3


def in_shadow(
    points: Vec, normals: Vec, source: Vec, objects: list[Object]
) -> NDArray[np.bool_]:
    origins = points + BIAS * normals
    delta = source - origins
    distance = np.sqrt(dot(delta, delta))
    directions = normalize(delta)
    blocked = np.zeros(len(points), dtype=bool)
    for obj in objects:
        blocked |= intersect(origins, directions, obj) < distance
    return blocked


def shade(
    scene: Scene, points: Vec, normals: Vec, colors: Vec, view: Vec, specular: bool = False
) -> Vec:
    """view направлен от точки к наблюдателю."""
    ambient = scene.ambient
    result = colors * (ambient.ratio * ambient.color)
    for light in scene.lights:
        direction = normalize(light.position - points)
        cosine = dot(normals, direction)
        visible = (cosine > 0) & ~in_shadow(points, normals, light.position, scene.objects)
        intensity = np.where(visible, cosine, 0.0)[:, None]
        result += colors * intensity * (light.brightness * light.color)
        if specular:
            halfway = normalize(direction + view)
            gloss = 0.5 * np.maximum(0.0, dot(normals, halfway)) ** 32
            result += np.where(visible, gloss, 0.0)[:, None] * (
                light.brightness * light.color
            )
    return np.clip(result, 0.0, 1.0)
