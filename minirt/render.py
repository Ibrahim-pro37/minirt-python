"""Пакетная трассировка и сборка RGB-кадра."""

import numpy as np

from .camera import camera_rays
from .intersections import closest_hit, normal_at
from .lighting import shade
from .scene import Image, Scene, Vec
from .vectors import dot


def checker_color(points: Vec, color: Vec) -> Vec:
    """Ребро клетки равно единице. У нечётных клеток 18% исходной яркости."""
    parity = np.floor(np.round(points, 12)).sum(axis=-1) % 2
    return np.where(parity[:, None] == 0, color, color * 0.18)


def trace(scene: Scene, directions: Vec, specular: bool = False) -> Vec:
    origins = np.broadcast_to(scene.camera.position, directions.shape)
    t, index = closest_hit(origins, directions, scene.objects)
    pixels = np.zeros_like(directions)
    hit = index >= 0
    if not np.any(hit):
        return pixels
    d = directions[hit]
    points = origins[hit] + t[hit, None] * d
    ids = index[hit]
    normals = np.empty_like(points)
    colors = np.empty_like(points)
    for i, obj in enumerate(scene.objects):
        mask = ids == i
        if not np.any(mask):
            continue
        normals[mask] = normal_at(obj, points[mask])
        colors[mask] = checker_color(points[mask], obj.color) if obj.checker else obj.color
    normals[dot(normals, d) > 0] *= -1
    pixels[hit] = shade(scene, points, normals, colors, -d, specular)
    return pixels


def render(
    scene: Scene,
    width: int = 800,
    height: int = 600,
    *,
    specular: bool = False,
    samples: int = 1,
) -> Image:
    if min(width, height, samples) < 1:
        raise ValueError("размеры и число выборок должны быть положительными")
    total = np.zeros((height, width, 3))
    for j in range(samples):
        for i in range(samples):
            rays = camera_rays(
                scene.camera, width, height, dx=(i + 0.5) / samples, dy=(j + 0.5) / samples
            )
            rgb = trace(scene, rays.reshape(-1, 3), specular)
            total += rgb.reshape(height, width, 3)
    return np.rint(total * (255 / (samples * samples))).astype(np.uint8)
