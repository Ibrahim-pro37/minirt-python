"""Пакетная трассировка и сборка RGB-кадра."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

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


def _stripe(
    bounds: tuple[int, int],
    *,
    scene: Scene,
    width: int,
    height: int,
    specular: bool,
    samples: int,
) -> Image:
    start, stop = bounds
    total = np.zeros((stop - start, width, 3))
    for j in range(samples):
        for i in range(samples):
            rays = camera_rays(
                scene.camera,
                width,
                height,
                start=start,
                stop=stop,
                dx=(i + 0.5) / samples,
                dy=(j + 0.5) / samples,
            )
            rgb = trace(scene, rays.reshape(-1, 3), specular)
            total += rgb.reshape(total.shape)
    return np.rint(total * (255 / (samples * samples))).astype(np.uint8)


def render(
    scene: Scene,
    width: int = 800,
    height: int = 600,
    *,
    specular: bool = False,
    samples: int = 1,
    workers: int = 1,
) -> Image:
    """Считаем полосами для ограничения памяти. map сохраняет порядок строк."""
    if min(width, height, samples, workers) < 1:
        raise ValueError("размеры, число выборок и процессов должны быть положительными")
    rows = max(1, min(32000 // width, height // workers))
    bounds = [(y, min(y + rows, height)) for y in range(0, height, rows)]
    draw = partial(
        _stripe, scene=scene, width=width, height=height, specular=specular, samples=samples
    )
    if workers == 1:
        return np.concatenate([draw(b) for b in bounds], axis=0)
    with ProcessPoolExecutor(max_workers=min(len(bounds), workers)) as pool:
        return np.concatenate(list(pool.map(draw, bounds)), axis=0)
