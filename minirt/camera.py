"""Перспективная камера с горизонтальным углом обзора."""

import math

import numpy as np

from .scene import Camera, Vec
from .vectors import normalize


def camera_basis(direction: Vec) -> tuple[Vec, Vec, Vec]:
    """Базис в порядке forward, right, up."""
    forward = normalize(direction)
    world_up = [0.0, 1.0, 0.0] if forward[0] != 0 or forward[2] != 0 else [0.0, 0.0, 1.0]
    right = normalize(np.cross(world_up, forward).astype(np.float64))
    return forward, right, np.cross(forward, right).astype(np.float64)


def camera_rays(
    camera: Camera,
    width: int,
    height: int,
    *,
    start: int = 0,
    stop: int | None = None,
    dx: float = 0.5,
    dy: float = 0.5,
) -> Vec:
    """Направления через доли (dx, dy) пикселя. Номера строк относятся ко всему кадру."""
    forward, right, up = camera_basis(camera.direction)
    half = math.tan(math.radians(camera.fov) / 2)
    u = (2 * (np.arange(width) + dx) / width - 1) * half
    v = (
        (1 - 2 * (np.arange(start, height if stop is None else stop) + dy) / height)
        * half
        * height
        / width
    )
    return normalize(forward + u[None, :, None] * right + v[:, None, None] * up)
