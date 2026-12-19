"""Все расстояния в единицах сцены, компоненты цвета в диапазоне 0..1."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]
Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Ambient:
    ratio: float
    color: Vec


@dataclass(frozen=True)
class Camera:
    position: Vec
    direction: Vec
    fov: float


@dataclass(frozen=True)
class Light:
    position: Vec
    brightness: float
    color: Vec


@dataclass(frozen=True)
class Sphere:
    center: Vec
    radius: float
    color: Vec
    checker: bool = False


@dataclass(frozen=True)
class Plane:
    point: Vec
    normal: Vec
    color: Vec
    checker: bool = False


@dataclass(frozen=True)
class Cylinder:
    center: Vec
    axis: Vec
    radius: float
    height: float
    color: Vec
    checker: bool = False


@dataclass(frozen=True)
class Cone:
    apex: Vec
    axis: Vec
    radius: float
    height: float
    color: Vec
    checker: bool = False


Object = Sphere | Plane | Cylinder | Cone


@dataclass(frozen=True)
class Scene:
    ambient: Ambient
    camera: Camera
    lights: list[Light]
    objects: list[Object]
