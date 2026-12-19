"""Векторные операции по последней оси массивов NumPy."""

import numpy as np

from .scene import Vec


def dot(a: Vec, b: Vec) -> Vec:
    return np.asarray(np.einsum("...i,...i->...", a, b), dtype=np.float64)


def normalize(v: Vec) -> Vec:
    """Для нулевой длины сохраняем ноль, например при совпадении точки со светом."""
    length = np.sqrt(dot(v, v))[..., None]
    return np.divide(v, length, out=np.zeros_like(v, dtype=np.float64), where=length > 0)
