import numpy as np

from minirt.intersections import intersect_cylinder, normal_at
from minirt.scene import Cylinder

CY = Cylinder(np.zeros(3), np.array([0.0, 1.0, 0.0]), 1, 4, np.ones(3))


def test_side_and_height() -> None:
    o = np.array([[0, 0, -3], [0, 2.1, -3], [0, 0, 0], [1, 0, -3]], dtype=float)
    d = np.tile([0.0, 0.0, 1.0], (4, 1))
    np.testing.assert_allclose(intersect_cylinder(o, d, CY), [2, np.inf, 1, 3])


def test_axis_parallel_and_caps() -> None:
    o = np.array([[0, 5, 0], [0, -3, 0], [1.1, 5, 0], [0, 0, 0]], dtype=float)
    d = np.array([[0, -1, 0], [0, 1, 0], [0, -1, 0], [0, 1, 0]], dtype=float)
    np.testing.assert_allclose(intersect_cylinder(o, d, CY), [3, 1, np.inf, 2])


def test_normals() -> None:
    p = np.array([[0, 0, -1], [0.2, 2, 0], [0, -2, 0.1]], dtype=float)
    np.testing.assert_allclose(normal_at(CY, p), [[0, 0, -1], [0, 1, 0], [0, -1, 0]])


def test_tilt() -> None:
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    obj = Cylinder(np.zeros(3), axis, 1, 2, np.ones(3))
    np.testing.assert_allclose(
        intersect_cylinder(3 * axis[None, :], -axis[None, :], obj), [2]
    )
    np.testing.assert_allclose(normal_at(obj, axis[None, :]), axis[None, :])
