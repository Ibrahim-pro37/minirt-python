import numpy as np

from minirt.intersections import closest_hit, intersect_plane, intersect_sphere, normal_at
from minirt.scene import Plane, Sphere


def test_sphere_roots() -> None:
    obj = Sphere(np.array([0.0, 0.0, 5.0]), 1, np.ones(3))
    o = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 0, 5], [0, 0, 7], [1, 0, 0], [0, 0, 4]], dtype=float
    )
    d = np.tile([0.0, 0.0, 1.0], (6, 1))
    np.testing.assert_allclose(intersect_sphere(o, d, obj), [4, np.inf, 1, np.inf, 5, 2])
    np.testing.assert_allclose(normal_at(obj, o[5:]), [[0, 0, -1]])


def test_plane() -> None:
    obj = Plane(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.ones(3))
    d = np.array([[0.0, 1.0, 0.0], [0, -1, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        intersect_plane(np.zeros_like(d), d, obj), [1, np.inf, np.inf]
    )


def test_nested() -> None:
    center = np.array([0.0, 0.0, 4.0])
    a, b = Sphere(center, 1, np.ones(3)), Sphere(center, 2, np.zeros(3))
    d = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    t, idx = closest_hit(np.zeros_like(d), d, [a, b])
    np.testing.assert_allclose(t, [2, np.inf])
    np.testing.assert_array_equal(idx, [1, -1])
