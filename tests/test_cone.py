import numpy as np

from minirt.intersections import intersect_cone, normal_at
from minirt.parser import parse_scene_text
from minirt.scene import Cone

CONE = Cone(np.zeros(3), np.array([0.0, 1.0, 0.0]), 2.0, 2.0, np.ones(3))


def test_side_and_mirror() -> None:
    o = np.array([[0, 1, -3], [0, -1, -3], [0, 3, -4], [0, 1, 0]], dtype=float)
    d = np.tile([0.0, 0.0, 1.0], (4, 1))
    np.testing.assert_allclose(intersect_cone(o, d, CONE), [2, np.inf, np.inf, 1])


def test_base_and_apex() -> None:
    o = np.array([[0, 3, 0], [0, -1, 0], [3, 4, 0]], dtype=float)
    d = np.array([[0.0, -1.0, 0.0], [0, 1, 0], [0, -1, 0]])
    np.testing.assert_allclose(intersect_cone(o, d, CONE), [1, 1, np.inf])
    np.testing.assert_allclose(normal_at(CONE, np.array([[0.0, 2.0, 0.0]])), [[0, 1, 0]])


def test_linear_case() -> None:
    o = np.array([[0.0, 0.0, -2.0]])
    d = np.array([[0.0, 1.0, 1.0]]) / np.sqrt(2)
    np.testing.assert_allclose(intersect_cone(o, d, CONE), [np.sqrt(2)])
    np.testing.assert_allclose(
        normal_at(CONE, np.array([[0.0, 1.0, -1.0]])),
        [[0, -1 / np.sqrt(2), -1 / np.sqrt(2)]],
    )


def test_parse_cone() -> None:
    scene = parse_scene_text(
        "A 0 0,0,0\nC 0,0,0 0,0,1 45\nL 0,0,0 0 0,0,0\nco 0,1,0 0,-1,0 4 2 0,0,0 checker"
    )
    (obj,) = scene.objects
    assert isinstance(obj, Cone) and obj.radius == 2 and obj.checker
