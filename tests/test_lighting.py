import numpy as np

from minirt.lighting import shade
from minirt.scene import Ambient, Camera, Light, Plane, Scene, Sphere, Vec

WHITE = np.ones(3)
UP = np.array([0.0, 1.0, 0.0])
ZERO = np.zeros(3)


def floor_color(pos: Vec, ball_height: float | None = None) -> Vec:
    scene = Scene(
        Ambient(0.2, WHITE),
        Camera(UP, -UP, 60),
        [Light(pos, 0.8, WHITE)],
        [Plane(ZERO, UP, WHITE)],
    )
    if ball_height is not None:
        scene.objects.append(Sphere(UP * ball_height, 0.5, WHITE))
    return shade(scene, ZERO[None, :], UP[None, :], WHITE[None, :], UP[None, :])


def test_lambert_full() -> None:
    np.testing.assert_allclose(floor_color(UP), 1)


def test_grazing() -> None:
    np.testing.assert_allclose(floor_color(np.array([1.0, 0.0, 0.0])), 0.2)


def test_back_light() -> None:
    np.testing.assert_allclose(floor_color(-UP), 0.2)


def test_sphere_shadow() -> None:
    np.testing.assert_allclose(floor_color(UP * 3, 1.5), 0.2)


def test_beyond_light() -> None:
    np.testing.assert_allclose(floor_color(UP, 2), 1)


def test_phong() -> None:
    scene = Scene(Ambient(0.0, WHITE), Camera(UP, -UP, 60), [Light(UP, 1.0, WHITE)], [])
    p, n = ZERO[None, :], UP[None, :]
    np.testing.assert_allclose(shade(scene, p, n, p, n, True), 0.5)
    np.testing.assert_allclose(shade(scene, p, n, p, n), 0)


def test_independent_lights() -> None:
    red = Light(3 * UP, 1.0, np.array([1.0, 0.0, 0.0]))
    blue = Light(np.array([3.0, 3.0, 0.0]), 1.0, np.array([0.0, 0.0, 1.0]))
    scene = Scene(Ambient(0.0, WHITE), Camera(UP, -UP, 60), [red, blue], [])
    p, n = ZERO[None, :], UP[None, :]
    np.testing.assert_allclose(
        shade(scene, p, n, WHITE[None, :], n), [[1, 0, 1 / np.sqrt(2)]]
    )
    scene.objects.append(Sphere(UP * 1.5, 0.4, WHITE))
    np.testing.assert_allclose(
        shade(scene, p, n, WHITE[None, :], n), [[0, 0, 1 / np.sqrt(2)]]
    )
