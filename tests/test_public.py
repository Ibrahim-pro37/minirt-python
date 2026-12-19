"""Воспроизводимые примеры из методички. Этот набор составлен для проекта."""

from pathlib import Path

import numpy as np

from minirt.parser import parse_scene, parse_scene_text
from minirt.scene import Cylinder, Plane, Sphere

SCENES = Path(__file__).resolve().parents[1] / "scenes"


def test_three() -> None:
    s = parse_scene(SCENES / "three.rt")
    assert s.ambient.ratio == 0.2
    np.testing.assert_allclose(s.ambient.color, 1)
    np.testing.assert_allclose(s.camera.position, [0, 3, -10])
    np.testing.assert_allclose(s.camera.direction, np.array([0, -0.2, 1]) / np.sqrt(1.04))
    assert s.camera.fov == 70
    (light,) = s.lights
    assert light.brightness == 0.8
    np.testing.assert_allclose(light.position, [-6, 8, -4])
    np.testing.assert_allclose(light.color, 1)
    floor, red, green, blue = s.objects
    assert isinstance(floor, Plane)
    np.testing.assert_allclose(floor.point, [0, -1, 0])
    np.testing.assert_allclose(floor.normal, [0, 1, 0])
    np.testing.assert_allclose(floor.color * 255, 200)
    assert isinstance(red, Sphere) and red.radius == 1.5
    np.testing.assert_allclose(red.center, [-2.5, 0.2, 4])
    np.testing.assert_allclose(red.color * 255, [220, 50, 50])
    assert isinstance(green, Sphere) and green.radius == 0.8
    np.testing.assert_allclose(green.center, [2.5, -0.2, 2.5])
    np.testing.assert_allclose(green.color * 255, [60, 200, 80])
    assert isinstance(blue, Cylinder) and blue.radius == 1 and blue.height == 4
    np.testing.assert_allclose(blue.center, [5, 0, 7])
    np.testing.assert_allclose(blue.axis, [0, 1, 0])
    np.testing.assert_allclose(blue.color * 255, [70, 110, 230])


def test_comments() -> None:
    s = parse_scene_text(
        "# пример\n\nA 0 1,2,3 # A\nC 0,0,0 0,0,.4 60\n L 0,1,0 1 10,20,30"
    )
    np.testing.assert_allclose(s.camera.direction, [0, 0, 1])
    assert not s.objects


def test_sphere_front() -> None:
    from minirt.intersections import intersect_sphere

    sphere = Sphere(np.array([0.0, 0.0, 5.0]), 1.0, np.ones(3))
    t = intersect_sphere(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), sphere)
    np.testing.assert_allclose(t, [4.0])


def test_camera_center() -> None:
    from minirt.camera import camera_rays

    camera = parse_scene(SCENES / "three.rt").camera
    np.testing.assert_allclose(camera_rays(camera, 3, 3)[1, 1], camera.direction)


def test_frame() -> None:
    from minirt.render import render

    image = render(parse_scene(SCENES / "three.rt"), 120, 90)
    assert image.shape == (90, 120, 3) and image.dtype == np.uint8
    assert not image[0].any()
    assert image[-1].min() > 40


def test_cylinder_cap() -> None:
    from minirt.intersections import intersect_cylinder, normal_at

    obj = Cylinder(np.zeros(3), np.array([0.0, 1.0, 0.0]), 1.0, 2.0, np.ones(3))
    start = np.array([[0.0, 3.0, 0.0]])
    direction = np.array([[0.0, -1.0, 0.0]])
    t = intersect_cylinder(start, direction, obj)
    np.testing.assert_allclose(t, [2.0])
    np.testing.assert_allclose(normal_at(obj, start + t[:, None] * direction), [[0, 1, 0]])


def test_lambert() -> None:
    from minirt.lighting import shade

    scene = parse_scene_text(
        "A 0.2 255,255,255\nC 0,1,0 0,-1,0 60\nL 0,5,0 0.8 255,255,255"
    )
    normal = np.array([[0.0, 1.0, 0.0]])
    color = np.array([[0.4, 0.8, 1.0]])
    np.testing.assert_allclose(shade(scene, np.zeros((1, 3)), normal, color, normal), color)
