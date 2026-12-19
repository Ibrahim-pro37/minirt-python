import numpy as np

from minirt.parser import parse_scene_text
from minirt.render import checker_color, render

BASE = """A 1 255,255,255
C 0,0,0 0,0,1 70
L 0,3,-4 0 255,255,255
"""


def test_checker_negative() -> None:
    points = np.array([[0.4, 0.1, 0.2], [-0.1, 0.1, 0.2], [1.3, -0.6, 0.0]])
    np.testing.assert_allclose(checker_color(points, np.ones(3))[:, 0], [1, 0.18, 1])


def test_checker_flag() -> None:
    scene = parse_scene_text(BASE + "pl 0,0,3 0,0,1 255,255,255 checker")
    assert scene.objects[0].checker
    assert np.unique(render(scene, 32, 24)).size == 2


def test_regular_grid() -> None:
    scene = parse_scene_text(BASE + "sp 0,0,3 2 255,255,255")
    sharp = render(scene, 17, 13)
    aa = render(scene, 17, 13, samples=2)
    assert set(np.unique(sharp)) == {0, 255}
    assert np.any((aa > 0) & (aa < 255))
    high = render(scene, 34, 26).reshape(13, 2, 17, 2, 3).mean(axis=(1, 3))
    np.testing.assert_array_equal(aa, np.rint(high))


def test_inside_sphere() -> None:
    scene = parse_scene_text(
        "A 0 0,0,0\nC 0,0,0 0,0,1 70\nL 0,0,0 1 255,255,255\nsp 0,0,0 6 255,255,255"
    )
    np.testing.assert_array_equal(render(scene, 7, 5), 255)


def test_processes_match() -> None:
    scene = parse_scene_text(
        BASE + "sp 0,0,3 2 255,255,255\npl 0,-1,0 0,1,0 143,63,92 checker"
    )
    im = render(scene, 33, 25, samples=2, workers=2)
    np.testing.assert_array_equal(im, render(scene, 33, 25, samples=2))
