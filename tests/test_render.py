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
