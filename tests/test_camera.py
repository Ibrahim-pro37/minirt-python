import numpy as np
import pytest

from minirt.camera import camera_basis, camera_rays
from minirt.scene import Camera
from minirt.vectors import dot, normalize


def test_vectors() -> None:
    v = np.array([[3.0, 0.0, 4.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(dot(v, v), [25, 0])
    np.testing.assert_allclose(normalize(v), np.array([[0.6, 0, 0.8], [0, 0, 0]]))


@pytest.mark.parametrize("direction", [[0, 0, 1], [0, -1, 0], [0, 1, 0], [1, 0.2, -0.4]])
def test_basis(direction: list[float]) -> None:
    cam = Camera(np.zeros(3), np.array(direction, dtype=float), 90)
    basis = np.stack(camera_basis(cam.direction))
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)
    rays = camera_rays(cam, 7, 5)
    assert rays.shape == (5, 7, 3)
    np.testing.assert_allclose(rays[2, 3], normalize(cam.direction))
    np.testing.assert_allclose(dot(rays, rays), 1)


def test_horizontal_fov_and_y_sign() -> None:
    cam = Camera(np.zeros(3), np.array([0.0, 0.0, 1.0]), 90)
    rays = camera_rays(cam, 101, 51)
    np.testing.assert_allclose(rays[0, 0], normalize(np.array([-100.0, 50.0, 101.0])))
    assert np.degrees(np.arccos(rays[25, -1, 2])) == pytest.approx(45, abs=0.3)
    assert rays[25, -1, 0] > 0
