__doc__ = """ Test the mass, center of mass and inertia of GeneralRigidBody """

import numpy as np
import pytest
import pyvista as pv
from numpy.testing import assert_allclose
from mesh_pyelastica import GeneralRigidBody

DENSITY = 3.0


def properties(mesh):
    volume, mass, center, inertia = GeneralRigidBody.mass_properties_from_mesh(
        mesh, DENSITY
    )
    assert mass == pytest.approx(DENSITY * volume)
    return volume, center[:, 0], inertia


def box_inertia(mass, a, b, c):
    return mass / 12 * np.diag([b**2 + c**2, a**2 + c**2, a**2 + b**2])


def about(inertia, mass, r):
    """Parallel axis theorem"""
    return inertia + mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))


def l_shape():
    """A 2 x 1 x 1 box with a 1 x 2 x 1 box on top of its left half."""
    outline = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 3], [0, 3]]
    points = np.c_[np.array(outline, dtype=float), np.zeros(6)]
    face = pv.PolyData(points, [6, 0, 1, 2, 3, 4, 5]).triangulate()
    return face.extrude((0, 0, 1), capping=True).triangulate()


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("center", [(0.0, 0.0, 0.0), (5.0, -2.0, 30.0)])
def test_box(level, center):
    bounds = np.array([-1.0, 1.0, -0.5, 0.5, -0.25, 0.25]) + np.repeat(center, 2)
    volume, com, inertia = properties(pv.Box(bounds, level=level))
    assert volume == pytest.approx(1.0, rel=1e-5)
    assert_allclose(com, center, atol=1e-5)
    assert_allclose(inertia, box_inertia(DENSITY, 2, 1, 0.5), atol=1e-4)


@pytest.mark.parametrize("flip", [False, True])
def test_concave_body(flip):
    """The center of mass of an L is not the middle of its bounds."""
    mesh = l_shape()
    if flip:  # faces that point inward are fine too
        mesh.faces = np.c_[np.full(mesh.n_cells, 3), mesh.regular_faces[:, ::-1]]
    volume, com, inertia = properties(mesh)
    boxes = [((1.0, 0.5, 0.5), (2, 1, 1)), ((0.5, 2.0, 0.5), (1, 2, 1))]
    center = np.array([0.75, 1.25, 0.5])
    expected = sum(
        about(box_inertia(2 * DENSITY, *size), 2 * DENSITY, np.array(middle) - center)
        for middle, size in boxes
    )
    assert volume == pytest.approx(4.0)
    assert_allclose(com, center, atol=1e-6)
    assert_allclose(inertia, expected, atol=1e-5)


def test_cone():
    """The center of mass of a cone is at a quarter of its height."""
    mesh = pv.Cone(
        center=(0, 0, 0), direction=(0, 0, 1), height=2, radius=0.5, resolution=400
    )
    volume, com, inertia = properties(mesh)
    mass = DENSITY * np.pi / 6
    side = mass * (3 / 20 * 0.5**2 + 3 / 80 * 2**2)
    assert volume == pytest.approx(np.pi / 6, rel=1e-3)
    assert_allclose(com, [0, 0, -0.5], atol=1e-5)
    assert_allclose(
        inertia, np.diag([side, side, mass * 0.3 * 0.5**2]), rtol=1e-3, atol=1e-5
    )


def test_torus():
    mesh = pv.ParametricTorus(ringradius=1.0, crosssectionradius=0.25)
    volume, com, inertia = properties(mesh)
    mass = DENSITY * 2 * np.pi**2 * 0.25**2
    side = mass * (0.5 + 5 / 8 * 0.25**2)
    axis = mass * (1.0 + 3 / 4 * 0.25**2)
    assert_allclose(DENSITY * volume, mass, rtol=5e-3)
    assert_allclose(com, 0, atol=1e-5)
    assert_allclose(inertia, np.diag([side, side, axis]), rtol=5e-3, atol=1e-4)


def test_open_mesh():
    with pytest.warns(UserWarning, match="not closed"):
        properties(pv.Sphere().clip(normal="z"))
    with pytest.raises(ValueError, match="encloses a volume"), pytest.warns():
        properties(pv.Plane())
