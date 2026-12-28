import elastica as ea
import numpy as np
import pytest
from numpy.testing import assert_allclose

import mesh_pyelastica as mea


def tube_system(vertices, radii, tubes, open_ends):
    adjacency = np.zeros((len(vertices), len(vertices)), dtype=int)
    for i, j in tubes:
        adjacency[i, j] = adjacency[j, i] = 1
    return mea.TubeSystem(
        np.array(vertices, dtype=float).T, np.array(radii), adjacency, open_ends
    )


def straight(open_ends=(1, 1), radii=(0.1, 0.1)):
    return tube_system([[0, 0, 0], [0, 0, 1]], radii, [(0, 1)], open_ends)


BENT = [[0, 0, 0], [0, 0, 1], [0, 1, 1]]
BRANCHED = [[0, 0, 0], [0, 0, 1], [0, 1, 2], [0, -1, 2]]


@pytest.mark.parametrize(
    "vertices, radii, tubes",
    [
        ([[0, 0, 0], [0, 0, 1]], [0.1, 0.1], [(0, 1)]),
        ([[0, 0, 0], [0, 0, 1]], [0.1, 0.3], [(0, 1)]),
        (BENT, [0.1, 0.15, 0.1], [(0, 1), (1, 2)]),
        (BRANCHED, [0.1] * 4, [(0, 1), (1, 2), (1, 3)]),
    ],
)
def test_normals_point_toward_the_center_line(vertices, radii, tubes):
    tubes_open = tube_system(vertices, radii, tubes, [1] * len(vertices))
    vertices = np.array(vertices, dtype=float)
    centers = tubes_open.face_centers.T
    arms = []
    for i, j in tubes:
        along = vertices[j] - vertices[i]
        place = np.clip((centers - vertices[i]) @ along / (along @ along), 0, 1)
        arms.append(vertices[i] + place[:, None] * along - centers)
    distances = np.linalg.norm(arms, axis=2)
    to_center = np.array(arms)[np.argmin(distances, axis=0), np.arange(len(centers))]
    assert np.all(np.sum(to_center.T * tubes_open.face_normals, axis=0) > 0)
    # The order of the points of a face gives the same normal
    side_vectors = tubes_open.side_vectors
    normals = np.cross(side_vectors[:, 0], side_vectors[:, 1], axis=0)
    normals /= np.linalg.norm(normals, axis=0)
    assert_allclose(normals, tubes_open.face_normals, atol=1e-5)


def test_vertex_normals_point_toward_the_center_line():
    tube = straight()
    to_center = -tube.vertices * np.array([[1.0], [1.0], [0.0]])
    assert np.all(np.sum(to_center * tube.vertex_normals, axis=0) > 0)


@pytest.mark.parametrize("open_ends", [(1, 1), (0, 1), (1, 0), (0, 0)])
def test_open_ends(open_ends):
    tube = straight(open_ends)
    for z, is_open, inward in ((0.0, open_ends[0], 1.0), (1.0, open_ends[1], -1.0)):
        cap = np.all(np.abs(tube.faces[2] - z) < 1e-9, axis=0)
        assert np.any(cap) != bool(is_open)
        assert_allclose(tube.face_normals[2, cap], inward, atol=1e-6)


def test_no_caps_where_tubes_meet():
    closed = tube_system(BRANCHED, [0.1] * 4, [(0, 1), (1, 2), (1, 3)], [0] * 4)
    opened = tube_system(BRANCHED, [0.1] * 4, [(0, 1), (1, 2), (1, 3)], [1] * 4)
    # A cap with 20 sides has 18 triangles, and there are three ends
    assert closed.n_faces - opened.n_faces == 3 * 18
    assert opened.n_faces == 3 * 2 * 20


def test_given_vertices_and_mesh_vertices():
    tube = straight(radii=(0.1, 0.2))
    assert_allclose(tube.tube_vertices, [[0, 0], [0, 0], [0, 1]])
    assert tube.vertices.shape == (3, 40)
    x, y, z = tube.vertices
    assert_allclose(np.hypot(x, y), np.where(z < 0.5, 0.1, 0.2), atol=1e-6)


def test_contact_pushes_a_rod_toward_the_center_line():
    tube = straight()
    rod = ea.CosseratRod.straight_rod(
        n_elements=4,
        start=np.array([0.095, 0.0, 0.3]),
        direction=np.array([0.0, 0.0, 1.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        base_length=0.4,
        base_radius=0.01,
        density=1000.0,
        youngs_modulus=1e6,
    )
    contact = mea.RodGeneralSurfaceContact(
        k=100.0, nu=0.0, method="center-radius-search", search_radius=2.0
    )
    contact._check_systems_validity(rod, tube)
    contact.apply_contact(rod, tube)
    total = rod.external_forces.sum(axis=1)
    assert total[0] < 0
    assert_allclose(total[1:], 0, atol=1e-9)
