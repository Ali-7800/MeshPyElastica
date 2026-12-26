__doc__ = """ Test the point force and point spring on rigid bodies """

import numpy as np
import pytest
import pyvista as pv
from elastica import BaseSystemCollection, Forcing, PositionVerlet, integrate
from numpy.testing import assert_allclose
from mesh_pyelastica import (
    GeneralRigidBody,
    RigidBodyPointForce,
    RigidBodyPointSpring,
)

POINT = np.array([0.3, -0.2, 0.5])  # in the body frame, from the center of mass
FORCE = np.array([1.0, 2.0, -3.0])


def turned(axis, angle):
    """Directors, as rows, of a body that is turned about an axis."""
    x, y, z = np.array(axis) / np.linalg.norm(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return rotation.T


def body(director, position=(0.0, 0.0, 0.0)):
    return GeneralRigidBody(
        position=np.array(position), director=director, density=1.0, mesh=pv.Cube()
    )


directors = pytest.mark.parametrize(
    "director",
    [np.eye(3), turned([0, 0, 1], np.pi / 2), turned([1, 2, 3], 1.0)],
    ids=["not turned", "quarter turn", "turned about [1, 2, 3]"],
)


@directors
@pytest.mark.parametrize("force_frame", ["world", "body"])
def test_point_force(director, force_frame):
    """PyElastica takes forces in the world frame, and torques in the body frame."""
    cube = body(director)
    RigidBodyPointForce(
        POINT, FORCE, ramp_up_time=1.0, force_frame=force_frame
    ).apply_forces(cube, time=2.0)
    in_body = FORCE if force_frame == "body" else director @ FORCE
    assert_allclose(cube.external_forces[:, 0], director.T @ in_body)
    assert_allclose(cube.external_torques[:, 0], np.cross(POINT, in_body), atol=1e-12)


@directors
def test_point_spring(director):
    cube = body(director, position=(1.0, 2.0, 3.0))
    cube.velocity_collection[:, 0] = [0.1, 0.2, 0.3]
    cube.omega_collection[:, 0] = [0.5, -1.0, 2.0]
    k, nu, end = 10.0, 0.7, np.array([4.0, 1.0, 2.0])
    RigidBodyPointSpring(k, nu, POINT, end).apply_forces(cube, time=0.0)
    # The same, with everything in the body frame
    offset = director @ (end - cube.position_collection[:, 0]) - POINT
    velocity = director @ cube.velocity_collection[:, 0] + np.cross(
        cube.omega_collection[:, 0], POINT
    )
    force = k * offset - nu * velocity
    assert_allclose(cube.external_forces[:, 0], director.T @ force)
    assert_allclose(cube.external_torques[:, 0], np.cross(POINT, force), atol=1e-12)


def test_spring_conserves_energy():
    """A body that swings on a spring without damping keeps its energy."""

    class Simulator(BaseSystemCollection, Forcing):
        pass

    simulator = Simulator()
    cube = body(turned([1, 2, 3], 1.0))
    simulator.append(cube)
    k, end = 50.0, np.array([1.0, 0.5, 0.5])
    simulator.add_forcing_to(cube).using(
        RigidBodyPointSpring,
        k=k,
        nu=0.0,
        vector_to_point_from_CoM=POINT,
        point_position=end,
    )
    simulator.finalize()

    def energy():
        attached = (
            cube.position_collection[:, 0] + cube.director_collection[..., 0].T @ POINT
        )
        omega = cube.omega_collection[:, 0]
        return (
            0.5 * k * np.sum((end - attached) ** 2)
            + 0.5 * cube.mass[0] * np.sum(cube.velocity_collection**2)
            + 0.5 * omega @ cube.mass_second_moment_of_inertia[..., 0] @ omega
        )

    before = energy()
    for _ in range(10):
        integrate(PositionVerlet(), simulator, 0.2, 2000, progress_bar=False)
        assert energy() == pytest.approx(before, rel=1e-3)
