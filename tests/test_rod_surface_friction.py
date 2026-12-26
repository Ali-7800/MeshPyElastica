__doc__ = """ Test the friction between a rod and a surface """

import elastica as ea
import numpy as np
import pytest
import pyvista as pv
from numba import njit
from numpy.testing import assert_allclose

from mesh_pyelastica import (
    SDF,
    GeneralSurface,
    RodGeneralSurfaceContactWithAnisotropicFriction,
)

RADIUS, K, G = 0.02, 1e4, 9.81
SLIP_TOL, GAMMA = 1e-3, 5.0
KINETIC = np.array([0.1, 0.2, 0.3])  # forward, backward, sideways
STATIC = np.array([0.2, 0.3, 0.4])


@njit
def height(x, y, z):
    return z.copy(), np.vstack((np.zeros_like(x), np.zeros_like(x), np.ones_like(x)))


def flat_surface(method):
    """The plane z = 0, as an SDF or as one large triangle."""
    if method == "SDF":
        return GeneralSurface(SDF=SDF(height))
    corners = 100.0 * np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    mesh = pv.PolyData.from_regular_faces(corners, np.array([[0, 1, 2]]))
    return GeneralSurface(mesh=mesh.compute_normals(auto_orient_normals=False))


def make_rod(depth=1e-4):
    """A rod along x that is pressed into the plane."""
    return ea.CosseratRod.straight_rod(
        6,
        np.array([0.0, 0.0, RADIUS - depth]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        0.6,
        RADIUS,
        1000.0,
        youngs_modulus=1e7,
        shear_modulus=3e6,
    )


def friction_arguments(method, **kwargs):
    arguments = dict(
        k=K,
        nu=0.0,
        slip_velocity_tol=SLIP_TOL,
        gamma=GAMMA,
        static_mu_array=STATIC,
        kinetic_mu_array=KINETIC,
        method=method,
    )
    if method != "SDF":
        arguments["search_radius"] = 1e3
    return arguments | kwargs


def friction(method, velocity=(0.0, 0.0, 0.0), roll=0.0, depth=1e-4, **kwargs):
    """Friction force on the inner nodes and torque about x on the elements, both in the
    world frame, for a rod that moves with a velocity and turns about its axis."""
    rod = make_rod(depth)
    rod.velocity_collection[:] = np.array(velocity).reshape(3, 1)
    rod.omega_collection[2] = roll  # d3 is along x
    surface = flat_surface(method)
    contact = RodGeneralSurfaceContactWithAnisotropicFriction(
        **friction_arguments(method, **kwargs)
    )
    contact._check_systems_validity(rod, surface)
    contact.apply_contact(rod, surface)
    assert_allclose(rod.external_torques[:2], 0.0, atol=1e-12)
    # The two ends get half of the force of an element
    forces = rod.external_forces[:, 1:-1]
    assert_allclose(rod.external_forces[:, 0], forces[:, 0] / 2, atol=1e-12)
    assert_allclose(forces[2], K * max(depth, 0.0))
    return forces[:2, 0], rod.external_torques[2, 0]


both_methods = pytest.mark.parametrize("method", ["SDF", "center-radius-search"])
NORMAL_FORCE = K * 1e-4


@both_methods
@pytest.mark.parametrize(
    "velocity, expected",
    [
        ((0.1, 0.0, 0.0), (-KINETIC[0], 0.0)),
        ((-0.1, 0.0, 0.0), (KINETIC[1], 0.0)),
        ((0.0, 0.1, 0.0), (0.0, -KINETIC[2])),
        ((0.0, -0.1, 0.0), (0.0, KINETIC[2])),
        ((0.3, 0.4, 0.0), (-0.6 * KINETIC[0], -0.8 * KINETIC[2])),
    ],
)
def test_kinetic_friction(method, velocity, expected):
    force, torque = friction(method, velocity)
    assert_allclose(force, NORMAL_FORCE * np.array(expected), atol=1e-9)
    # The force acts at the bottom of the rod: (r x F) along x
    assert_allclose(torque, RADIUS * force[1], atol=1e-9)


@both_methods
@pytest.mark.parametrize("direction", [1.0, -1.0])
@pytest.mark.parametrize("axis", [0, 1])
def test_static_friction_opposes_slip(method, axis, direction):
    velocity = np.zeros(3)
    velocity[axis] = 0.5 * SLIP_TOL * direction
    force, torque = friction(method, velocity)
    expected = np.zeros(2)
    expected[axis] = -GAMMA * velocity[axis]
    assert_allclose(force, expected, atol=1e-12)
    assert_allclose(torque, RADIUS * force[1], atol=1e-12)

    # It is at most the static friction coefficient times the normal force
    force, _ = friction(method, velocity, gamma=1e9)
    mu = STATIC[2] if axis else STATIC[0 if direction > 0 else 1]
    expected[axis] = -direction * mu * NORMAL_FORCE
    assert_allclose(force, expected, atol=1e-9)


@both_methods
@pytest.mark.parametrize("speed", [0.5 * SLIP_TOL, 0.1])
def test_no_friction_when_rolling(method, speed):
    # The bottom of the rod is at rest when omega = -v / r about x
    force, torque = friction(method, (0.0, speed, 0.0), roll=-speed / RADIUS)
    assert_allclose(force, 0.0, atol=1e-12)
    assert_allclose(torque, 0.0, atol=1e-12)


@both_methods
def test_no_friction_without_contact(method):
    for speed in (0.5 * SLIP_TOL, 0.1):
        force, torque = friction(method, (speed, speed, 0.0), depth=-1e-2)
        assert_allclose(force, 0.0)
        assert_allclose(torque, 0.0)


@both_methods
@pytest.mark.parametrize("sideways", [True, False])
def test_sliding_rod(method, sideways):
    """Along its axis, a rod slows down by mu * g. Sideways, it starts to roll, which
    leaves two thirds of its velocity."""

    class Simulator(ea.BaseSystemCollection, ea.Contact, ea.Forcing):
        pass

    simulator = Simulator()
    mass = 1000.0 * np.pi * RADIUS**2 * 0.1
    rod = make_rod(depth=mass * G / K)
    rod.velocity_collection[1 if sideways else 0] = 0.3
    surface = flat_surface(method)
    simulator.append(rod)
    simulator.append(surface)
    simulator.add_forcing_to(rod).using(
        ea.GravityForces, acc_gravity=np.array([0.0, 0.0, -G])
    )
    simulator.detect_contact_between(rod, surface).using(
        RodGeneralSurfaceContactWithAnisotropicFriction,
        **friction_arguments(method, static_mu_array=np.zeros(3)),
    )
    simulator.finalize()
    stepper, time, dt = ea.PositionVerlet(), 0.0, 5e-5
    duration = 0.1
    for _ in range(int(round(duration / dt))):
        time = stepper.step(simulator, time, dt)
    velocity = rod.velocity_collection.mean(axis=1)
    if sideways:
        assert_allclose(velocity[1], 0.2, rtol=0.02)
        assert_allclose(rod.omega_collection[2], -0.2 / RADIUS, rtol=0.03)
    else:
        assert_allclose(velocity[0], 0.3 - KINETIC[0] * G * duration, rtol=0.02)


def test_no_friction_from_triangles_beside_the_rod():
    """The rod is below the plane of a triangle, but does not touch it."""
    corners = np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    mesh = pv.PolyData.from_regular_faces(corners, np.array([[0, 1, 2]]))
    surface = GeneralSurface(mesh=mesh.compute_normals(auto_orient_normals=False))
    for speed in (0.5 * SLIP_TOL, 0.1):
        rod = make_rod()
        rod.velocity_collection[:2] = speed
        contact = RodGeneralSurfaceContactWithAnisotropicFriction(
            **friction_arguments("center-radius-search")
        )
        contact._check_systems_validity(rod, surface)
        contact.apply_contact(rod, surface)
        assert_allclose(rod.external_forces, 0.0)
        assert_allclose(rod.external_torques, 0.0)
