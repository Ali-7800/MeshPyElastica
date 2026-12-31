__doc__ = """ Test the contact of spheres and cylinders with everything else """

import elastica as ea
import numpy as np
import pytest
import pyvista as pv
from numpy.testing import assert_allclose

import mesh_pyelastica as mea

UP = np.array([0.0, 0.0, 1.0])
SIDEWAYS = np.array([1.0, 0.0, 0.0])
G = 9.81
R, LENGTH = 0.05, 0.3
RHO = 1000.0
STIFF = dict(k=2e4, nu=10.0)
GRIP = dict(velocity_damping_coefficient=20.0, friction_coefficient=0.5)


class Simulator(ea.BaseSystemCollection, ea.Constraints, ea.Forcing, ea.Contact):
    pass


def sphere(*center, radius=R):
    return ea.Sphere(np.array(center, dtype=float), radius, RHO)


def cylinder(center, axis, radius=R, length=LENGTH):
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    normal = np.cross(axis, UP if abs(axis[2]) < 0.9 else SIDEWAYS)
    normal /= np.linalg.norm(normal)
    start = np.array(center, dtype=float) - 0.5 * length * axis
    return ea.Cylinder(start, axis, normal, length, radius, RHO)


def plane():
    return ea.Plane(np.zeros(3), UP)


def floor():
    """A general surface that is flat on top, at z = 0."""
    mesh = pv.Box((-1, 1, -1, 1, -0.4, 0)).triangulate()
    return mea.GeneralSurface(
        mesh=mesh, SDF=mea.SDF.Box(1.0, 1.0, 0.2).translate((0, 0, -0.2))
    )


def table():
    """A box with its top at z = 0."""
    mesh = pv.Box((-0.2, 0.2, -0.2, 0.2, -0.1, 0.1)).triangulate()
    position = np.array([0.0, 0.0, -0.1])
    return mea.GeneralRigidBody(
        position, np.eye(3), RHO, mesh=mesh, SDF=mea.SDF.Box(0.2, 0.2, 0.1)
    )


def settle(contact, one, two, time=0.6, dt=5e-5, **options):
    """Let gravity push the first object onto the second one, which stays in place."""
    simulator = Simulator()
    simulator.append(one)
    simulator.append(two)
    simulator.add_forcing_to(one).using(ea.GravityForces, acc_gravity=-G * UP)
    if hasattr(two, "velocity_collection"):
        simulator.constrain(two).using(
            ea.OneEndFixedBC,
            constrained_position_idx=(0,),
            constrained_director_idx=(0,),
        )
    simulator.detect_contact_between(one, two).using(contact, **(STIFF | options))
    simulator.finalize()
    stepper, now = ea.PositionVerlet(), np.float64(0.0)
    for _ in range(int(time / dt)):
        now = stepper.step(simulator, now, dt)
    return one.position_collection[:, 0]


def loads(system):
    """Force and torque about the origin, in the world frame."""
    force = system.external_forces[:, 0]
    torque = system.director_collection[..., 0].T @ system.external_torques[:, 0]
    return force, torque + np.cross(system.position_collection[:, 0], force)


def touch(contact, one, two, **options):
    """The loads on both objects from one evaluation of the contact."""
    contact = contact(**(STIFF | options))
    contact._check_systems_validity(one, two)
    contact.apply_contact(one, two)
    return loads(one), loads(two) if hasattr(two, "external_forces") else None


SPHERES = [
    (mea.SpherePlaneContact, plane, 0.0),
    (mea.SphereSphereContact, lambda: sphere(0, 0, -0.1, radius=0.1), 0.0),
    (mea.SphereCylinderContact, lambda: cylinder([0, 0, -R], SIDEWAYS), 0.0),
    (mea.SphereCylinderContact, lambda: cylinder([0, 0, -0.5 * LENGTH], UP), 0.0),
    (mea.SphereGeneralRigidBodyContact, table, 0.0),
    (mea.SphereGeneralSurfaceContact, floor, 0.0),
]


@pytest.mark.parametrize("contact, support, top", SPHERES)
def test_sphere_rests(contact, support, top):
    ball = sphere(0, 0, R + 0.002)
    place = settle(contact, ball, support(), nu=100.0)
    sinks = float(np.squeeze(ball.mass)) * G / STIFF["k"]
    assert_allclose(place, [0, 0, top + R - sinks], atol=2e-6)


CYLINDERS = [
    (mea.CylinderPlaneContactWithFriction, plane),
    (mea.CylinderCylinderContact, lambda: cylinder([0, 0, -0.1], UP, 0.3, 0.2)),
    (mea.CylinderGeneralRigidBodyContact, table),
    (mea.CylinderGeneralSurfaceContact, floor),
]


@pytest.mark.parametrize("contact, support", CYLINDERS)
@pytest.mark.parametrize("axis, height", [(UP, 0.5 * LENGTH), (SIDEWAYS, R)])
def test_cylinder_rests(contact, support, axis, height):
    log = cylinder([0, 0, height + 0.001], axis)
    place = settle(contact, log, support(), **GRIP)
    at_most = float(np.squeeze(log.mass)) * G / (2 * STIFF["k"])
    assert height - at_most - 1e-6 < place[2] < height
    assert_allclose(place[:2], 0, atol=1e-6)
    assert_allclose(log.director_collection[2, :, 0], axis, atol=1e-6)


def test_cylinders_of_the_same_size_stand_on_each_other():
    top = cylinder([0, 0, 0.5 * LENGTH], UP)
    bottom = cylinder([0, 0, -0.5 * LENGTH], UP)
    place = settle(mea.CylinderCylinderContact, top, bottom, **GRIP)
    assert_allclose(place, [0, 0, 0.5 * LENGTH], atol=1e-3)


@pytest.mark.parametrize("angle", [np.pi / 2, 0.5, 0.05, 0.01, 0.0])
def test_a_cylinder_lies_across_another_one(angle):
    axis = [np.cos(angle), np.sin(angle), 0]
    # This place is not in line with any circle of points.
    top = cylinder([0.0061, 0.0037, R], axis)
    bottom = cylinder([0, 0, -R], SIDEWAYS)
    (force, _), _ = touch(mea.CylinderCylinderContact, top, bottom)
    assert_allclose(force, 0, atol=1e-6 * STIFF["k"])
    top.position_collection[2] -= 1e-3
    (force, _), _ = touch(mea.CylinderCylinderContact, top, bottom)
    assert force[2] > 0.99 * STIFF["k"] * 1e-3 * min(1.0, np.sin(angle) / 0.02)
    assert force[2] > 0


def test_a_tilted_cylinder_falls_over_and_lies_on_its_side():
    log = cylinder([0, 0, 0.17], [np.sin(0.6), 0, np.cos(0.6)])
    place = settle(
        mea.CylinderPlaneContactWithFriction, log, plane(), time=2.0, nu=30.0, **GRIP
    )
    assert_allclose(place[2], R, atol=1e-3)
    assert abs(log.director_collection[2, 2, 0]) < 1e-2


def slope(angle):
    """A plane that goes down toward +x."""
    return ea.Plane(np.zeros(3), np.array([np.sin(angle), 0, np.cos(angle)]))


@pytest.mark.parametrize(
    "contact, make, share",
    [
        (mea.SpherePlaneContact, lambda n: sphere(*(R * n)), 5 / 7),
        (
            mea.CylinderPlaneContactWithFriction,
            lambda n: cylinder(R * n, [0, 1, 0]),
            2 / 3,
        ),
    ],
)
def test_rolls_down_a_slope(contact, make, share):
    angle, time = 0.2, 0.5
    ground = slope(angle)
    body = make(np.asarray(ground.normal).ravel())
    body_grip = dict(velocity_damping_coefficient=200.0, friction_coefficient=0.5)
    settle(contact, body, ground, time=time, dt=2e-5, **body_grip)
    speed = np.linalg.norm(body.velocity_collection)
    assert_allclose(speed, share * G * np.sin(angle) * time, rtol=0.01)
    spin = body.director_collection[..., 0].T @ body.omega_collection[:, 0]
    assert_allclose(spin[1] * R, speed, rtol=0.01)


def test_slides_with_coulomb_friction():
    ball = sphere(0, 0, R)
    ball.position_collection[2] -= 1e-4
    ball.velocity_collection[0] = 3.0
    (force, torque), _ = touch(
        mea.SpherePlaneContact,
        ball,
        plane(),
        velocity_damping_coefficient=1e6,
        friction_coefficient=0.3,
    )
    assert_allclose(force, [-0.3 * 2.0, 0, 2.0], rtol=1e-9)
    # Friction acts at the plane, so it has almost no torque about the origin.
    assert_allclose(torque, 0, atol=1e-3)


def moving(system, rng):
    system.velocity_collection[:] = rng.normal(size=(3, 1))
    system.omega_collection[:] = rng.normal(size=(3, 1)) * 5
    return system


PAIRS = [
    (mea.SphereSphereContact, lambda: sphere(0, 0, 0.098), lambda: sphere(0, 0, 0)),
    (
        mea.SphereCylinderContact,
        lambda: sphere(LENGTH / 2 + 0.03, 0, R + 0.03),
        lambda: cylinder([0, 0, 0], SIDEWAYS),
    ),
    (
        mea.CylinderCylinderContact,
        lambda: cylinder([0.02, 0.01, 0.097], [0.3, 1, 0.02]),
        lambda: cylinder([0, 0, 0], SIDEWAYS),
    ),
    (
        mea.SphereGeneralRigidBodyContact,
        lambda: sphere(0.05, 0.03, 0.048),
        table,
    ),
    (
        mea.CylinderGeneralRigidBodyContact,
        lambda: cylinder([0.05, 0.03, 0.048], [1, 2, 0]),
        table,
    ),
]


@pytest.mark.parametrize("contact, first, second", PAIRS)
def test_momentum_and_angular_momentum_are_kept(contact, first, second):
    rng = np.random.default_rng(1)
    one, two = moving(first(), rng), moving(second(), rng)
    (force, torque), (back, torque_back) = touch(contact, one, two, **GRIP)
    assert np.linalg.norm(force) > 1.0
    assert_allclose(force, -back, rtol=1e-9)
    assert_allclose(torque, -torque_back, atol=1e-9 * np.linalg.norm(force))


def test_contact_never_pulls():
    ball = sphere(0, 0, R - 1e-5)
    ball.velocity_collection[2] = 10.0
    (force, _), _ = touch(mea.SpherePlaneContact, ball, plane())
    assert_allclose(force, 0)


def test_no_force_at_a_distance():
    for contact, support, _ in SPHERES:
        (force, _), _ = touch(contact, sphere(0, 0, R + 1e-3), support())
        assert_allclose(force, 0)
    for contact, support in CYLINDERS:
        (force, _), _ = touch(contact, cylinder([0, 0, R + 1e-3], SIDEWAYS), support())
        assert_allclose(force, 0)


def test_a_sphere_rolls_over_the_edge_of_a_cylinder_smoothly():
    """The force changes gradually from the end to the side."""
    drum = cylinder([0, 0, 0], UP)
    corner = np.array([R, 0, 0.5 * LENGTH])
    for angle in np.linspace(0, np.pi / 2, 7):
        out = np.array([np.sin(angle), 0, np.cos(angle)])
        ball = sphere(*(corner + (R - 1e-3) * out))
        (force, _), _ = touch(mea.SphereCylinderContact, ball, drum)
        assert_allclose(force, STIFF["k"] * 1e-3 * out, atol=1e-6)


def test_a_cylinder_rests_inside_of_a_tube():
    vertices = np.array([[-0.5, 0, 0], [0.5, 0, 0]]).T
    tube = mea.TubeSystem(
        vertices, np.array([0.2, 0.2]), np.array([[0, 1], [1, 0]]), np.array([1, 1])
    )
    from numba import njit

    @njit
    def inside(x, y, z):
        away = np.sqrt(y * y + z * z)
        out = np.zeros((3, len(x)))
        out[1], out[2] = -y / (away + 1e-12), -z / (away + 1e-12)
        return 0.2 - away, out

    tube.SDF = mea.SDF(inside)
    log = cylinder([0, 0, -0.2 + R + 0.001], SIDEWAYS)
    place = settle(mea.CylinderGeneralSurfaceContact, log, tube, **GRIP)
    assert_allclose(place, [0, 0, -0.2 + R], atol=1e-3)
    ball = sphere(0, 0.05, -0.1)
    place = settle(mea.SphereGeneralSurfaceContact, ball, tube, time=0.2, nu=50.0)
    assert np.hypot(place[1], place[2]) < 0.2 - R + 1e-2


def test_needs_a_distance_function():
    ground = floor()
    ground.SDF = None
    with pytest.raises(ValueError, match="signed distance function"):
        mea.SphereGeneralSurfaceContact(**STIFF)._check_systems_validity(
            sphere(0, 0, 1), ground
        )


def test_wrong_types_are_refused():
    with pytest.raises(TypeError):
        mea.SpherePlaneContact(**STIFF)._check_systems_validity(
            cylinder([0, 0, 1], UP), plane()
        )
