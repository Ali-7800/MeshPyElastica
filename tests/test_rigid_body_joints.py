__doc__ = """ Test the hinge joint between two rigid bodies """

import elastica as ea
import numpy as np
import pytest

from mesh_pyelastica.rigid_body_connection import RigidBodyRigidBodyHingeJoint

HINGE_AXIS = np.array([0.0, 0.0, 1.0])
ARM = 0.1  # from the center of mass of the second body to the joint


def make_bodies(tilt=0.0):
    """Two spheres, the second with its d3 at this angle from the plane normal to the hinge axis."""
    first = ea.Sphere(np.zeros(3), 0.05, 1000.0)
    second = ea.Sphere(np.array([ARM, 0.0, 0.0]), 0.05, 1000.0)
    d3 = np.array([np.cos(tilt), 0.0, np.sin(tilt)])
    d1 = np.array([0.0, 1.0, 0.0])
    second.director_collection[..., 0] = np.array([d1, np.cross(d3, d1), d3])
    return first, second


def make_hinge(second, k=1e4, nu=1.0, kt=5.0, **kwargs):
    to_joint = second.director_collection[..., 0] @ np.array([-ARM, 0.0, 0.0])
    return RigidBodyRigidBodyHingeJoint(
        k, nu, kt, HINGE_AXIS, np.zeros(3), to_joint, **kwargs
    )


def test_hinge_torque_turns_second_body_back():
    tilt = 0.2
    first, second = make_bodies(tilt)
    hinge = make_hinge(second)
    hinge.apply_torques(first, 0, second, 0, 0.0)
    # Torques are in the frame of each body, so compare them in the world frame.
    on_first = first.director_collection[..., 0].T @ first.external_torques[..., 0]
    on_second = second.director_collection[..., 0].T @ second.external_torques[..., 0]
    size = 5.0 * np.sin(tilt) * np.cos(tilt)
    np.testing.assert_allclose(on_second, [0.0, size, 0.0], atol=1e-12)
    np.testing.assert_allclose(on_first, -on_second, atol=1e-12)
    # The spring between the joint points belongs to apply_forces only.
    np.testing.assert_array_equal(first.external_forces, 0.0)
    np.testing.assert_array_equal(second.external_forces, 0.0)


def test_hinge_does_not_resist_rotation_about_its_axis():
    first, second = make_bodies()
    hinge = make_hinge(second)
    hinge.apply_torques(first, 0, second, 0, 0.0)
    np.testing.assert_allclose(first.external_torques, 0.0, atol=1e-12)
    np.testing.assert_allclose(second.external_torques, 0.0, atol=1e-12)


def test_broken_hinge_applies_no_torque():
    first, second = make_bodies(0.2)
    second.position_collection[0, 0] += 0.01  # stretches the joint: 100 N
    hinge = make_hinge(second, force_limit=50.0)
    hinge.apply_forces(first, 0, second, 0, 0.0)
    assert not hinge.unbroken
    loads = [
        load
        for o in (first, second)
        for load in (o.external_forces, o.external_torques)
    ]
    for load in loads:
        load[:] = 0.0
    hinge.apply_forces(first, 0, second, 0, 0.0)
    hinge.apply_torques(first, 0, second, 0, 0.0)
    for load in loads:
        np.testing.assert_array_equal(load, 0.0)


@pytest.mark.parametrize("kt, holds", [(50.0, True), (0.0, False)])
def test_hinge_holds_body_against_load_along_axis(kt, holds):
    class Simulator(
        ea.BaseSystemCollection, ea.Constraints, ea.Connections, ea.Forcing
    ):
        pass

    simulator = Simulator()
    first, second = make_bodies()
    simulator.append(first)
    simulator.append(second)
    simulator.constrain(first).using(
        ea.OneEndFixedBC, constrained_position_idx=(0,), constrained_director_idx=(0,)
    )
    simulator.connect(
        first_rod=first, second_rod=second, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyHingeJoint,
        k=1e4,
        nu=1.0,
        kt=kt,
        normal_direction=HINGE_AXIS,
        vector_to_point_from_system_one_CoM=np.zeros(3),
        vector_to_point_from_system_two_CoM=second.director_collection[..., 0]
        @ np.array([-ARM, 0.0, 0.0]),
    )
    simulator.add_forcing_to(second).using(
        ea.GravityForces, acc_gravity=np.array([0.0, 0.0, -9.81])
    )
    simulator.finalize()
    stepper, time, dt = ea.PositionVerlet(), 0.0, 1e-4
    tilt = 0.0  # of the d3 of the second body, out of the plane
    for _ in range(3000):
        time = stepper.step(simulator, time, dt)
        tilt = max(tilt, abs(np.arcsin(second.director_collection[2, 2, 0])))
    if holds:
        # A load that is applied at once turns it twice as far as in equilibrium.
        weight = 9.81 * float(np.ravel(second.mass)[0])
        assert tilt == pytest.approx(2 * weight * ARM / kt, rel=0.1)
    else:
        assert tilt > 0.5
