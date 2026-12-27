__doc__ = """ Test the limits on how far systems move and turn """

import elastica as ea
import numpy as np
import pytest
from mesh_pyelastica import AbsoluteAngularMotionLimits, RelativeLinearMotionLimits


def forces_between(translation, velocity, limits, k=10.0, nu=0.0):
    """The force on the first and the second of two points."""
    forces = np.zeros((3, 1)), np.zeros((3, 1))
    RelativeLinearMotionLimits.apply_relative_motion_forces(
        np.zeros((3, 1)),
        np.zeros((3, 1)),
        forces[0],
        np.array([0]),
        np.array(translation, dtype=float)[:, None],
        np.array(velocity, dtype=float)[:, None],
        forces[1],
        np.array([0]),
        np.array(limits, dtype=float),
        k,
        nu,
    )
    return forces[0][:, 0], forces[1][:, 0]


def test_no_force_without_bounds():
    unbounded = RelativeLinearMotionLimits().translation_limits
    for force in forces_between([1, -2, 3], [1, 1, 1], unbounded, nu=2.0):
        assert force.tolist() == [0.0, 0.0, 0.0]


def test_bounds_along_some_axes():
    limits = [[-np.inf, -1.0, -1.0], [1.0, np.inf, 1.0]]
    first, second = forces_between([1.5, -3.0, 0.5], [1, 1, 1], limits, nu=2.0)
    # 10 for each meter past a bound, and 2 for each m/s while past it
    np.testing.assert_allclose(second, [-7.0, 18.0, 0.0])
    np.testing.assert_allclose(first, -second)


def rod(direction, normal):
    return ea.CosseratRod.straight_rod(
        n_elements=4,
        start=np.zeros(3),
        direction=np.array(direction),
        normal=np.array(normal),
        base_length=1.0,
        base_radius=0.05,
        density=1000.0,
        youngs_modulus=1e6,
    )


def turn(system, index, axis, angle):
    """Turn the directors of an element about an axis in the inertial frame."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + np.sin(angle) * cross
    rotation += (1 - np.cos(angle)) * cross @ cross
    system.director_collection[..., index] = (
        system.director_collection[..., index] @ rotation.T
    )


def torque(system, index):
    """The torque on an element in the inertial frame."""
    return (
        system.director_collection[..., index].T @ system.external_torques[..., index]
    )


FRAMES = [
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.6, 0.8, 0.0), (0.0, 0.0, 1.0)),
]


@pytest.mark.parametrize("direction, normal", FRAMES)
@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.6, 0.0, 0.8)])
@pytest.mark.parametrize("angle, past", [(0.7, 0.2), (0.4, 0.0), (-0.5, -0.2)])
def test_absolute_limits_in_any_orientation(direction, normal, axis, angle, past):
    system = rod(direction, normal)
    limits = AbsoluteAngularMotionLimits(
        kt=5.0,
        nut=0.0,
        rest_directors=system.director_collection[..., 1:2].copy(),
        rotation_axes=np.array(axis)[:, None],
        angle_limits=np.array([[-0.3], [0.5]]),
        constrained_director_idx=[1],
    )
    turn(system, 1, axis, angle)
    limits.apply_forces(system, 0.0)
    np.testing.assert_allclose(
        torque(system, 1), -5.0 * past * np.array(axis), atol=1e-6
    )
    assert not system.external_torques[..., [0, 2, 3]].any()


def test_absolute_limits_of_several_elements():
    system = rod(*FRAMES[1])
    axes = np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    limits = AbsoluteAngularMotionLimits(
        kt=5.0,
        nut=0.0,
        rest_directors=system.director_collection[..., [0, 3]].copy(),
        rotation_axes=axes,
        angle_limits=np.array([[-0.3, -0.1], [0.5, 0.2]]),
        constrained_director_idx=[0, 3],
    )
    turn(system, 0, axes[:, 0], 0.7)
    turn(system, 3, axes[:, 1], -0.4)
    limits.apply_forces(system, 0.0)
    np.testing.assert_allclose(torque(system, 0), [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(torque(system, 3), [1.5, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("direction, normal", FRAMES)
def test_absolute_limits_damp_the_motion(direction, normal):
    system = rod(direction, normal)
    axis = np.array([0.0, 0.0, 1.0])
    limits = AbsoluteAngularMotionLimits(
        kt=0.0,
        nut=2.0,
        rest_directors=system.director_collection[..., 1:2].copy(),
        rotation_axes=axis[:, None],
        angle_limits=np.array([[-0.3], [0.5]]),
        constrained_director_idx=[1],
    )
    turn(system, 1, axis, 0.7)
    system.omega_collection[..., 1] = system.director_collection[..., 1] @ (3.0 * axis)
    limits.apply_forces(system, 0.0)
    np.testing.assert_allclose(torque(system, 1), [0.0, 0.0, -6.0], atol=1e-6)
