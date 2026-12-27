__doc__ = """ Test the argument checks of virtual muscles along a rod """

import elastica as ea
import numpy as np
import pytest
from mesh_pyelastica import (
    RodVirtualMuscleGroupParallelConnection,
    RodVirtualMuscleParallelConnection,
    VirtualMuscle,
)


def muscle():
    return VirtualMuscle(
        passive_length=1.0,
        active_length=0.7,
        radius=0.01,
        passive_force=lambda x: x,
        active_force=lambda x: x,
        step_skip=1,
    )


def along_rod(vectors):
    return RodVirtualMuscleParallelConnection(muscle(), 0, 1, vectors, lambda t: t)


def test_control_points_of_each_element():
    vectors = [[np.zeros(3)], [np.zeros(3), np.ones(3)]]
    connection = along_rod(vectors)
    assert connection.vectors_to_control_points_from_rod_elements is vectors


@pytest.mark.parametrize(
    "vectors, error",
    [
        (np.zeros((2, 3)), TypeError),
        ([np.zeros(3), np.zeros(3)], TypeError),
        ([[np.zeros(3)], [[0.0, 0.0, 0.0]]], TypeError),
        ([[np.zeros(3)], [np.zeros(2)]], ValueError),
    ],
)
def test_wrong_control_points_of_each_element(vectors, error):
    with pytest.raises(error, match="vectors_to_control_points_from_rod_elements"):
        along_rod(vectors)


def group(indices, vectors):
    return RodVirtualMuscleGroupParallelConnection(
        [muscle()], [indices], [vectors], lambda t: t
    )


def test_group():
    connection = group(np.array([0, 1]), np.zeros((3, 2)))
    assert connection.elem_idx.tolist() == [0, 1]
    assert connection.vectors_to_control_points.shape == (3, 2)


@pytest.mark.parametrize(
    "indices, vectors, error, message",
    [
        ([0, 1], np.zeros((3, 2)), TypeError, "numpy array"),
        (np.zeros((1, 2), int), np.zeros((3, 2)), ValueError, "one-dimensional"),
        (np.zeros(0, int), np.zeros((3, 0)), ValueError, "at least one"),
        (np.array([0.0, 1.0]), np.zeros((3, 2)), TypeError, "integer"),
        (np.array([-1, 1]), np.zeros((3, 2)), ValueError, "non-negative"),
        (np.array([0, 1]), [[0, 0]] * 3, TypeError, "numpy array"),
        (np.array([0, 1]), np.zeros(3), ValueError, "two-dimensional"),
        (np.array([0, 1]), np.zeros((2, 3)), ValueError, r"\(3, N\)"),
        (np.array([0, 1]), np.zeros((3, 3)), ValueError, "every corresponding"),
    ],
)
def test_wrong_group(indices, vectors, error, message):
    with pytest.raises(error, match=message):
        group(indices, vectors)


def bent_rod():
    rod = ea.CosseratRod.straight_rod(
        n_elements=6,
        start=np.zeros(3),
        direction=np.array([1.0, 0.0, 0.0]),
        normal=np.array([0.0, 1.0, 0.0]),
        base_length=1.0,
        base_radius=0.05,
        density=1000.0,
        youngs_modulus=1e6,
    )
    rod.position_collection[1] = 0.2 * rod.position_collection[0] ** 2
    angles = np.linspace(0.0, 0.4, 6)
    for i, angle in enumerate(angles):
        turn = np.array(
            [
                [np.cos(angle), np.sin(angle), 0.0],
                [-np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        rod.director_collection[..., i] = rod.director_collection[..., i] @ turn
    return rod


def test_group_applies_the_forces_of_its_muscles():
    offsets = [np.array([0.05, 0.0, 0.0]), np.array([-0.02, 0.03, 0.0])]
    together, one_by_one = bent_rod(), bent_rod()
    RodVirtualMuscleGroupParallelConnection(
        [muscle(), muscle()],
        [np.arange(6), np.arange(6)],
        [np.tile(offset[:, None], 6) for offset in offsets],
        lambda t: np.array([t, 0.5 * t]),
    ).apply_forces(together, 0.8)
    for offset, share in zip(offsets, (1.0, 0.5)):
        RodVirtualMuscleParallelConnection(
            muscle(), 0, 5, [[offset]] * 6, lambda t, share=share: share * t
        ).apply_forces(one_by_one, 0.8)

    assert np.abs(together.external_forces).max() > 0.01
    assert np.abs(together.external_torques).max() > 0.001
    np.testing.assert_allclose(
        together.external_forces, one_by_one.external_forces, atol=1e-12
    )
    np.testing.assert_allclose(
        together.external_torques, one_by_one.external_torques, atol=1e-12
    )


def test_group_pulls_at_the_ends_of_each_muscle():
    rod = bent_rod()
    RodVirtualMuscleGroupParallelConnection(
        [muscle(), muscle()],
        [np.array([0, 1, 2]), np.array([4, 5])],
        [np.zeros((3, 3)), np.zeros((3, 2))],
        lambda t: np.array([1.0, 0.0]),
    ).apply_forces(rod, 0.0)
    # The pulls on the last two elements cancel at the node between them
    pulled = np.abs(rod.external_forces).max(axis=0) > 1e-9
    assert pulled.tolist() == [True, True, True, True, True, False, True]
    np.testing.assert_allclose(rod.external_forces.sum(axis=1), 0.0, atol=1e-12)
    assert np.abs(rod.external_torques).max() < 1e-12
