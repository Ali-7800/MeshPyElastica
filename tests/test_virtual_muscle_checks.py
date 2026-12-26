__doc__ = """ Test the argument checks of virtual muscles along a rod """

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
