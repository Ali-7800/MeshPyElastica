__doc__ = """ Test the forces of muscles that press on the rod along their path """

import elastica as ea
import numpy as np
import pytest
from mesh_pyelastica import (
    RodVirtualMuscleGroupParallelConnection,
    RodVirtualMuscleParallelConnection,
    VirtualMuscle,
)

N = 8
TENSION = 3.0


def muscle():
    return VirtualMuscle(1.0, 0.7, 0.01, lambda x: TENSION, lambda x: TENSION, 1)


def rod(bend=1.5):
    """A rod along a helix, with directors that follow it and twist."""
    system = ea.CosseratRod.straight_rod(
        n_elements=N,
        start=np.zeros(3),
        direction=np.array([1.0, 0.0, 0.0]),
        normal=np.array([0.0, 1.0, 0.0]),
        base_length=1.0,
        base_radius=0.05,
        density=1000.0,
        youngs_modulus=1e6,
    )
    s = np.linspace(0, 1, N + 1)
    system.position_collection[1] = 0.3 * (1 - np.cos(bend * s))
    system.position_collection[2] = 0.2 * bend * s**2
    tangents = np.diff(system.position_collection)
    tangents /= np.linalg.norm(tangents, axis=0)
    for i, tangent in enumerate(tangents.T):
        side = np.cross(tangent, [np.sin(bend * i / N), 0.0, np.cos(bend * i / N)])
        side /= np.linalg.norm(side)
        system.director_collection[..., i] = [side, np.cross(tangent, side), tangent]
    return system


OFFSETS = np.array([np.full(N, 0.04), np.linspace(-0.03, 0.03, N), np.zeros(N)])


def group(elements=np.arange(N), **options):
    return RodVirtualMuscleGroupParallelConnection(
        [muscle()],
        [elements],
        [OFFSETS[:, elements]],
        lambda t: np.array([0.0]),
        **options,
    )


def single(**options):
    return RodVirtualMuscleParallelConnection(
        muscle(), 0, N - 1, [[v] for v in OFFSETS.T], lambda t: 0.0, **options
    )


def total(system):
    """The total force on a rod, and the total torque about the origin."""
    torques = np.einsum(
        "jik,jk->i", system.director_collection, system.external_torques
    )
    arms = np.cross(system.position_collection.T, system.external_forces.T).sum(axis=0)
    return system.external_forces.sum(axis=1), torques + arms


@pytest.mark.parametrize("make", [group, single])
def test_forces_and_torques_add_up_to_zero(make):
    system = rod()
    make(press_on_rod=True).apply_forces(system, 0.0)
    for x in total(system):
        np.testing.assert_allclose(x, 0.0, atol=1e-10)
    # Without the option the two ends are pulled in different directions
    system = rod()
    make().apply_forces(system, 0.0)
    assert np.linalg.norm(total(system)[0]) > 0.5


def test_part_of_a_rod_and_several_muscles():
    system, alone = rod(), rod()
    parts = [np.arange(1, 6), np.array([2, 4, 7]), np.array([0, 5])]
    RodVirtualMuscleGroupParallelConnection(
        [muscle() for _ in parts],
        parts,
        [OFFSETS[:, part] for part in parts],
        lambda t: np.zeros(3),
        press_on_rod=True,
    ).apply_forces(system, 0.0)
    for part in parts:
        group(part, press_on_rod=True).apply_forces(alone, 0.0)
    for x in total(system):
        np.testing.assert_allclose(x, 0.0, atol=1e-10)
    np.testing.assert_allclose(system.external_forces, alone.external_forces)
    np.testing.assert_allclose(system.external_torques, alone.external_torques)


def length(system):
    centers = (
        system.position_collection[:, 1:] + system.position_collection[:, :-1]
    ) / 2
    points = centers + np.einsum("jik,jk->ik", system.director_collection, OFFSETS)
    return np.linalg.norm(np.diff(points), axis=0).sum()


@pytest.mark.parametrize("make", [group, single])
def test_work_is_tension_times_shortening(make):
    """For any small motion, the forces do the work that shortens the muscle."""
    system = rod()
    make(press_on_rod=True).apply_forces(system, 0.0)
    rng = np.random.default_rng(1)
    move, turn = rng.normal(size=(3, N + 1)), rng.normal(size=(3, N))
    lengths = []
    for step in (1e-6, -1e-6):
        moved = rod()
        moved.position_collection += step * move
        for i in range(N):
            x, y, z = step * turn[:, i]  # about the directors
            small = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
            q = moved.director_collection[..., i]
            moved.director_collection[..., i] = q + small @ q
        lengths.append(length(moved))
    work = (system.external_forces * move).sum() + (
        system.external_torques * turn
    ).sum()
    assert work == pytest.approx(-TENSION * (lengths[0] - lengths[1]) / 2e-6, rel=1e-5)


def test_classes_agree():
    systems = rod(), rod()
    for system, make in zip(systems, (group, single)):
        make(press_on_rod=True).apply_forces(system, 0.0)
    np.testing.assert_allclose(
        systems[0].external_forces, systems[1].external_forces, atol=1e-12
    )
    np.testing.assert_allclose(
        systems[0].external_torques, systems[1].external_torques, atol=1e-12
    )


def test_no_difference_for_a_straight_muscle():
    systems = [
        ea.CosseratRod.straight_rod(
            N,
            np.zeros(3),
            np.eye(3)[0],
            np.eye(3)[1],
            1.0,
            0.05,
            1e3,
            youngs_modulus=1e6,
        )
        for _ in range(2)
    ]
    for system, press in zip(systems, (True, False)):
        RodVirtualMuscleGroupParallelConnection(
            [muscle()],
            [np.arange(N)],
            [np.tile([[0.04], [0.0], [0.0]], N)],
            lambda t: np.array([0.0]),
            press_on_rod=press,
        ).apply_forces(system, 0.0)
    np.testing.assert_allclose(
        systems[0].external_forces, systems[1].external_forces, atol=1e-12
    )


@pytest.mark.parametrize("make", [group, single])
def test_wrong_option(make):
    with pytest.raises(TypeError, match="press_on_rod"):
        make(press_on_rod="yes")
