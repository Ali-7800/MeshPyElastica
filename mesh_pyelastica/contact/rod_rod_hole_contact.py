from elastica.contact_forces import NoContact, common_check_systems_validity
from elastica.typing import RodType, RigidBodyType
from elastica.rigidbody.rigid_body import RigidBodyBase
from numba import njit
import numpy as np
from mesh_pyelastica.mesh_contact_utils import _find_points_in_cylinder
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)
from elastica.contact_utils import (
    _elements_to_nodes_inplace,
    _node_to_element_position,
    _node_to_element_velocity,
)


class RodRodHoleContact(NoContact):
    """
    This class is for applying contact forces between a rod and the interior of another rod.

    Examples
    --------
    How to define contact between a rod and the interior of another rod.

    >>> simulator.detect_contact_between(rod_1, rod_2).using(
    ...    RodRigidBodyCircularHoleContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        surface_tol=1e-4,
    ):
        super(RodRodHoleContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        surface_tol : float
            Contact surface tolerace constant.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol

    def apply_contact(
        self,
        system_one: RodType,
        system_two: RodType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between a rod and a rigid body.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: SystemType
            Rigid body object.

        """
        self.apply_force_numba(
            system_one.position_collection,
            system_one.velocity_collection,
            system_one.external_forces,
            system_one.radius,
            system_one.mass,
            system_two.position_collection,
            system_two.velocity_collection,
            system_two.director_collection,
            system_two.tangents,
            system_two.lengths,
            system_two.radius,
            system_two.mass,
            system_two.external_forces,
            system_two.external_torques,
            self.surface_tol,
            self.k,
            self.nu,
        )

    @staticmethod
    @njit(cache=True)
    def apply_force_numba(
        system_one_position_collection,
        system_one_velocity_collection,
        system_one_external_forces,
        system_one_radius,
        system_one_mass,
        system_two_position_collection,
        system_two_velocity_collection,
        system_two_director_collection,
        system_two_tangents,
        system_two_lengths,
        system_two_radius,
        system_two_mass,
        system_two_external_forces,
        system_two_external_torques,
        surface_tol,
        k,
        nu,
    ):

        # find elements inside hole
        element_position = _node_to_element_position(system_one_position_collection)
        hole_centers = _node_to_element_position(system_two_position_collection)
        system_one_element_velocity = _node_to_element_velocity(
            system_one_mass, system_one_velocity_collection
        )
        system_two_element_velocity = _node_to_element_velocity(
            system_two_mass, system_two_velocity_collection
        )
        n_cylinders = hole_centers.shape[-1]
        for i in range(n_cylinders):
            hole_center = hole_centers[:, i : i + 1]
            hole_axis = system_two_tangents[:, i]
            hole_length = system_two_lengths[i]
            (
                elements_outside_hole_idx,
                elements_to_hole_center,
                elements_to_hole_center_in_radial_direction,
            ) = _find_points_in_cylinder(
                element_position,
                hole_center,
                hole_axis,
                hole_length,
            )
            elements_penetration = (
                system_two_radius[i]
                - system_one_radius
                - _batch_norm(elements_to_hole_center_in_radial_direction)
            )
            no_penetration_idx = np.where(elements_penetration > surface_tol)[0]
            elastic_force = -k * elements_to_hole_center_in_radial_direction
            contact_points_to_system_two_center = (
                element_position - system_two_position_collection[..., i : i + 1]
            )
            contact_points_velocity = system_two_element_velocity[
                ..., i : i + 1
            ]  # - _batch_vec_oneD_vec_cross(contact_points_to_system_two_center,system_two_director.T@system_two_omega)
            damping_force = nu * (contact_points_velocity - system_one_element_velocity)

            total_force = elastic_force + damping_force
            total_force[..., elements_outside_hole_idx] = (
                0.0  # elements outside hole have no force applied on them
            )
            total_force[..., no_penetration_idx] = (
                0.0  # elements not penetrating the hole have no force applied on them
            )
            _elements_to_nodes_inplace(total_force, system_one_external_forces)
            system_two_external_forces[:, 0] += np.sum(-total_force, axis=1)
            system_two_external_torques[:, 0] += system_two_director_collection[
                ..., i
            ] @ np.sum(
                _batch_cross(contact_points_to_system_two_center, -total_force), axis=1
            )
