from elastica.contact_forces import (
    NoContact,
    common_check_systems_validity,
    common_check_systems_identity,
)
from elastica.contact_utils import (
    _elements_to_nodes_inplace,
    _node_to_element_position,
)
from elastica._linalg import (
    _batch_norm,
    _batch_cross,
    _batch_vec_oneD_vec_cross,
    _batch_dot,
    _batch_matvec,
    _batch_matrix_transpose,
)
from elastica.typing import RodType
from typing import Type
from numba import njit
import numpy as np
from mesh_pyelastica.general_rigid_body import GeneralRigidBody
from mesh_pyelastica.SDF import SDFCoordinateTransform


class RodGeneralRigidBodyContact(NoContact, SDFCoordinateTransform):
    """
    This class is for applying contact forces between a rod and a rigid body.

    Examples
    --------
    How to define contact between a rod and rigid body.

    >>> simulator.detect_contact_between(rod, rigid_body).using(
    ...    RodGeneralRigidBodyContact,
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
        velocity_damping_coefficient=0,
        friction_coefficient=0,
    ):
        super(RodGeneralRigidBodyContact, self).__init__()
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
        self.velocity_damping_coefficient = velocity_damping_coefficient
        self.friction_coefficient = friction_coefficient

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: GeneralRigidBody,
    ) -> None:
        """
        Here, we check the allowed system types for contact.
        For derived classes, this method can be overridden to enforce specific system types
        for contact model.
        """

        common_check_systems_validity(system_one, self._allowed_system_one)
        common_check_systems_validity(system_two, self._allowed_system_two)
        common_check_systems_identity(system_one, system_two)
        if system_two.SDF is None:
            raise ValueError(
                "GeneralRigidBody must have an SDF for rod contact. Please provide an SDF when initializing the GeneralRigidBody."
            )
        self._set_SDF_coordinate_transform(system_two)

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [GeneralRigidBody]

    def apply_contact(
        self,
        system_one: RodType,
        system_two: GeneralRigidBody,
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
        self.rod_rigid_body_SDF_contact(
            system_one.position_collection,
            system_one.director_collection,
            system_one.external_forces,
            system_one.external_torques,
            system_one.velocity_collection,
            system_one.omega_collection,
            system_one.radius,
            system_two.position_collection[..., 0].reshape((3, 1)),
            system_two.velocity_collection[..., 0].reshape((3, 1)),
            system_two.omega_collection[..., 0],
            system_two.director_collection[..., 0],
            system_two.external_forces,
            system_two.external_torques,
            system_two.SDF.defining_function,
            system_two.center_of_mass,
            self.SDF_coordinate_transform,
            self.surface_tol,
            self.k,
            self.nu,
            self.velocity_damping_coefficient,
            self.friction_coefficient,
        )

    @staticmethod
    @njit
    def rod_rigid_body_SDF_contact(
        system_one_position_collection,
        system_one_director_collection,
        system_one_external_forces,
        system_one_external_torques,
        system_one_velocity,
        system_one_omega,
        system_one_radius,
        system_two_position,
        system_two_velocity,
        system_two_omega,
        system_two_director,
        system_two_external_forces,
        system_two_external_torques,
        system_two_SDF,
        system_two_center_of_mass,
        SDF_coordinate_transform,
        surface_tol,
        k,
        nu,
        velocity_damping_coefficient,
        friction_coefficient,
    ):
        element_position = _node_to_element_position(system_one_position_collection)
        element_velocity = _node_to_element_position(system_one_velocity)

        # World → body frame
        system_two_frame_center_position = (
            system_two_position - system_two_director.T @ system_two_center_of_mass
        )
        # system_two_position is the position of the center of mass in world frame, system_two_director @ system_two_center_of_mass is the vector from center of mass to origin of body frame in world frame, so their difference gives the position of the origin of body frame in world frame
        relative_position = element_position - system_two_frame_center_position
        body_position = system_two_director @ relative_position

        q = SDF_coordinate_transform(
            body_position
        )  # transfrom to SDF coordinate system (e.g. cylindrical or spherical coordinates if needed)

        # Signed distance and normals
        phi, grad_phi = system_two_SDF(q[0, :], q[1, :], q[2, :])
        grad_phi_norm = _batch_norm(grad_phi)
        normal_body = grad_phi / (grad_phi_norm + 1e-14)

        normal_world = system_two_director.T @ normal_body

        # Distance from rod surface to rigid body surface
        signed_distance_to_surface = phi - system_one_radius

        surface_penetration = np.minimum(0.0, signed_distance_to_surface)

        # Elastic response
        elastic_force = -k * surface_penetration * normal_world

        # Rigid body surface velocity at contact points
        # relative_position_to_CoM = element_position - system_two_position
        surface_body_position = body_position - normal_body * phi
        surface_world_position = (
            system_two_frame_center_position
            + system_two_director.T @ surface_body_position
        )
        relative_position_to_CoM = surface_world_position - system_two_position
        surface_velocity = system_two_velocity - _batch_vec_oneD_vec_cross(
            relative_position_to_CoM, system_two_director.T @ system_two_omega
        )
        surface_offset = -system_one_radius * normal_world
        element_surface_velocity = element_velocity - _batch_cross(
            surface_offset,
            _batch_matvec(
                _batch_matrix_transpose(system_one_director_collection),
                system_one_omega,
            ),
        )
        interpenetration_velocity = element_surface_velocity - surface_velocity
        normal_interpenetration_velocity = (
            _batch_dot(normal_world, interpenetration_velocity) * normal_world
        )
        damping_force = -nu * normal_interpenetration_velocity

        surface_response_force_total = elastic_force + damping_force

        # Friction
        slip_velocity = interpenetration_velocity - normal_interpenetration_velocity
        slip_mag = _batch_norm(slip_velocity)
        slip_unit = slip_velocity / (slip_mag + 1e-14)

        damping_friction = velocity_damping_coefficient * slip_mag
        coulomb_friction = friction_coefficient * _batch_norm(
            surface_response_force_total
        )

        friction_force = -np.minimum(damping_friction, coulomb_friction) * slip_unit
        surface_response_force_total += friction_force

        # Contact mask
        no_contact_idx = np.where(signed_distance_to_surface > surface_tol)[0]
        surface_response_force_total[..., no_contact_idx] = 0.0

        # Apply forces
        forces_sum = np.sum(surface_response_force_total, axis=1)
        system_two_external_forces[..., 0] -= forces_sum
        _elements_to_nodes_inplace(
            surface_response_force_total, system_one_external_forces
        )

        # Torques
        system_one_external_torques += _batch_matvec(
            system_one_director_collection,
            _batch_cross(
                -normal_world * system_one_radius, surface_response_force_total
            ),
        )
        system_two_external_torques[..., 0] += system_two_director @ np.sum(
            _batch_cross(relative_position_to_CoM, -surface_response_force_total),
            axis=1,
        )
