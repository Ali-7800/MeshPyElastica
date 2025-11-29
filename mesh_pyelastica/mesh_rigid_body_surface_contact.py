from elastica.contact_forces import NoContact
from elastica.typing import SystemType, SurfaceType
from typing import Type
from elastica.surface import Plane
from numba import njit
import numpy as np
from mesh_pyelastica.mesh_rigid_body import MeshRigidBody
from numpy.typing import NDArray
from elastica._linalg import (
    _batch_cross,
    _batch_dot,
    _batch_norm,
    _batch_product_k_ik_to_ik,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)


class MeshRigidBodyPlaneContact(NoContact):
    """
    This class is for applying contact forces between a mesh rigid body and a plane.

    Examples
    --------
    How to define contact between a mesh rigid body and a plane.

    >>> simulator.detect_contact_between(mesh_rigid_body,plane).using(
    ...    MeshRigidBodyPlaneContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        surface_tol: float = 1e-4,
        velocity_damping_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
    ):
        super(MeshRigidBodyPlaneContact, self).__init__()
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

    @property
    def _allowed_system_one(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [Plane]

    def apply_contact(
        self,
        system_one: SystemType,
        system_two: SurfaceType,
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

        self.mesh_plane_contact(
            system_two.origin,
            system_two.normal,
            self.surface_tol,
            self.k,
            self.nu,
            self.velocity_damping_coefficient,
            self.friction_coefficient,
            system_one.position_collection[..., 0].reshape((3, 1)),
            system_one.director_collection[..., 0],
            system_one.velocity_collection[..., 0].reshape((3, 1)),
            system_one.omega_collection[..., 0],
            system_one.distance_to_vertices,
            system_one.direction_to_vertices,
            system_one.external_forces,
            system_one.external_torques,
        )

    @staticmethod
    @njit(cache=True)
    def mesh_plane_contact(
        plane_origin: NDArray[np.float64],
        plane_normal: NDArray[np.float64],
        surface_tol: np.float64,
        k: np.float64,
        nu: np.float64,
        velocity_damping_coefficient: np.float64,
        friction_coefficient: np.float64,
        position: NDArray[np.float64],
        director: NDArray[np.float64],
        velocity: NDArray[np.float64],
        omega: NDArray[np.float64],
        distance_to_vertices: NDArray[np.float64],
        direction_to_vertices: NDArray[np.float64],
        external_forces: NDArray[np.float64],
        external_torques: NDArray[np.float64],
    ):
        """
        This function computes the plane force response on the element, in the
        case of contact. Contact model given in Eqn 4.8 Gazzola et. al. RSoS 2018 paper
        is used.

        Parameters
        ----------
        system

        Returns
        -------
        magnitude of the plane response
        """

        # Elastic force response due to penetration
        vector_to_vertices = _batch_product_k_ik_to_ik(
            distance_to_vertices, director @ direction_to_vertices
        )  # (N,)*(3,3)*(3,N)
        vertex_positions = position + vector_to_vertices

        distance_from_plane = _batch_product_i_ik_to_k(
            plane_normal, (vertex_positions - plane_origin)
        )
        plane_penetration = np.minimum(distance_from_plane, 0.0)
        elastic_force = -k * _batch_product_i_k_to_ik(plane_normal, plane_penetration)

        # Damping force response due to velocity towards the plane
        vertex_velocity = velocity + _batch_vec_oneD_vec_cross(
            vector_to_vertices, omega
        )  # (3,) + (3,) (3,N) v_com + omegaxr
        normal_component_of_vertex_velocity = _batch_product_i_ik_to_k(
            plane_normal, vertex_velocity
        )
        damping_force = -nu * _batch_product_i_k_to_ik(
            plane_normal, normal_component_of_vertex_velocity
        )

        # Compute total plane response force
        plane_response_force_total = elastic_force + damping_force

        # Compute friction
        slip_interpenetration_velocity = (
            vertex_velocity - normal_component_of_vertex_velocity
        )
        slip_interpenetration_velocity_mag = np.linalg.norm(
            slip_interpenetration_velocity
        )
        slip_interpenetration_velocity_unitized = slip_interpenetration_velocity / (
            slip_interpenetration_velocity_mag + 1e-14
        )
        # Compute friction force in the slip direction.
        damping_force_in_slip_direction = (
            velocity_damping_coefficient * slip_interpenetration_velocity_mag
        )
        # Compute Coulombic friction
        coulombic_friction_force = friction_coefficient * np.linalg.norm(
            plane_response_force_total
        )
        # Compare damping force in slip direction and kinetic friction and minimum is the friction force.
        friction_force = (
            -np.minimum(damping_force_in_slip_direction, coulombic_friction_force)
            * slip_interpenetration_velocity_unitized
        )
        # Update contact force
        plane_response_force_total += friction_force

        # Check if the rod elements are in contact with plane.
        no_contact_point_idx = np.where((distance_from_plane) > surface_tol)[0]
        # If rod element does not have any contact with plane, plane cannot apply response
        # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
        plane_response_force_total[..., no_contact_point_idx] = 0.0

        # Update the external forces
        external_forces[..., 0] += np.sum(plane_response_force_total, axis=1)
        response_torques = _batch_cross(vector_to_vertices, plane_response_force_total)
        response_torques_sum = np.sum(response_torques, axis=1)
        external_torques[..., 0] -= director @ response_torques_sum
