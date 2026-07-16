from elastica.contact_forces import (
    S1,
    S2,
    NoContact,
    common_check_systems_identity,
    common_check_systems_validity,
)
from typing import Type
from elastica.surface.plane import Plane
from numba import njit
import numpy as np
from mesh_pyelastica.general_rigid_body import GeneralRigidBody
from numpy.typing import NDArray
from elastica._linalg import (
    _batch_cross,
    _batch_dot,
    _batch_norm,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)


class GeneralRigidBodyPlaneContact(NoContact):
    """
    This class is for applying contact forces between a general rigid body and a plane, the general rigid body must have a mesh.

    Examples
    --------
    How to define contact between a general rigid body and a plane.

    >>> simulator.detect_contact_between(general_rigid_body,plane).using(
    ...    GeneralRigidBodyPlaneContact,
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
        super(GeneralRigidBodyPlaneContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        surface_tol : float
            Contact surface tolerace constant.
        velocity_damping_coefficient: float
            Contact velocity damping coefficient.
        friction_coefficient: float
            Contact velocity damping coefficient.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.velocity_damping_coefficient = velocity_damping_coefficient
        self.friction_coefficient = friction_coefficient

    @property
    def _allowed_system_one(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [GeneralRigidBody]

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [Plane]

    def _check_systems_validity(
        self,
        system_one: S1,
        system_two: S2,
    ) -> None:
        """
        Here, we check the allowed system types for contact.
        For derived classes, this method can be overridden to enforce specific system types
        for contact model.
        """

        common_check_systems_validity(system_one, self._allowed_system_one)
        common_check_systems_validity(system_two, self._allowed_system_two)
        common_check_systems_identity(system_one, system_two)
        if not hasattr(system_one, "mesh"):
            raise ValueError(
                "System one must have a mesh attribute for GeneralRigidBodyPlaneContact."
            )

    def apply_contact(
        self,
        system_one: GeneralRigidBody,
        system_two: Plane,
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
            system_one.mesh.points.T.astype(np.float64),
            system_one.center_of_mass,
            system_one.vertex_area,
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
        vertices: NDArray[np.float64],
        center_of_mass: NDArray[np.float64],
        vertex_area: NDArray[np.float64],
        external_forces: NDArray[np.float64],
        external_torques: NDArray[np.float64],
    ):
        """
        Mesh ↔ Static Plane contact
        """

        # ---------------------------------------------------
        # Mesh vertex positions in world frame
        # ---------------------------------------------------
        vector_to_vertices_relative_to_CoM = director.T @ (
            vertices - center_of_mass
        )  # vector from center of mass to mesh vertices in world frame
        vertex_positions = position + vector_to_vertices_relative_to_CoM

        # ---------------------------------------------------
        # Penetration
        # ---------------------------------------------------
        distance_from_plane = _batch_product_i_ik_to_k(
            plane_normal, (vertex_positions - plane_origin)
        )
        plane_penetration = np.minimum(distance_from_plane, 0.0)
        elastic_force = -k * _batch_product_i_k_to_ik(plane_normal, plane_penetration)

        # ---------------------------------------------------
        # Velocities
        # ---------------------------------------------------
        vertex_velocity = velocity - _batch_vec_oneD_vec_cross(
            vector_to_vertices_relative_to_CoM, director.T @ omega
        )  # (3,) + (3,) (3,N)
        normal_component_of_vertex_velocity = _batch_product_i_ik_to_k(
            plane_normal, vertex_velocity
        )
        normal_vertex_velocity = _batch_product_i_k_to_ik(
            plane_normal, normal_component_of_vertex_velocity
        )
        damping_force = -nu * normal_vertex_velocity

        # Compute total plane response force
        plane_response_force_total = (
            elastic_force + damping_force
        ) * vertex_area  # scale by vertex area so force won't depend on mesh resolution

        # ---------------------------------------------------
        # Friction
        # ---------------------------------------------------
        # Compute friction
        slip_interpenetration_velocity = vertex_velocity - normal_vertex_velocity
        slip_interpenetration_velocity_mag = _batch_norm(slip_interpenetration_velocity)
        non_zero_slip = np.where(slip_interpenetration_velocity_mag > 1e-14)[0]
        slip_interpenetration_velocity_unitized = np.zeros_like(
            slip_interpenetration_velocity
        )
        slip_interpenetration_velocity_unitized[..., non_zero_slip] = (
            slip_interpenetration_velocity[..., non_zero_slip]
            / slip_interpenetration_velocity_mag[non_zero_slip]
        )
        # Compute friction force in the slip direction.
        damping_force_in_slip_direction = (
            velocity_damping_coefficient
            * slip_interpenetration_velocity_mag
            * vertex_area  # scale by vertex area so force won't depend on mesh resolution
        )
        # Compute Coulombic friction
        coulombic_friction_force = friction_coefficient * _batch_norm(
            plane_response_force_total
        )
        # Compare damping force in slip direction and kinetic friction and minimum is the friction force.
        friction_force = (
            -np.minimum(damping_force_in_slip_direction, coulombic_friction_force)
            * slip_interpenetration_velocity_unitized
        )
        # Update contact force
        plane_response_force_total += friction_force

        # ---------------------------------------------------
        # Contact mask
        # ---------------------------------------------------
        # Check if the vertices are in contact with plane.
        no_contact_point_idx = np.where((distance_from_plane) > surface_tol)[0]
        # If the vertices do not have any contact with plane, plane cannot apply response
        # force on the vertex. Thus lets set plane response force to 0.0 for the no contact points.
        plane_response_force_total[..., no_contact_point_idx] = 0.0

        # ---------------------------------------------------
        # Apply forces and torques
        # ---------------------------------------------------
        external_forces[..., 0] += np.sum(plane_response_force_total, axis=1)
        external_torques[..., 0] += director @ np.sum(
            _batch_cross(
                vector_to_vertices_relative_to_CoM, plane_response_force_total
            ),
            axis=1,
        )


# class MeshRigidBodyFunctionBasedSurfaceContact(NoContact):
#     """
#     This class is for applying contact forces between a mesh rigid body and a function based surface.

#     Examples
#     --------
#     How to define contact between a mesh rigid body and a function based surface.

#     >>> simulator.detect_contact_between(mesh_rigid_body,surface).using(
#     ...    MeshRigidBodyFunctionBasedSurfaceContact,
#     ...    k = 1,
#     ...    nu = 1e-2,
#     ...    surface_tol = 1e-4,
#     ... )

#     """

#     def __init__(
#         self,
#         k: float,
#         nu: float,
#         surface_tol: float = 1e-4,
#         velocity_damping_coefficient: float = 0.0,
#         friction_coefficient: float = 0.0,
#     ):
#         super(MeshRigidBodyFunctionBasedSurfaceContact, self).__init__()
#         """
#         Parameters
#         ----------
#         k : float
#             Contact spring constant.
#         nu : float
#             Contact damping constant.
#         surface_tol : float
#             Contact surface tolerace constant.
#         """
#         self.k = k
#         self.nu = nu
#         self.surface_tol = surface_tol
#         self.velocity_damping_coefficient = velocity_damping_coefficient
#         self.friction_coefficient = friction_coefficient

#     @property
#     def _allowed_system_one(self) -> list[Type]:
#         # Modify this list to include the allowed system types for contact
#         return [MeshRigidBody]

#     @property
#     def _allowed_system_two(self) -> list[Type]:
#         # Modify this list to include the allowed system types for contact
#         return [FunctionBasedSurface]

#     def apply_contact(
#         self,
#         system_one: SystemType,
#         system_two: SurfaceType,
#         time: np.float64 = np.float64(0.0),
#     ) -> None:
#         """
#         Apply contact forces and torques between a rod and a rigid body.

#         Parameters
#         ----------
#         system_one: RodType
#             Rod object.
#         system_two: SystemType
#             Rigid body object.

#         """
#         self.mesh_function_based_surface_contact(
#             system_two.origin,
#             system_two.x_axis,
#             system_two.y_axis,
#             system_two.z_axis,
#             system_two.defining_function,
#             self.surface_tol,
#             self.k,
#             self.nu,
#             self.velocity_damping_coefficient,
#             self.friction_coefficient,
#             system_one.position_collection[..., 0].reshape((3, 1)),
#             system_one.director_collection[..., 0],
#             system_one.velocity_collection[..., 0].reshape((3, 1)),
#             system_one.omega_collection[..., 0],
#             system_one.distance_to_vertices,
#             system_one.direction_to_vertices,
#             system_one.external_forces,
#             system_one.external_torques,
#         )

#     @staticmethod
#     @njit(cache=True)
#     def mesh_function_based_surface_contact(
#         origin: NDArray[np.float64],
#         x_axis: NDArray[np.float64],
#         y_axis: NDArray[np.float64],
#         z_axis: NDArray[np.float64],
#         defining_function: callable,
#         surface_tol: np.float64,
#         k: np.float64,
#         nu: np.float64,
#         velocity_damping_coefficient: np.float64,
#         friction_coefficient: np.float64,
#         position: NDArray[np.float64],
#         director: NDArray[np.float64],
#         velocity: NDArray[np.float64],
#         omega: NDArray[np.float64],
#         distance_to_vertices: NDArray[np.float64],
#         direction_to_vertices: NDArray[np.float64],
#         external_forces: NDArray[np.float64],
#         external_torques: NDArray[np.float64],
#     ):
#         """
#         This function computes the function based force response on the element, in the
#         case of contact. Contact model given in Eqn 4.8 Gazzola et. al. RSoS 2018 paper
#         is used.

#         Parameters
#         ----------
#         system

#         Returns
#         -------
#         magnitude of the plane response
#         """

#         # Elastic force response due to penetration
#         vector_to_vertices = _batch_product_k_ik_to_ik(
#             distance_to_vertices, director @ direction_to_vertices
#         )  # (N,)*(3,3)*(3,N)
#         vertex_positions = position + vector_to_vertices

#         vertices_to_origin = vertex_positions - origin
#         vertices_x = _batch_product_i_ik_to_k(x_axis, vertices_to_origin)
#         vertices_y = _batch_product_i_ik_to_k(y_axis, vertices_to_origin)
#         vertices_z = _batch_product_i_ik_to_k(z_axis, vertices_to_origin)
#         (
#             surface_z,
#             surface_normal_x,
#             surface_normal_y,
#             surface_normal_z,
#         ) = defining_function(vertices_x, vertices_y)
#         distance_from_surface = vertices_z - surface_z
#         surface_penetration = np.minimum(distance_from_surface, 0.0)
#         surface_normal = (
#             # _batch_product_i_k_to_ik(x_axis, surface_normal_x)
#             # + _batch_product_i_k_to_ik(y_axis, surface_normal_y)
#             +_batch_product_i_k_to_ik(z_axis, surface_normal_z)
#         )
#         elastic_force = -k * surface_penetration * surface_normal
#         # Damping force response due to velocity towards the plane
#         vertex_velocity = velocity + director.T @ _batch_vec_oneD_vec_cross(
#             vector_to_vertices, omega
#         )  # (3,) + (3,) (3,N) v_com + omegaxr
#         # print(np.linalg.norm(omega))
#         normal_component_of_vertex_velocity = _batch_dot(
#             surface_normal, vertex_velocity
#         )
#         damping_force = -nu * normal_component_of_vertex_velocity * surface_normal
#         # normal_component_of_vertex_velocity = _batch_product_i_ik_to_k(velocity.reshape((3,)),surface_normal)
#         normal_vertex_velocity = normal_component_of_vertex_velocity * surface_normal
#         damping_force = -nu * normal_vertex_velocity

#         # Compute total plane response force
#         plane_response_force_total = elastic_force + damping_force

#         # Compute friction
#         slip_interpenetration_velocity = velocity - normal_vertex_velocity
#         # print(np.linalg.norm(velocity))
#         slip_interpenetration_velocity_mag = _batch_norm(slip_interpenetration_velocity)
#         slip_interpenetration_velocity_unitized = slip_interpenetration_velocity / (
#             slip_interpenetration_velocity_mag + 1e-14
#         )
#         # Compute friction force in the slip direction.
#         damping_force_in_slip_direction = (
#             velocity_damping_coefficient * slip_interpenetration_velocity_mag
#         )
#         # Compute Coulombic friction
#         coulombic_friction_force = friction_coefficient * _batch_norm(
#             plane_response_force_total
#         )
#         # Compare damping force in slip direction and kinetic friction and minimum is the friction force.
#         friction_force = (
#             -np.minimum(damping_force_in_slip_direction, coulombic_friction_force)
#             * slip_interpenetration_velocity_unitized
#         )
#         # Update contact force
#         plane_response_force_total += friction_force

#         # Check if the vertices are in contact with plane.
#         no_contact_point_idx = np.where((distance_from_surface) > surface_tol)[0]
#         # If the vertices do not have any contact with plane, plane cannot apply response
#         # force on the vertex. Thus lets set plane response force to 0.0 for the no contact points.
#         plane_response_force_total[..., no_contact_point_idx] = 0.0

#         # Update the external forces
#         # print(np.average(plane_response_force_total, axis=0))
#         external_forces[..., 0] += np.sum(plane_response_force_total, axis=1)
#         response_torques = _batch_cross(vector_to_vertices, plane_response_force_total)
#         response_torques_sum = np.sum(response_torques, axis=1)
#         external_torques[..., 0] -= director @ response_torques_sum
