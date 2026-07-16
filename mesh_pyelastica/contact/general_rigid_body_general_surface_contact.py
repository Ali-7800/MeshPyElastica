from elastica.contact_forces import (
    S1,
    S2,
    NoContact,
    common_check_systems_identity,
    common_check_systems_validity,
)
from elastica.typing import SystemType
from typing import Type
from numba import njit
import numpy as np
from mesh_pyelastica.SDF import SDFCoordinateTransform
from mesh_pyelastica.general_rigid_body import GeneralRigidBody
from mesh_pyelastica.general_surface import GeneralSurface
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_dot,
    _batch_vec_oneD_vec_cross,
)


class GeneralRigidBodyGeneralSurfaceContact(NoContact, SDFCoordinateTransform):
    """
    Contact between a GeneralRigidBody and GeneralSurface, GeneralRigidBody must have a mesh and the GeneralSurface must have a signed distance function.

    Examples
    --------
    >>> simulator.detect_contact_between(system_one, system_two).using(
    ...    GeneralRigidBodyGeneralSurfaceContact,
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
        super(GeneralRigidBodyGeneralSurfaceContact, self).__init__()
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.velocity_damping_coefficient = velocity_damping_coefficient
        self.friction_coefficient = friction_coefficient

    @property
    def _allowed_system_one(self) -> list[Type]:
        return [GeneralRigidBody]

    @property
    def _allowed_system_two(self) -> list[Type]:
        return [GeneralSurface]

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
        if not hasattr(system_one, "mesh") or not hasattr(system_two, "SDF"):
            raise ValueError(
                "System one must have a mesh attribute and system two must have a signed distance function (SDF) attribute for GeneralRigidBodyGeneralSurfaceContact."
            )
        self._set_SDF_coordinate_transform(system_two)

    def apply_contact(
        self,
        system_one: SystemType,  # MeshRigidBody
        system_two: SystemType,  # CartesianImplicitFunctionRigidBody
        time: np.float64 = np.float64(0.0),
    ) -> None:

        self.mesh_SDF_contact(
            system_one.position_collection[..., 0].reshape((3, 1)),
            system_one.center_of_mass,
            system_one.director_collection[..., 0],
            system_one.velocity_collection[..., 0].reshape((3, 1)),
            system_one.omega_collection[..., 0],
            system_one.external_forces,
            system_one.external_torques,
            system_one.mesh.points.T.astype(np.float64),
            system_one.vertex_area,
            system_two.SDF.defining_function,
            self.SDF_coordinate_transform,
            self.surface_tol,
            self.k,
            self.nu,
            self.velocity_damping_coefficient,
            self.friction_coefficient,
        )

    @staticmethod
    @njit
    def mesh_SDF_contact(
        system_one_position,
        system_one_center_of_mass,
        system_one_director,
        system_one_velocity,
        system_one_omega,
        system_one_external_forces,
        system_one_external_torques,
        system_one_vertices,
        system_one_vertex_area,
        system_two_SDF,
        SDF_coordinate_transform,
        surface_tol,
        k,
        nu,
        velocity_damping_coefficient,
        friction_coefficient,
    ):
        """
        Mesh ↔ Static SDF contact
        """

        # ---------------------------------------------------
        # Mesh vertex positions in world frame
        # ---------------------------------------------------
        vector_to_vertices_relative_to_CoM = system_one_director.T @ (
            system_one_vertices - system_one_center_of_mass
        )
        vertex_positions = system_one_position + vector_to_vertices_relative_to_CoM

        # ---------------------------------------------------
        # Signed distance + normals
        # ---------------------------------------------------
        q = SDF_coordinate_transform(
            vertex_positions
        )  # transfrom to SDF coordinate system (e.g. cylindrical or spherical coordinates if needed)

        # Signed distance and normals
        phi, grad_phi = system_two_SDF(q[0, :], q[1, :], q[2, :])

        grad_phi_norm = _batch_norm(grad_phi)
        non_zero_phi = np.where(grad_phi_norm > 1e-14)[0]
        normal_world = np.zeros_like(grad_phi)
        normal_world[..., non_zero_phi] = grad_phi[..., non_zero_phi] / (
            grad_phi_norm[non_zero_phi]
        )

        # ---------------------------------------------------
        # Penetration
        # ---------------------------------------------------
        signed_distance_to_surface = phi
        surface_penetration = np.minimum(0.0, signed_distance_to_surface)
        elastic_force = -k * surface_penetration * normal_world

        # ---------------------------------------------------
        # Velocities
        # ---------------------------------------------------
        vertex_velocity = system_one_velocity - _batch_vec_oneD_vec_cross(
            vector_to_vertices_relative_to_CoM, system_one_director.T @ system_one_omega
        )

        normal_velocity = _batch_dot(normal_world, vertex_velocity) * normal_world

        damping_force = -nu * normal_velocity

        surface_response_force_total = (
            elastic_force + damping_force
        ) * system_one_vertex_area  # scale by vertex area so force won't depend on mesh resolution)

        # ---------------------------------------------------
        # Friction
        # ---------------------------------------------------
        slip_velocity = vertex_velocity - normal_velocity
        slip_mag = _batch_norm(slip_velocity)
        non_zero_slip = np.where(slip_mag > 1e-14)[0]
        slip_unit = np.zeros_like(slip_velocity)
        slip_unit[..., non_zero_slip] = (
            slip_velocity[..., non_zero_slip] / slip_mag[non_zero_slip]
        )

        damping_friction = (
            velocity_damping_coefficient * slip_mag * system_one_vertex_area
        )  # scale by vertex area so force won't depend on mesh resolution
        coulomb_friction = friction_coefficient * _batch_norm(
            surface_response_force_total
        )
        friction_force = -np.minimum(damping_friction, coulomb_friction) * slip_unit
        surface_response_force_total += friction_force

        # ---------------------------------------------------
        # Contact mask
        # ---------------------------------------------------
        no_contact_idx = np.where(signed_distance_to_surface > surface_tol)[0]
        surface_response_force_total[..., no_contact_idx] = 0.0

        # ---------------------------------------------------
        # Apply forces
        # ---------------------------------------------------
        forces_sum = np.sum(surface_response_force_total, axis=1)
        system_one_external_forces[..., 0] += forces_sum

        # ---------------------------------------------------
        # Torques
        # ---------------------------------------------------
        system_one_external_torques[..., 0] += system_one_director @ np.sum(
            _batch_cross(
                vector_to_vertices_relative_to_CoM, surface_response_force_total
            ),
            axis=1,
        )
