from elastica.contact_forces import NoContact
from elastica.typing import SystemType
from elastica.rigidbody.rigid_body import RigidBodyBase
from typing import Type
from numba import njit
import numpy as np
from mesh_pyelastica.mesh_rigid_body import MeshRigidBody
from numpy.typing import NDArray
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_dot,
    _batch_product_k_ik_to_ik,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)


class RigidBodyRigidBody2DHingeContact(NoContact):
    """
    This class is for applying contact forces between two rigid bodies that is predefined.

    Examples
    --------
    How to define contact between two rigid bodies.

    >>> simulator.detect_contact_between(rigid_body, rigid_body).using(
    ...    RigidBodyRigidBody2DHingeContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    leaf_1 = np.array([0,0,1]),
    ...    leaf_2 = np.array([0,1,0]),
    ... )

    """

    def __init__(
        self,
        k: float,
        kt: float,
        nu: float,
        leaf_1: np.ndarray,
        leaf_2: np.ndarray,
    ):
        super(RigidBodyRigidBody2DHingeContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        kt : float
            Contact rotational constant.
        nu : float
            Contact damping constant.
        leaf_1 : np.array
            Direction of the leaf in the first rigid body
        leaf_2 : np.array
            Direction of the leaf in the second rigid body
        """
        self.k = k
        self.kt = kt
        self.nu = nu
        self.hinge_tol = 1e-4
        self.leaf_1 = leaf_1 / np.linalg.norm(leaf_1)
        self.leaf_2 = leaf_2 / np.linalg.norm(leaf_2)
        self.hinge_direction = np.cross(self.leaf_1, self.leaf_2)
        self.hinge_direction /= np.linalg.norm(self.hinge_direction)

    @property
    def _allowed_system_one(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def apply_contact(
        self,
        system_one: SystemType,
        system_two: SystemType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between two rigid body objects.

        Parameters
        ----------
        system_one: SystemType
            Rigid body object.
        system_two: SystemType
            Rigid body object.

        """

        self.hinge_contact(
            system_one.director_collection,
            system_two.director_collection,
            system_one.external_torques,
            system_two.external_torques,
            self.leaf_1,
            self.leaf_2,
            self.hinge_direction,
            self.hinge_tol,
            system_one.omega_collection,
            system_two.omega_collection,
            self.nu,
            self.kt,
        )

        return

    @staticmethod
    @njit(cache=True)
    def hinge_contact(
        system_one_director_collection,
        system_two_director_collection,
        system_one_external_torques,
        system_two_external_torques,
        leaf_1,
        leaf_2,
        hinge_direction,
        hinge_tol,
        system_one_omega_collection,
        system_two_omega_collection,
        nu,
        kt,
    ):
        first_leaf_global_vector = system_one_director_collection[..., 0] @ leaf_1
        second_leaf_global_vector = system_two_director_collection[..., 0] @ leaf_2
        # print(np.degrees(np.arccos(np.dot(first_leaf_global_vector,second_leaf_global_vector))))
        current_hinge = np.cross(first_leaf_global_vector, second_leaf_global_vector)
        if (np.dot(current_hinge, hinge_direction) < hinge_tol) and (
            np.dot(first_leaf_global_vector, second_leaf_global_vector) > 0
        ):
            # compute the restoring torque
            # torque_mag_on_system_one_in_hinge_direction = np.dot(system_one_external_torques[..., 0],system_one_director_collection[..., 0].T@hinge_direction)
            # if torque_mag_on_system_one_in_hinge_direction>0:
            #     system_one_external_torques[..., 0] -=  torque_mag_on_system_one_in_hinge_direction*hinge_direction
            # torque_mag_on_system_two_in_hinge_direction = np.dot(system_two_external_torques[..., 0],system_two_director_collection[..., 0].T@hinge_direction)
            # if torque_mag_on_system_two_in_hinge_direction>0:
            #     system_two_external_torques[..., 0] -=  torque_mag_on_system_two_in_hinge_direction*hinge_direction
            damping_torque = nu * (
                system_two_omega_collection[..., 0]
                - system_one_omega_collection[..., 0]
            )
            # The opposite torque will be applied on link one
            system_one_external_torques[..., 0] -= kt * current_hinge + damping_torque
            system_two_external_torques[..., 0] += kt * current_hinge - damping_torque


class RigidBodyRigidBody3DHingeContact(NoContact):
    """
    This class is for applying contact forces between two rigid bodies that is predefined.

    Examples
    --------
    How to define contact between two rigid bodies.

    >>> simulator.detect_contact_between(rigid_body, rigid_body).using(
    ...    RigidBodyRigidBody2DHingeContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    leaf_1 = np.array([0,0,1]),
    ...    leaf_2 = np.array([0,1,0]),
    ...    hinge_aixs = np.array([1,0,0]),
    ... )

    """

    def __init__(
        self,
        k: float,
        kt: float,
        nu: float,
        leaf_1: np.ndarray,
        leaf_2: np.ndarray,
        hinge_axis_1: np.ndarray,
        hinge_axis_2: np.ndarray,
    ):
        super(RigidBodyRigidBody3DHingeContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        kt : float
            Contact rotational constant.
        nu : float
            Contact damping constant.
        leaf_1 : np.array
            Direction of the leaf in the first rigid body
        leaf_2 : np.array
            Direction of the leaf in the second rigid body
        hinge_axis_1 : np.array
            Direction of the hinge axis in the first rigid body
        hinge_axis_2 : np.array
            Direction of the hinge axis in the second rigid body
        """
        self.k = k
        self.kt = kt
        self.nu = nu
        self.hinge_tol = 1e-4
        self.leaf_1 = leaf_1 / np.linalg.norm(leaf_1)
        self.leaf_2 = leaf_2 / np.linalg.norm(leaf_2)
        self.hinge_axis_1 = hinge_axis_1 / np.linalg.norm(hinge_axis_1)
        self.hinge_axis_2 = hinge_axis_2 / np.linalg.norm(hinge_axis_2)
        self.theta_min = np.arccos(np.dot(self.hinge_axis_1, self.leaf_1)) + np.arccos(
            np.dot(self.hinge_axis_2, self.leaf_2)
        )

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def apply_contact(
        self,
        system_one: SystemType,
        system_two: SystemType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between two rigid body objects.

        Parameters
        ----------
        system_one: SystemType
            Rigid body object.
        system_two: SystemType
            Rigid body object.

        """

        self.hinge_contact(
            system_one.director_collection,
            system_two.director_collection,
            system_one.external_torques,
            system_two.external_torques,
            self.theta_min,
            self.hinge_axis_1,
            self.hinge_axis_2,
            self.hinge_tol,
            system_one.omega_collection,
            system_two.omega_collection,
            self.nu,
            self.kt,
        )

        return

    @staticmethod
    @njit(cache=True)
    def hinge_contact(
        system_one_director_collection,
        system_two_director_collection,
        system_one_external_torques,
        system_two_external_torques,
        theta_min,
        hinge_axis_1,
        hinge_axis_2,
        hinge_tol,
        system_one_omega_collection,
        system_two_omega_collection,
        nu,
        kt,
    ):
        first_hinge_global_vector = (
            system_one_director_collection[..., 0] @ hinge_axis_1
        )
        second_hinge_global_vector = (
            system_two_director_collection[..., 0] @ hinge_axis_2
        )
        # print(np.degrees(np.arccos(np.dot(first_leaf_global_vector,second_leaf_global_vector))))
        hinge_angle = np.arccos(
            np.dot(first_hinge_global_vector, second_hinge_global_vector)
        )
        if hinge_angle < theta_min:
            # compute the restoring torque
            # system_one.external_forces[..., 0] += self.k*(self.leaf_1-first_leaf_global_vector)
            # system_two.external_forces[..., 0] += self.k*(self.leaf_2-second_leaf_global_vector)

            damping_torque = nu * (
                system_two_omega_collection[..., 0]
                - system_one_omega_collection[..., 0]
            )
            # The opposite torque will be applied on link one
            current_hinge = np.cross(
                first_hinge_global_vector, second_hinge_global_vector
            )
            current_hinge /= np.linalg.norm(current_hinge)
            system_one_external_torques[..., 0] -= kt * current_hinge + damping_torque
            system_two_external_torques[..., 0] += kt * current_hinge - damping_torque


class MeshRigidBodyMeshRigidBodyPlaneContact(NoContact):
    """
    This class is for applying contact forces between a plane within a mesh rigid body and a second mesh rigid body.

    Examples
    --------
    How to define contact between a plane within a mesh rigid body and a second mesh rigid body.

    >>> simulator.detect_contact_between(mesh_rigid_body, mesh_rigid_body).using(
    ...    MeshRigidBodyMeshRigidBodyPlaneContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    direction_to_plane_center = np.array([0,0,1]),
    ...    distance_to_plane_center = 1,
    ...    plane_normal_lagrangian = np.array([0,0,1]),
    ...    plane_width_direction = np.array([0,1,0]),
    ...    plane_width = 0.5,
    ...    plane_length_direction = np.array([1,0,0]),
    ...    plane_length = 1,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        direction_to_plane_center=np.array([0, 0, 1]),
        distance_to_plane_center: float = 1,
        plane_normal_lagrangian=np.array([0, 0, 1]),
        plane_width_direction=np.array([0, 1, 0]),
        plane_width: float = 0.5,
        plane_length_direction=np.array([1, 0, 0]),
        plane_length: float = 1,
        surface_tol: float = 1e-4,
        velocity_damping_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
        max_penetration_depth=np.inf,
    ):
        super(MeshRigidBodyMeshRigidBodyPlaneContact, self).__init__()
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
        self.direction_to_plane_center = direction_to_plane_center.reshape((3, 1))
        self.distance_to_plane_center = distance_to_plane_center
        self.plane_normal_lagrangian = plane_normal_lagrangian
        assert (
            np.dot(plane_normal_lagrangian, plane_width_direction) < 1e-6
        )  # needs to be on the plane
        self.plane_width_direction = plane_width_direction
        self.plane_width = plane_width
        assert (
            np.dot(plane_normal_lagrangian, plane_length_direction) < 1e-6
        )  # needs to be on the plane
        self.plane_length_direction = plane_length_direction
        self.plane_length = plane_length
        self.max_penetration_depth = max_penetration_depth

    @property
    def _allowed_system_one(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def apply_contact(
        self,
        system_one: SystemType,
        system_two: SystemType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between a rigid body and a rigid body.

        Parameters
        ----------
        system_one: SystemType
            Rigid body object.
        system_two: SystemType
            Rigid body object.

        """
        self.mesh_plane_contact(
            system_one.position_collection[..., 0].reshape((3, 1)),
            system_one.director_collection[..., 0],
            system_one.velocity_collection[..., 0].reshape((3, 1)),
            system_one.omega_collection[..., 0],
            system_one.external_forces,
            system_one.external_torques,
            system_two.position_collection[..., 0].reshape((3, 1)),
            system_two.director_collection[..., 0],
            system_two.velocity_collection[..., 0].reshape((3, 1)),
            system_two.omega_collection[..., 0],
            system_two.external_forces,
            system_two.external_torques,
            system_two.distance_to_vertices,
            system_two.direction_to_vertices,
            self.direction_to_plane_center,
            self.distance_to_plane_center,
            self.plane_width_direction,
            self.plane_width,
            self.plane_length_direction,
            self.plane_length,
            self.plane_normal_lagrangian,
            self.surface_tol,
            self.k,
            self.nu,
            self.velocity_damping_coefficient,
            self.friction_coefficient,
            self.max_penetration_depth,
        )

    @staticmethod
    @njit(cache=True)
    def mesh_plane_contact(
        system_one_position: NDArray[np.float64],
        system_one_director: NDArray[np.float64],
        system_one_velocity: NDArray[np.float64],
        system_one_omega: NDArray[np.float64],
        system_one_external_forces: NDArray[np.float64],
        system_one_external_torques: NDArray[np.float64],
        system_two_position: NDArray[np.float64],
        system_two_director: NDArray[np.float64],
        system_two_velocity: NDArray[np.float64],
        system_two_omega: NDArray[np.float64],
        system_two_external_forces: NDArray[np.float64],
        system_two_external_torques: NDArray[np.float64],
        system_two_distance_to_vertices: NDArray[np.float64],
        system_two_direction_to_vertices: NDArray[np.float64],
        direction_to_plane_center: NDArray[np.float64],
        distance_to_plane_center: float,
        plane_width_direction: NDArray[np.float64],
        plane_width: float,
        plane_length_direction: NDArray[np.float64],
        plane_length: float,
        plane_normal_lagrangian: NDArray[np.float64],
        surface_tol: np.float64,
        k: np.float64,
        nu: np.float64,
        velocity_damping_coefficient: np.float64,
        friction_coefficient: np.float64,
        max_penetration_depth: np.float64,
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
            system_two_distance_to_vertices,
            system_two_director @ system_two_direction_to_vertices,
        )  # (N,)*(3,3)*(3,N)
        vertex_positions = system_two_position + vector_to_vertices
        plane_normal = system_one_director @ plane_normal_lagrangian
        vector_to_plane_origin = (
            distance_to_plane_center * system_one_director @ direction_to_plane_center
        )
        plane_origin = system_one_position + vector_to_plane_origin
        vertices_to_origin = vertex_positions - plane_origin
        distance_from_plane = _batch_product_i_ik_to_k(plane_normal, vertices_to_origin)
        plane_penetration = np.minimum(distance_from_plane, 0.0)

        elastic_force = -k * _batch_product_i_k_to_ik(plane_normal, plane_penetration)

        # Damping force response due to velocity towards the plane
        vertex_velocity = system_two_velocity + _batch_vec_oneD_vec_cross(
            vector_to_vertices, system_two_omega
        )  # (3,) + (3,) (3,N) v_com + omegaxr
        plane_velocity = system_one_velocity + np.cross(
            vector_to_plane_origin.reshape((3,)), system_one_omega
        ).reshape((3, 1))
        interpenetration_velocity = vertex_velocity - plane_velocity
        normal_interpenetration_velocity = _batch_product_i_ik_to_k(
            plane_normal, interpenetration_velocity
        )
        damping_force = -nu * _batch_product_i_k_to_ik(
            plane_normal, normal_interpenetration_velocity
        )

        # Compute total plane response force
        plane_response_force_total = elastic_force + damping_force

        # Compute friction
        slip_interpenetration_velocity = (
            interpenetration_velocity - normal_interpenetration_velocity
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

        plane_response_force_total += friction_force

        # Check if the vertices are in contact with plane.
        no_contact_point_idx = np.where((distance_from_plane) > surface_tol)[0]
        # If vertex does not have any contact with plane, plane cannot apply response
        # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
        plane_response_force_total[..., no_contact_point_idx] = 0.0

        vertex_positions_projected_on_plane = (
            vertices_to_origin
            - _batch_product_i_k_to_ik(plane_normal, distance_from_plane)
        )
        distances_in_width_direction = np.abs(
            _batch_product_i_ik_to_k(
                system_one_director @ plane_width_direction,
                vertex_positions_projected_on_plane,
            )
        )
        distances_in_length_direction = np.abs(
            _batch_product_i_ik_to_k(
                system_one_director @ plane_length_direction,
                vertex_positions_projected_on_plane,
            )
        )
        no_intersection_in_width_direction_idx = np.where(
            ((distances_in_width_direction) > plane_width)
        )[0]
        no_intersection_in_length_direction_idx = np.where(
            ((distances_in_length_direction) > plane_length)
        )[0]

        # If vertex does not have intersect plane, plane cannot apply response
        plane_response_force_total[..., no_intersection_in_width_direction_idx] = 0.0
        plane_response_force_total[..., no_intersection_in_length_direction_idx] = 0.0

        # if objects penetrates past max penetration depth (usually means it is on the other side) set force to zero
        deep_penetration_idx = np.where(-plane_penetration > max_penetration_depth)[0]
        plane_response_force_total[..., deep_penetration_idx] = 0.0

        # Update the external forces
        forces_sum = np.sum(plane_response_force_total, axis=1)
        system_two_external_forces[..., 0] += forces_sum
        system_one_external_forces[..., 0] -= forces_sum
        system_two_external_torques[..., 0] -= system_two_director @ np.sum(
            _batch_cross(vector_to_vertices, plane_response_force_total), axis=1
        )
        system_one_external_torques[..., 0] += system_one_director @ np.sum(
            _batch_cross(
                vertex_positions - system_one_position, plane_response_force_total
            ),
            axis=1,
        )


class MeshRigidBodyCylindericalSurfaceContact(NoContact):
    """
    This class is for applying contact forces between a mesh rigid body whose surface is defined using cylinderical coordinates and a second mesh rigid body.

    Examples
    --------
    How to define contact between within a mesh rigid body whose surface is defined using cylinderical coordinates and a second mesh rigid body.

    >>> simulator.detect_contact_between(mesh_rigid_body, mesh_rigid_body).using(
    ...    MeshRigidBodyCylindericalSurfaceContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    z_axis_lagrangian = np.array([0,0,1]),
    ...    x_axis_lagrangian = np.array([1,0,0]),
    ...    length = 3.0,
    ...    radius_function = lambda z,theta: 1,
    ...    normal_function = lambda z,theta: np.cos(theta),np.sin(theta),np.zeros_like(theta),
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        radius_function: callable,
        normal_function: callable,
        z_axis_lagrangian=np.array([0, 0, 1]),
        x_axis_lagrangian=np.array([1, 0, 0]),
        length: float = 1,
        surface_tol: float = 1e-4,
        velocity_damping_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
    ):
        super(MeshRigidBodyCylindericalSurfaceContact, self).__init__()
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
        self.radius_function = radius_function
        self.normal_function = normal_function
        self.friction_coefficient = friction_coefficient
        self.x_axis_lagrangian = x_axis_lagrangian
        self.z_axis_lagrangian = z_axis_lagrangian
        self.y_axis_lagrangian = np.cross(
            self.z_axis_lagrangian, self.x_axis_lagrangian
        )
        self.length = length
        assert (
            np.dot(self.x_axis_lagrangian, self.z_axis_lagrangian) < 1e-6
        )  # needs to be orthogonal

    @property
    def _allowed_system_one(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [RigidBodyBase]

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def apply_contact(
        self,
        system_one: SystemType,
        system_two: SystemType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between a rigid body and a rigid body.

        Parameters
        ----------
        system_one: SystemType
            Rigid body object.
        system_two: SystemType
            Rigid body object.

        """
        self.mesh_cylinderical_surface_contact(
            system_one.position_collection[..., 0].reshape((3, 1)),
            system_one.director_collection[..., 0],
            system_one.velocity_collection[..., 0].reshape((3, 1)),
            system_one.omega_collection[..., 0],
            system_one.external_forces,
            system_one.external_torques,
            system_two.position_collection[..., 0].reshape((3, 1)),
            system_two.director_collection[..., 0],
            system_two.velocity_collection[..., 0].reshape((3, 1)),
            system_two.omega_collection[..., 0],
            system_two.external_forces,
            system_two.external_torques,
            system_two.distance_to_vertices,
            system_two.direction_to_vertices,
            self.radius_function,
            self.normal_function,
            self.x_axis_lagrangian,
            self.y_axis_lagrangian,
            self.z_axis_lagrangian,
            self.length,
            self.surface_tol,
            self.k,
            self.nu,
            self.velocity_damping_coefficient,
            self.friction_coefficient,
        )

    @staticmethod
    @njit(cache=True)
    def mesh_cylinderical_surface_contact(
        system_one_position: NDArray[np.float64],
        system_one_director: NDArray[np.float64],
        system_one_velocity: NDArray[np.float64],
        system_one_omega: NDArray[np.float64],
        system_one_external_forces: NDArray[np.float64],
        system_one_external_torques: NDArray[np.float64],
        system_two_position: NDArray[np.float64],
        system_two_director: NDArray[np.float64],
        system_two_velocity: NDArray[np.float64],
        system_two_omega: NDArray[np.float64],
        system_two_external_forces: NDArray[np.float64],
        system_two_external_torques: NDArray[np.float64],
        system_two_distance_to_vertices: NDArray[np.float64],
        system_two_direction_to_vertices: NDArray[np.float64],
        radius_function,
        normal_function,
        x_axis_lagrangian,
        y_axis_lagrangian,
        z_axis_lagrangian,
        length,
        surface_tol,
        k,
        nu,
        velocity_damping_coefficient,
        friction_coefficient,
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
        magnitude of the surface response
        """

        # Elastic force response due to penetration
        vector_to_vertices = _batch_product_k_ik_to_ik(
            system_two_distance_to_vertices,
            system_two_director @ system_two_direction_to_vertices,
        )  # (N,)*(3,3)*(3,N)
        vertex_positions = system_two_position + vector_to_vertices
        z_axis = system_one_director @ z_axis_lagrangian
        y_axis = system_one_director @ y_axis_lagrangian
        x_axis = system_one_director @ x_axis_lagrangian
        vertices_to_origin = vertex_positions - system_one_position
        z_values = _batch_product_i_ik_to_k(z_axis, vertices_to_origin)
        z_vector = _batch_product_i_k_to_ik(z_axis, z_values)
        radial_vector = vertices_to_origin - z_vector
        r_values = _batch_norm(radial_vector)
        theta_values = np.arctan2(
            _batch_product_i_ik_to_k(y_axis, radial_vector),
            _batch_product_i_ik_to_k(x_axis, radial_vector),
        )
        surface_r_values = radius_function(z_values, theta_values)
        radial_distance_to_surface = r_values - surface_r_values
        surface_penetration = np.minimum(
            0, radial_distance_to_surface
        )  # if the value is negative then the vertex r value is smaller
        normal_vector_x, normal_vector_y, normal_vector_z = normal_function(
            z_values, theta_values
        )
        normal_vector = (
            _batch_product_i_k_to_ik(x_axis, normal_vector_x)
            + _batch_product_i_k_to_ik(y_axis, normal_vector_y)
            + _batch_product_i_k_to_ik(z_axis, normal_vector_z)
        )
        normalized_radial_vector = radial_vector / r_values

        elastic_force = -k * surface_penetration * normal_vector

        # Damping force response due to velocity towards the surface
        vertex_velocity = system_two_velocity + _batch_vec_oneD_vec_cross(
            vector_to_vertices, system_two_omega
        )  # (3,) + (3,) (3,N) v_com + omegaxr
        surface_velocity = system_one_velocity + _batch_vec_oneD_vec_cross(
            z_vector + surface_r_values * normalized_radial_vector, system_one_omega
        )
        interpenetration_velocity = vertex_velocity - surface_velocity
        normal_interpenetration_velocity = (
            _batch_dot(normal_vector, interpenetration_velocity) * normal_vector
        )
        damping_force = -nu * normal_interpenetration_velocity

        # Compute total surface response force
        surface_response_force_total = elastic_force + damping_force

        # Compute friction
        slip_interpenetration_velocity = (
            interpenetration_velocity - normal_interpenetration_velocity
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
            surface_response_force_total
        )
        # Compare damping force in slip direction and kinetic friction and minimum is the friction force.
        friction_force = (
            -np.minimum(damping_force_in_slip_direction, coulombic_friction_force)
            * slip_interpenetration_velocity_unitized
        )

        surface_response_force_total += friction_force

        # Check if the vertices are in contact with surface.
        no_contact_point_idx = np.where((radial_distance_to_surface) > surface_tol)[0]
        # If vertex does not have any contact with surface, surface cannot apply response
        # force on the element. Thus lets set surface response force to 0.0 for the no contact points.
        surface_response_force_total[..., no_contact_point_idx] = 0.0

        no_intersection_in_z_direction_idx = np.where(
            (np.abs(z_values) > 0.5 * length)
        )[0]

        # If vertex does not have intersect surface, surface cannot apply response
        surface_response_force_total[..., no_intersection_in_z_direction_idx] = 0.0

        # Update the external forces
        forces_sum = np.sum(surface_response_force_total, axis=1)
        system_two_external_forces[..., 0] += forces_sum
        system_one_external_forces[..., 0] -= forces_sum
        system_two_external_torques[..., 0] -= system_two_director @ np.sum(
            _batch_cross(vector_to_vertices, surface_response_force_total), axis=1
        )
        system_one_external_torques[..., 0] += system_one_director @ np.sum(
            _batch_cross(
                vertex_positions - system_one_position, surface_response_force_total
            ),
            axis=1,
        )
