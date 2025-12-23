from elastica.contact_forces import NoContact, common_check_systems_validity
from elastica.contact_utils import (
    _elements_to_nodes_inplace,
    _node_to_element_position,
    _node_to_element_velocity,
)
from elastica._linalg import (
    _batch_cross,
    _batch_product_i_k_to_ik,
    _batch_product_i_ik_to_k,
    _batch_product_k_ik_to_ik,
)
from elastica.typing import RodType, SystemType
from typing import Type
from numba import njit
import numpy as np
from mesh_pyelastica.mesh_rigid_body import MeshRigidBody
from mesh_pyelastica.mesh_contact_utils import (
    rod_mesh_contact,
    _find_face_neighborhood,
)
from numpy.typing import NDArray


class RodMeshRigidBodyContact(NoContact):
    """
    This class is for applying contact forces between a rod and a mesh rigid body.
    This will work best with meshes with low number of faces

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodyContact,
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
        penetration_depth=np.inf,
    ):
        super(RodMeshRigidBodyContact, self).__init__()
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
        self.penetration_depth = penetration_depth

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def apply_contact(
        self,
        system_one: RodType,
        system_two: SystemType,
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

        (
            self.position_idx_array,
            self.face_idx_array,
            self.element_position,
        ) = _find_face_neighborhood(
            system_two.face_centers, system_one.position_collection, 1
        )

        (
            plane_response_force_contacts_mag,
            no_penetration_idx,
            no_intersection_idx,
            normals_on_elements,
            element_position_contacts,
        ) = rod_mesh_contact(
            system_two.faces,
            system_two.face_normals,
            system_two.face_centers,
            self.element_position,
            system_one.director_collection,
            system_two.side_vectors,
            self.position_idx_array,
            self.face_idx_array,
            self.surface_tol,
            self.penetration_depth,
            self.k,
            self.nu,
            system_one.radius,
            system_one.mass,
            system_one.velocity_collection,
            system_one.external_forces,
        )
        response_forces = -normals_on_elements * plane_response_force_contacts_mag
        response_force_sum = np.sum(response_forces, axis=1)
        system_two.external_forces[..., 0] += response_force_sum
        # response_torques = _batch_cross(element_position_contacts-system_two.position_collection[..., 0].reshape(3,1),response_forces)
        # response_torques_sum = np.sum(response_torques,axis=1)
        # system_two.external_torques[..., 0] -= response_torques_sum


class RodMeshRigidBodySubsetContact(NoContact):
    """
    This class is for applying contact forces between a rod and a region of the mesh rigid body.
    This will work best with meshes with low number of faces

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodySubsetContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    subset_idx = [1,2,3],
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        subset_idx=list,
        surface_tol=1e-4,
        penetration_depth=np.inf,
    ):
        super(RodMeshRigidBodySubsetContact, self).__init__()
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
        self.subset_idx = subset_idx
        self.penetration_depth = penetration_depth

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: SystemType,
    ) -> None:
        """
        This checks the contact order and type of a rod object and an SystemType object.
        For the RodMeshRigidBodyContact class system_one should be a rod and system_two should be a rigid body.

        Parameters
        ----------
        system_one
            RodType
        system_two
            SystemType
        """

        common_check_systems_validity(system_one, self._allowed_system_one)
        common_check_systems_validity(system_two, self._allowed_system_two)

        # initialized these here to save time
        (
            self.position_idx_array,
            self.face_idx_array,
            self.element_position,
        ) = _find_face_neighborhood(
            system_two.face_centers[:, self.subset_idx],
            system_one.position_collection,
            1,
        )
        # for i in self.face_idx_array:
        #     print(i)

    def apply_contact(
        self,
        system_one: RodType,
        system_two: SystemType,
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

        (
            plane_response_force_contacts_mag,
            no_penetration_idx,
            no_intersection_idx,
            normals_on_elements,
            element_position_contacts,
        ) = rod_mesh_contact(
            system_two.faces[:, :, self.subset_idx],
            system_two.face_normals[:, self.subset_idx],
            system_two.face_centers[:, self.subset_idx],
            self.element_position,
            system_one.director_collection,
            system_two.side_vectors[:, :, self.subset_idx],
            self.position_idx_array,
            self.face_idx_array,
            self.surface_tol,
            self.penetration_depth,
            self.k,
            self.nu,
            system_one.radius,
            system_one.mass,
            system_one.velocity_collection,
            system_one.external_forces,
        )
        self.apply_force_on_rigid_body(
            normals_on_elements,
            plane_response_force_contacts_mag,
            system_two.external_forces,
            element_position_contacts,
            system_two.position_collection[:, 0].reshape(3, 1),
            system_two.external_torques,
            system_two.director_collection[:, :, 0],
        )

    @staticmethod
    @njit(cache=True)
    def apply_force_on_rigid_body(
        normals_on_elements,
        plane_response_force_contacts_mag,
        system_two_external_forces,
        element_position_contacts,
        system_two_position,
        system_two_external_torques,
        system_two_director_collection,
    ):
        response_forces = -_batch_product_k_ik_to_ik(
            plane_response_force_contacts_mag, normals_on_elements
        )
        response_force_sum = np.sum(response_forces, axis=1)
        system_two_external_forces[:, 0] += response_force_sum
        response_torques = _batch_cross(
            element_position_contacts - system_two_position, response_forces
        )
        response_torques_sum = np.sum(response_torques, axis=1)
        system_two_external_torques[:, 0] += (
            system_two_director_collection @ response_torques_sum
        )


class RodMeshRigidBodyPlaneContact(NoContact):
    """
    This class is for applying contact forces between a rod and a plane on a mesh rigid body.

    Examples
    --------
    How to define contact betweena a rod and a plane on a mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodyPlaneContact,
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
        super(RodMeshRigidBodyPlaneContact, self).__init__()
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
        assert abs(np.linalg.norm(plane_normal_lagrangian) - 1) < 1e-6
        assert abs(np.linalg.norm(direction_to_plane_center) - 1) < 1e-6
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
        Apply contact forces and torques between a rod and a rigid body.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: SystemType
            Rigid body object.

        """

        self.rod_mesh_rigid_body_plane_contact(
            system_one.position_collection,
            system_one.velocity_collection,
            system_one.radius,
            system_one.mass,
            system_one.external_forces,
            system_two.position_collection[..., 0].reshape((3, 1)),
            system_two.director_collection[..., 0],
            system_two.velocity_collection[..., 0].reshape((3, 1)),
            system_two.omega_collection[..., 0],
            system_two.external_forces,
            system_two.external_torques,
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
    def rod_mesh_rigid_body_plane_contact(
        rod_position_collection: NDArray[np.float64],
        rod_velocity_collection: NDArray[np.float64],
        rod_radius: NDArray[np.float64],
        rod_mass: NDArray[np.float64],
        rod_external_forces: NDArray[np.float64],
        rigid_body_position: NDArray[np.float64],
        rigid_body_director: NDArray[np.float64],
        rigid_body_velocity: NDArray[np.float64],
        rigid_body_omega: NDArray[np.float64],
        rigid_body_external_forces: NDArray[np.float64],
        rigid_body_external_torques: NDArray[np.float64],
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
        plane_normal = rigid_body_director @ plane_normal_lagrangian
        vector_to_plane_origin = (
            distance_to_plane_center * rigid_body_director @ direction_to_plane_center
        )
        plane_origin = rigid_body_position + vector_to_plane_origin
        # Elastic force response due to penetration
        element_position = _node_to_element_position(rod_position_collection)
        element_position_to_plane_center = element_position - plane_origin
        distance_from_plane = _batch_product_i_ik_to_k(
            plane_normal, element_position_to_plane_center
        )
        plane_penetration = np.minimum(distance_from_plane - rod_radius, 0.0)
        elastic_force = -k * _batch_product_i_k_to_ik(plane_normal, plane_penetration)

        # Damping force response due to velocity towards the plane
        element_velocity = _node_to_element_velocity(
            mass=rod_mass, node_velocity_collection=rod_velocity_collection
        )
        plane_velocity = rigid_body_velocity + np.cross(
            vector_to_plane_origin.reshape((3,)), rigid_body_omega
        ).reshape((3, 1))
        interpenetration_velocity = element_velocity - plane_velocity
        normal_interpenetration_velocity = _batch_product_i_ik_to_k(
            plane_normal, interpenetration_velocity
        )

        damping_force = -nu * _batch_product_i_k_to_ik(
            plane_normal, normal_interpenetration_velocity
        )

        # Compute total plane response force
        plane_response_force_total = elastic_force + damping_force

        # Check if the rod elements are in contact with plane.
        no_contact_point_idx = np.where(
            (distance_from_plane - rod_radius) > surface_tol
        )[0]
        # If rod element does not have any contact with plane, plane cannot apply response
        # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
        plane_response_force_total[..., no_contact_point_idx] = 0.0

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

        rod_element_positions_projected_on_plane = (
            element_position_to_plane_center
            - _batch_product_i_k_to_ik(plane_normal, distance_from_plane)
        )
        distances_in_width_direction = np.abs(
            _batch_product_i_ik_to_k(
                rigid_body_director @ plane_width_direction,
                rod_element_positions_projected_on_plane,
            )
        )
        distances_in_length_direction = np.abs(
            _batch_product_i_ik_to_k(
                rigid_body_director @ plane_length_direction,
                rod_element_positions_projected_on_plane,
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
        _elements_to_nodes_inplace(plane_response_force_total, rod_external_forces)
        rigid_body_external_forces[..., 0] -= np.sum(plane_response_force_total, axis=1)
        rigid_body_external_torques[..., 0] -= rigid_body_director @ np.sum(
            _batch_cross(
                rod_element_positions_projected_on_plane - rigid_body_position,
                plane_response_force_total,
            ),
            axis=1,
        )
