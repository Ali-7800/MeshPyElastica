from elastica.contact_forces import NoContact, common_check_systems_validity
from elastica.typing import RodType, SystemType, SurfaceType
from typing import Type
from elastica.surface import Plane
from numba import njit
import numpy as np
from mesh_pyelastica.mesh_rigid_body import MeshRigidBody
from numpy.typing import NDArray
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_product_k_ik_to_ik,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)
from elastica.contact_utils import (
    _elements_to_nodes_inplace,
    _node_to_element_position,
)


class RodMeshRigidBodyCircularHoleContact(NoContact):
    """
    This class is for applying contact forces between a rod and a circular hole inside of a mesh rigid body.

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodyCircularHoleContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    hole_direction = np.array([0,0,1]),
    ...    hole_center = np.array([0,0,1]),
    ...    hole_radius = 0.3,
    ...    hole_length = 0.5,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        hole_axis: np.ndarray,
        hole_center: np.ndarray,
        hole_radius: float,
        hole_length: float,
        surface_tol=1e-4,
    ):
        super(RodMeshRigidBodyCircularHoleContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        hole_axis: np.ndarray
            Direction of hole with respect to rigid body frame
        hole_center: np.ndarray
            center position of hole with respect to rigid body frame
        hole_radius: float
            hole radius
        hole_length:float
            hole length
        surface_tol : float
            Contact surface tolerace constant.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.hole_axis = hole_axis
        self.hole_center = hole_center.reshape(3, 1)
        self.hole_radius = hole_radius
        self.hole_length = hole_length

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
        self.apply_force_numba(
            system_one.position_collection,
            system_one.external_forces,
            system_one.radius,
            system_two.position_collection[:, 0].reshape(3, 1),
            system_two.director_collection[:, :, 0],
            system_two.external_forces,
            system_two.external_torques,
            self.hole_center,
            self.hole_axis,
            self.hole_length,
            self.hole_radius,
            self.surface_tol,
            self.k,
        )

    @staticmethod
    @njit(cache=True)
    def apply_force_numba(
        system_one_position_collection,
        system_one_external_forces,
        system_one_radius,
        system_two_position,
        system_two_director,
        system_two_external_forces,
        system_two_external_torques,
        hole_center,
        hole_axis,
        hole_length,
        hole_radius,
        surface_tol,
        k,
    ):

        # find elements inside hole
        element_position = _node_to_element_position(system_one_position_collection)
        elements_to_hole_center = element_position - (
            system_two_position + system_two_director @ hole_center
        )
        distance_in_axis_direction = _batch_product_i_ik_to_k(
            system_two_director @ hole_axis, elements_to_hole_center
        )
        elements_outside_hole_idx = np.where(
            np.abs(distance_in_axis_direction) > hole_length / 2
        )[0]
        elements_to_hole_center_in_radial_direction = (
            elements_to_hole_center
            - _batch_product_i_k_to_ik(
                system_two_director @ hole_axis, distance_in_axis_direction
            )
        )
        elements_penetration = (
            hole_radius
            - system_one_radius
            - _batch_norm(elements_to_hole_center_in_radial_direction)
        )
        no_penetration_idx = np.where(elements_penetration > surface_tol)[0]
        elastic_force = -k * elements_to_hole_center_in_radial_direction
        total_force = elastic_force
        total_force[
            ..., elements_outside_hole_idx
        ] = 0.0  # elements outside hole have no force applied on them
        total_force[
            ..., no_penetration_idx
        ] = 0.0  # elements not penetrating the hole have no force applied on them
        _elements_to_nodes_inplace(total_force, system_one_external_forces)
        system_two_external_forces[:, 0] += np.sum(-total_force, axis=1)
        response_torques = _batch_cross(
            element_position - system_two_position, total_force
        )
        response_torques_sum = np.sum(response_torques, axis=1)
        system_two_external_torques[:, 0] += system_two_director @ response_torques_sum


class RodMeshRigidBodyCircularPathHoleContact(NoContact):
    """
    This class is for applying contact forces between a rod and a circular hole inside of a mesh rigid body.

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodyCircularHoleContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    hole_radius = 0.3,
    ...    hole_path = np.array([[1,2,3]]),
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        hole_path: np.ndarray,
        hole_radius: float,
        surface_tol=1e-4,
        deep_penetration_tol=1e-2,
    ):
        super(RodMeshRigidBodyCircularPathHoleContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        hole_path: np.ndarray
            Discrete set of N points that define a path of circular cross section holes should be of shape (3,N)
        hole_radius: float
            hole radius
        surface_tol : float
            Contact surface tolerace constant.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.deep_penetration_tol = deep_penetration_tol
        self.hole_centers = _node_to_element_position(hole_path)
        self.hole_axes = hole_path[:, 1:] - hole_path[:, :-1]
        self.hole_lengths = _batch_norm(self.hole_axes)
        self.hole_axes /= self.hole_lengths
        self.hole_radius = hole_radius
        self.n_cylinders = self.hole_centers.shape[1]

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
        self.apply_force_numba(
            system_one.position_collection,
            system_one.external_forces,
            system_one.radius,
            system_two.position_collection[:, 0].reshape(3, 1),
            system_two.director_collection[:, :, 0],
            system_two.external_forces,
            system_two.external_torques,
            self.hole_centers,
            self.hole_axes,
            self.hole_lengths,
            self.hole_radius,
            self.surface_tol,
            self.deep_penetration_tol,
            self.k,
            self.n_cylinders,
        )

    @staticmethod
    @njit(cache=True)
    def apply_force_numba(
        system_one_position_collection,
        system_one_external_forces,
        system_one_radius,
        system_two_position,
        system_two_director,
        system_two_external_forces,
        system_two_external_torques,
        hole_centers,
        hole_axes,
        hole_lengths,
        hole_radius,
        surface_tol,
        deep_penetration_tol,
        k,
        n_cylinders,
    ):

        # find elements inside hole
        for i in range(n_cylinders):
            hole_center = hole_centers[:, i : i + 1]
            hole_axis = hole_axes[:, i]
            hole_length = hole_lengths[i]
            element_position = _node_to_element_position(system_one_position_collection)
            elements_to_hole_center = element_position - (
                system_two_position + system_two_director @ hole_center
            )
            distance_in_axis_direction = _batch_product_i_ik_to_k(
                system_two_director @ hole_axis, elements_to_hole_center
            )
            elements_outside_hole_idx = np.where(
                np.abs(distance_in_axis_direction) > hole_length / 2
            )[0]
            elements_to_hole_center_in_radial_direction = (
                elements_to_hole_center
                - _batch_product_i_k_to_ik(
                    system_two_director @ hole_axis, distance_in_axis_direction
                )
            )
            elements_penetration = (
                hole_radius
                - system_one_radius
                - _batch_norm(elements_to_hole_center_in_radial_direction)
            )
            no_penetration_idx = np.where(elements_penetration > surface_tol)[0]
            deep_penetration_idx = np.where(
                elements_penetration < -deep_penetration_tol
            )[0]
            elastic_force = -k * elements_to_hole_center_in_radial_direction
            total_force = elastic_force
            total_force[
                ..., elements_outside_hole_idx
            ] = 0.0  # elements outside hole have no force applied on them
            total_force[
                ..., no_penetration_idx
            ] = 0.0  # elements not penetrating the hole have no force applied on them
            total_force[
                ..., deep_penetration_idx
            ] = 0.0  # elements penetrating the hole very far away should have no force applied on them
            _elements_to_nodes_inplace(total_force, system_one_external_forces)
            system_two_external_forces[:, 0] += np.sum(-total_force, axis=1)
            response_torques = _batch_cross(
                element_position - system_two_position, total_force
            )
            response_torques_sum = np.sum(response_torques, axis=1)
            system_two_external_torques[:, 0] += (
                system_two_director @ response_torques_sum
            )


class RodMeshRigidBodyQuadralateralHoleContact(NoContact):
    """
    This class is for applying contact forces between a rod and a quadralateral hole inside of a mesh rigid body.

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodyholeContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    hole_direction = np.array([0,0,1]),
    ...    hole_center = np.array([0,0,1]),
    ...    hole_radius = 0.3,
    ...    hole_length = 0.5,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        hole_axis: np.ndarray,
        hole_center: np.ndarray,
        direction_one: np.ndarray,
        length_one: float,
        direction_two: np.ndarray,
        length_two: float,
        hole_length: float,
        penetration_depth: float,
        surface_tol=1e-4,
    ):
        super(RodMeshRigidBodyQuadralateralHoleContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        hole_axis: np.ndarray
            Direction of hole with respect to rigid body frame
        hole_center: np.ndarray
            center position of hole with respect to rigid body frame
        direction_one: np.ndarray
            first direction
        length_one: float
            hole length in direction one
        direction_two: np.ndarray
            second direction
        length_two: float
            hole length in direction two
        hole_length:float
            hole length
        surface_tol : float
            Contact surface tolerace constant.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.hole_axis = hole_axis
        self.hole_center = hole_center.reshape(3, 1)
        self.direction_one = direction_one
        self.length_one = length_one
        self.direction_two = direction_two
        self.length_two = length_two
        self.hole_length = hole_length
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

        if np.dot(self.direction_one, self.hole_axis) > 1e-6:
            raise ValueError("Direction one is not normal to hole axis")

        if np.dot(self.direction_two, self.hole_axis) > 1e-6:
            raise ValueError("Direction two is not normal to hole axis")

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
        self.apply_force_numba(
            system_one.position_collection,
            system_one.external_forces,
            system_one.radius,
            system_two.position_collection[:, 0].reshape(3, 1),
            system_two.director_collection[:, :, 0],
            system_two.external_forces,
            system_two.external_torques,
            self.hole_center,
            self.hole_axis,
            self.hole_length,
            self.direction_one,
            self.length_one,
            self.direction_two,
            self.length_two,
            self.surface_tol,
            self.k,
            self.penetration_depth,
        )

    @staticmethod
    @njit(cache=True)
    def apply_force_numba(
        system_one_position_collection,
        system_one_external_forces,
        system_one_radius,
        system_two_position,
        system_two_director,
        system_two_external_forces,
        system_two_external_torques,
        hole_center,
        hole_axis,
        hole_length,
        direction_one,
        length_one,
        direction_two,
        length_two,
        surface_tol,
        k,
        penetration_depth,
    ):

        # find elements inside hole
        element_position = _node_to_element_position(system_one_position_collection)
        elements_to_hole_center = element_position - (
            system_two_position + system_two_director @ hole_center
        )
        distance_in_axis_direction = _batch_product_i_ik_to_k(
            system_two_director @ hole_axis, elements_to_hole_center
        )
        elements_outside_hole_idx = np.where(
            np.abs(distance_in_axis_direction) > hole_length / 2
        )[0]
        elements_to_hole_center_in_radial_direction = (
            elements_to_hole_center
            - _batch_product_i_k_to_ik(
                system_two_director @ hole_axis, distance_in_axis_direction
            )
        )
        elements_to_hole_center_in_direction_one = _batch_product_i_ik_to_k(
            system_two_director @ direction_one,
            elements_to_hole_center_in_radial_direction,
        )
        elements_penetration_direction_one = (
            length_one
            - system_one_radius
            - np.abs(elements_to_hole_center_in_direction_one)
        )
        direction_one_penetration_idx = np.where(
            (elements_penetration_direction_one < surface_tol)
            * (elements_penetration_direction_one > -penetration_depth)
        )[0]
        elements_to_hole_center_in_direction_two = _batch_product_i_ik_to_k(
            system_two_director @ direction_two,
            elements_to_hole_center_in_radial_direction,
        )
        elements_penetration_direction_two = (
            length_two
            - system_one_radius
            - np.abs(elements_to_hole_center_in_direction_two)
        )
        direction_two_penetration_idx = np.where(
            (elements_penetration_direction_two < surface_tol)
            * (elements_penetration_direction_two > -penetration_depth)
        )[0]

        elastic_force = np.zeros_like(element_position)
        elastic_force[:, direction_one_penetration_idx] += (
            k
            * _batch_product_i_k_to_ik(
                direction_one,
                elements_penetration_direction_one[direction_one_penetration_idx],
            )
            * np.sign(
                elements_to_hole_center_in_direction_one[direction_one_penetration_idx]
            )
        )
        elastic_force[:, direction_two_penetration_idx] += (
            k
            * _batch_product_i_k_to_ik(
                direction_two,
                elements_penetration_direction_two[direction_two_penetration_idx],
            )
            * np.sign(
                elements_to_hole_center_in_direction_two[direction_two_penetration_idx]
            )
        )

        total_force = elastic_force  # should add damping forcee
        total_force[
            ..., elements_outside_hole_idx
        ] = 0.0  # elements outside hole have no force applied on them
        _elements_to_nodes_inplace(total_force, system_one_external_forces)
        system_two_external_forces[:, 0] += np.sum(-total_force, axis=1)
        response_torques = _batch_cross(
            element_position - system_two_position, total_force
        )
        response_torques_sum = np.sum(response_torques, axis=1)
        system_two_external_torques[:, 0] += system_two_director @ response_torques_sum
