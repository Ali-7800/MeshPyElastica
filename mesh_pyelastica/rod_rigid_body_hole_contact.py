from elastica.contact_forces import NoContact, common_check_systems_validity
from elastica.typing import RodType, SystemType, SurfaceType
from typing import Type
from elastica.surface import Plane
from numba import njit
import numpy as np
from functools import partial
from mesh_pyelastica.mesh_rigid_body import MeshRigidBody
from numpy.typing import NDArray
from mesh_pyelastica.mesh_contact_utils import (
    rod_mesh_contact,
    _find_face_neighborhood,
    compute_grid_size,
)
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_product_k_ik_to_ik,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)
from elastica.contact_utils import (
    _node_to_element_velocity,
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

        # Check if the rod elements are in contact with plane.
        no_contact_point_idx = np.where((distance_from_plane) > surface_tol)[0]
        # If rod element does not have any contact with plane, plane cannot apply response
        # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
        plane_response_force_total[..., no_contact_point_idx] = 0.0

        # Update the external forces
        external_forces[..., 0] += np.sum(plane_response_force_total, axis=1)
        response_torques = _batch_cross(vector_to_vertices, plane_response_force_total)
        response_torques_sum = np.sum(response_torques, axis=1)
        external_torques[..., 0] -= response_torques_sum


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
        normal_component_of_vertex_velocity = _batch_product_i_ik_to_k(
            plane_normal, vertex_velocity - plane_velocity
        )
        damping_force = -nu * _batch_product_i_k_to_ik(
            plane_normal, normal_component_of_vertex_velocity
        )

        # Compute total plane response force
        plane_response_force_total = elastic_force + damping_force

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
        system_two_external_torques[..., 0] -= np.sum(
            _batch_cross(vector_to_vertices, plane_response_force_total), axis=1
        )
        system_one_external_torques[..., 0] += np.sum(
            _batch_cross(
                vertex_positions - system_one_position, plane_response_force_total
            ),
            axis=1,
        )
