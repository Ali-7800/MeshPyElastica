from elastica.contact_forces import NoContact
from elastica.typing import SystemType
from elastica.rigidbody.rigid_body import RigidBodyBase
from typing import Type
from numba import njit
import numpy as np
from mesh_pyelastica.general_rigid_body import GeneralRigidBody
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
        kt: float,
        nut: float,
        leaf_1: np.ndarray,
        leaf_2: np.ndarray,
    ):
        super(RigidBodyRigidBody2DHingeContact, self).__init__()
        """
        Parameters
        ----------
        kt : float
            Contact rotational constant.
        nut : float
            Contact damping constant.
        leaf_1 : np.array
            Direction of the leaf in the first rigid body
        leaf_2 : np.array
            Direction of the leaf in the second rigid body
        """
        self.kt = kt
        self.nut = nut
        self.hinge_tol = 1e-4
        self.leaf_1 = leaf_1 / np.linalg.norm(leaf_1)
        self.leaf_2 = leaf_2 / np.linalg.norm(leaf_2)
        self.hinge_direction = np.cross(self.leaf_1, self.leaf_2)
        self.hinge_direction /= np.linalg.norm(self.hinge_direction)

    @property
    def _allowed_system_one(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [RigidBodyBase]

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [RigidBodyBase]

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
            self.nut,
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
        nut,
        kt,
    ):
        first_leaf_global_vector = system_one_director_collection[..., 0].T @ leaf_1
        second_leaf_global_vector = system_two_director_collection[..., 0].T @ leaf_2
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
            damping_torque = nut * (
                system_two_director_collection[..., 0].T
                @ system_two_omega_collection[..., 0]
                - system_one_director_collection[..., 0].T
                @ system_one_omega_collection[..., 0]
            )
            total_torque = kt * current_hinge + damping_torque
            # The opposite torque will be applied on link one
            system_one_external_torques[..., 0] += (
                system_one_director_collection[..., 0].T @ total_torque
            )
            system_two_external_torques[..., 0] -= (
                system_two_director_collection[..., 0].T @ total_torque
            )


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
        return [RigidBodyBase]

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
            system_one_director_collection[..., 0].T @ hinge_axis_1
        )
        second_hinge_global_vector = (
            system_two_director_collection[..., 0].T @ hinge_axis_2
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
                system_two_director_collection[..., 0].T
                @ system_two_omega_collection[..., 0]
                - system_one_director_collection[..., 0].T
                @ system_one_omega_collection[..., 0]
            )
            # The opposite torque will be applied on link one
            current_hinge = np.cross(
                first_hinge_global_vector, second_hinge_global_vector
            )
            current_hinge /= np.linalg.norm(current_hinge)
            total_torque = kt * current_hinge + damping_torque
            system_one_external_torques[..., 0] -= (
                system_one_director_collection[..., 0].T @ total_torque
            )
            system_two_external_torques[..., 0] += (
                system_two_director_collection[..., 0].T @ total_torque
            )
