from elastica import NoContact
from elastica.typing import RodType, AllowedContactType
from elastica.rigidbody import RigidBodyBase
from numba import njit
import numpy as np
from functools import partial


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
        kt:float,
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
        self.leaf_1 = leaf_1/np.linalg.norm(leaf_1)
        self.leaf_2 = leaf_2/np.linalg.norm(leaf_2)
        self.hinge_direction = np.cross(self.leaf_1,self.leaf_2)
        self.hinge_direction /=np.linalg.norm(self.hinge_direction)

    def _check_systems_validity(
        self,
        system_one: AllowedContactType,
        system_two: AllowedContactType,
    ) -> None:
        """
        This checks the contact order and type of a AllowedContactType object and an AllowedContactType object.
        For the RigidBodyRigidBody2DHingeContact class system_one should be a rigid body and system_two should be a rigid body.

        Parameters
        ----------
        system_one
            AllowedContactType
        system_two
            AllowedContactType
        """
        if not issubclass(system_one.__class__, RigidBodyBase) or not issubclass(
            system_two.__class__, RigidBodyBase
        ):
            raise TypeError(
                "Systems provided to the contact class have incorrect order/type. \n"
                " First system is {0} and second system is {1}. \n"
                " Both systems should be rigid bodies".format(
                    system_one.__class__, system_two.__class__
                )
            )

    def apply_contact(
        self, system_one: AllowedContactType, system_two: AllowedContactType
    ) -> None:
        """
        Apply contact forces and torques between two rigid body objects.

        Parameters
        ----------
        system_one: AllowedContactType
            Rigid body object.
        system_two: AllowedContactType
            Rigid body object.

        """
        first_leaf_global_vector = system_one.director_collection[..., 0]@self.leaf_1
        second_leaf_global_vector = system_two.director_collection[..., 0]@self.leaf_2
        # print(np.degrees(np.arccos(np.dot(first_leaf_global_vector,second_leaf_global_vector))))
        current_hinge = np.cross(first_leaf_global_vector,second_leaf_global_vector)
        if np.dot(current_hinge,self.hinge_direction)<self.hinge_tol:
            # compute the restoring torque
            # system_one.external_forces[..., 0] += self.k*(self.leaf_1-first_leaf_global_vector)
            # system_two.external_forces[..., 0] += self.k*(self.leaf_2-second_leaf_global_vector)

            damping_torque = self.nu*(system_two.omega_collection[..., 0]-system_one.omega_collection[..., 0])
            # The opposite torque will be applied on link one
            system_one.external_torques[..., 0] -= self.kt*current_hinge + damping_torque          
            system_two.external_torques[..., 0] += self.kt*current_hinge - damping_torque
        

        return