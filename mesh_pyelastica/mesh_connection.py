__doc__ = """ Module containing joint classes to connect rods and mesh rigid bodies together. """
__all__ = ["RodMeshRigidBodyFreeJoint"]

from elastica.typing import SystemType
from elastica._rotations import _skew_symmetrize
from elastica import FreeJoint
import numpy as np


class RodMeshRigidBodyFreeJoint(FreeJoint):
    """
    This class creates a free joint between a rod and a mesh rigid body at a point offset from
    the center of mass of the rigid body. This joints constrains the relative movement between
    one rod node and a point fixed with respect to the rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    distance_to_point_from_center : float
        distance from joint point to rigid body center.
    direction_to_point_from_center : numpy array (3,)
        direction of joint point with respect to rigid body center.

    """

    def __init__(
        self,
        k,
        nu,
        distance_to_point_from_center,
        direction_to_point_from_center,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        distance_to_point_from_center : float
            distance of joint point to rigid body center.
        direction_to_point_from_center : numpy array (3,)
            direction of joint point with respect to rigid body center.


        """
        self.k = np.array(k)
        self.nu = np.array(nu)
        self.distance_to_point_from_center = distance_to_point_from_center
        self.direction_to_point_from_center = direction_to_point_from_center
        try:
            self.block_size = len(self.k)
        except TypeError:
            self.block_size = 1
            self.distance_to_point_from_center = [self.distance_to_point_from_center]
            self.direction_to_point_from_center = [self.direction_to_point_from_center]
            self.k = [self.k]
            self.nu = [self.nu]

    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two
    ):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system_one : object
            Rod
        index_one : int
            Index of first rod for joint.
        system_two : object
            Mesh rigid-body object

        Returns
        -------

        """
        try:
            iter(index_two)
        except TypeError:
            index_one = [index_one]
            index_two = [index_two]

        for c, index_2 in enumerate(index_two):
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            system_two_omega_collection_skew = _skew_symmetrize(
                system_two.omega_collection
            )
            for a in range(3):
                current_point_position[a] += system_two.position_collection[
                    a, index_2
                ]  # com
                current_point_velocity[a] += system_two.velocity_collection[
                    a, index_2
                ]  # com
                for b in range(3):
                    current_point_position[a] += (
                        self.distance_to_point_from_center[c]
                        * system_two.director_collection[a, b, index_2]
                        * ((self.direction_to_point_from_center[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity[a] += (
                        self.distance_to_point_from_center[c]
                        * system_two_omega_collection_skew[a, b, index_2]
                        * ((self.direction_to_point_from_center[c])[b])
                    )  # vp = vcom + d(wxN)

            end_distance_vector = (
                current_point_position
                - system_one.position_collection[..., index_one[c]]
            )
            elastic_force = self.k[c] * end_distance_vector

            relative_velocity = (
                current_point_velocity
                - system_one.velocity_collection[..., index_one[c]]
            )
            damping_force = self.nu[c] * relative_velocity

            total_force = elastic_force + damping_force
            system_one.external_forces[..., index_one[c]] += total_force
            system_two.external_forces[..., index_2] -= total_force
            system_two.external_torques[
                ..., index_2
            ] += self.distance_to_point_from_center[c] * np.cross(
                system_two.director_collection[..., index_2]
                @ self.direction_to_point_from_center[c],
                total_force,
            )  # rxF

        return

class MeshRigidBodyMeshRigidBodyFreeJoint(FreeJoint):
    """
    This class creates a free joint between a mesh rigid body and a mesh rigid body at a point offset from
    the center of mass of each of the rigid bodies. This joints constrains the relative movement between
    one point fixed with respect to each rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    distance_to_point_from_center_1 : float
        distance from joint point to rigid body 1 center.
    direction_to_point_from_center_1 : numpy array (3,)
        direction of joint point with respect to rigid body 1 center.
    distance_to_point_from_center_2 : float
        distance from joint point to rigid body 2 center.
    direction_to_point_from_center_2 : numpy array (3,)
        direction of joint point with respect to rigid body 2 center.

    """

    def __init__(
        self,
        k,
        nu,
        distance_to_point_from_center_1,
        direction_to_point_from_center_1,
        distance_to_point_from_center_2,
        direction_to_point_from_center_2,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        distance_to_point_from_center_1 : float
            distance of joint point to rigid body center.
        direction_to_point_from_center_1 : numpy array (3,)
            direction of joint point with respect to rigid body center.
        distance_to_point_from_center_2 : float
            distance of joint point to rigid body center.
        direction_to_point_from_center_2 : numpy array (3,)
            direction of joint point with respect to rigid body center.


        """
        self.k = np.array(k)
        self.nu = np.array(nu)
        self.distance_to_point_from_center_1 = distance_to_point_from_center_1
        self.direction_to_point_from_center_1 = direction_to_point_from_center_1
        self.distance_to_point_from_center_2 = distance_to_point_from_center_2
        self.direction_to_point_from_center_2 = direction_to_point_from_center_2
        try:
            self.block_size = len(self.k)
        except TypeError:
            self.block_size = 1
            self.distance_to_point_from_center_1 = [self.distance_to_point_from_center_1]
            self.direction_to_point_from_center_1 = [self.direction_to_point_from_center_1]
            self.distance_to_point_from_center_2 = [self.distance_to_point_from_center_2]
            self.direction_to_point_from_center_2 = [self.direction_to_point_from_center_2]
            self.k = [self.k]
            self.nu = [self.nu]

    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two
    ):
        """
        Apply joint force to the connected objects.

        Parameters
        ----------
        system_one : object
            Mesh rigid-body object
        system_two : object
            Mesh rigid-body object

        Returns
        -------

        """
        try:
            iter(index_two)
        except TypeError:
            index_one = [index_one]
            index_two = [index_two]
            
        current_point_position_1 = np.zeros((3,))
        current_point_velocity_1 = np.zeros((3,))
        current_point_position_2 = np.zeros((3,))
        current_point_velocity_2 = np.zeros((3,))

        system_one_omega_collection_skew = _skew_symmetrize(
            system_one.omega_collection
        )
        system_two_omega_collection_skew = _skew_symmetrize(
            system_two.omega_collection
        )
        for c in range(len(index_two)):
            for a in range(3):
                current_point_position_1[a] += system_one.position_collection[
                    a, c
                ]  # com
                current_point_velocity_1[a] += system_one.velocity_collection[
                    a, c
                ]  # com
                current_point_position_2[a] += system_two.position_collection[
                    a, c
                ]  # com
                current_point_velocity_2[a] += system_two.velocity_collection[
                    a, c
                ]  # com
                for b in range(3):
                    current_point_position_1[a] += (
                        self.distance_to_point_from_center_1[c]
                        * system_one.director_collection[a, b, index_one[c]]
                        * ((self.direction_to_point_from_center_1[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity_1[a] += (
                        self.distance_to_point_from_center_1[c]
                        * system_one_omega_collection_skew[a, b, index_one[c]]
                        * ((self.direction_to_point_from_center_1[c])[b])
                    )  # vp = vcom + d(wxN)
                    current_point_position_2[a] += (
                        self.distance_to_point_from_center_2[c]
                        * system_two.director_collection[a, b, index_two[c]]
                        * ((self.direction_to_point_from_center_2[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity_2[a] += (
                        self.distance_to_point_from_center_2[c]
                        * system_two_omega_collection_skew[a, b, index_two[c]]
                        * ((self.direction_to_point_from_center_2[c])[b])
                    )  # vp = vcom + d(wxN)

            end_distance_vector = (
                current_point_position_2
                - current_point_position_1
            )
            elastic_force = self.k[c] * end_distance_vector

            relative_velocity = (
                current_point_velocity_2
                - current_point_velocity_1
            )
            damping_force = self.nu[c] * relative_velocity

            total_force = elastic_force + damping_force
            system_one.external_forces[..., index_one[c]] += total_force
            system_two.external_forces[..., index_two[c]] -= total_force
            system_one.external_torques[..., index_one[c]] -= self.distance_to_point_from_center_1[c] * np.cross(
                system_one.director_collection[..., index_one[c]]
                @ self.direction_to_point_from_center_1[c],
                total_force,
            )  # rxF
            system_two.external_torques[..., index_two[c]] += self.distance_to_point_from_center_2[c] * np.cross(
                system_two.director_collection[..., index_two[c]]
                @ self.direction_to_point_from_center_2[c],
                total_force,
            )  # rxF

        return
