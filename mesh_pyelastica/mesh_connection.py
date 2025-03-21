__doc__ = """ Module containing joint classes to connect rods and mesh rigid bodies together. """
__all__ = ["MeshRigidBodyRodFreeJoint"]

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
        self.k = np.float64(k)
        self.nu = np.float64(nu)
        self.distance_to_point_from_center = distance_to_point_from_center
        self.direction_to_point_from_center = direction_to_point_from_center
        self.block_size = len(direction_to_point_from_center)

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

        for k, index_2 in enumerate(index_two):
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            system_two_omega_collection_skew = _skew_symmetrize(
                system_two.omega_collection
            )
            for i in range(3):
                current_point_position[i] += system_two.position_collection[
                    i, index_2
                ]  # com
                current_point_velocity[i] += system_two.velocity_collection[
                    i, index_2
                ]  # com
                for j in range(3):
                    current_point_position[i] += (
                        self.distance_to_point_from_center[k]
                        * system_two.director_collection[i, j, index_2]
                        * ((self.direction_to_point_from_center[k])[j])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity[i] += (
                        self.distance_to_point_from_center[k]
                        * system_two_omega_collection_skew[i, j, index_2]
                        * ((self.direction_to_point_from_center[k])[j])
                    )  # vp = vcom + d(wxN)

            end_distance_vector = (
                current_point_position
                - system_one.position_collection[..., index_one[k]]
            )
            elastic_force = self.k[k] * end_distance_vector

            relative_velocity = (
                current_point_velocity
                - system_one.velocity_collection[..., index_one[k]]
            )
            damping_force = self.nu[k] * relative_velocity

            total_force = elastic_force + damping_force
            system_one.external_forces[..., index_one[k]] += total_force
            system_two.external_forces[..., index_2] -= total_force
            system_two.external_torques[
                ..., index_2
            ] += self.distance_to_point_from_center[k] * np.cross(
                system_two.director_collection[..., index_2]
                @ self.direction_to_point_from_center[k],
                total_force,
            )  # rxF

        return
