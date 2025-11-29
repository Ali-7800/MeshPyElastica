__doc__ = """ Module containing forcing class for mesh rigid bodies. """
__all__ = ["MeshRigidBodyPointSpring"]

from elastica._rotations import _skew_symmetrize
from elastica import NoForces
import numpy as np


class MeshRigidBodyPointSpring(NoForces):
    def __init__(
        self,
        k,
        nu,
        distance_to_point_from_center,
        direction_to_point_from_center,
        point,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        distance_to_point_from_center : float
            distance of point spring connection on the rigid body with respect to rigid body center.
        direction_to_point_from_center : numpy array (3,)
            direction of point spring connection on the rigid body with respect to rigid body center.
        point : numpy array (3,)
            position of the spring connection point with respect to the world frame



        """
        try:
            self.block_size = len(k)
        except TypeError:
            self.block_size = 1
        if self.block_size == 1:
            self.k = [k]
            self.nu = [nu]
            self.distance_to_point_from_center = [distance_to_point_from_center]
            self.direction_to_point_from_center = [direction_to_point_from_center]
            self.point = [point]
        else:
            self.k = k
            self.nu = nu
            self.distance_to_point_from_center = distance_to_point_from_center
            self.direction_to_point_from_center = direction_to_point_from_center
            self.point = point

    def apply_forces(self, system, time: np.float64 = 0.0):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            Mesh rigid-body object
        Returns
        -------

        """

        for block in range(self.block_size):
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            system_omega_collection_skew = _skew_symmetrize(system.omega_collection)
            for i in range(3):
                current_point_position[i] += system.position_collection[i, 0]
                current_point_velocity[i] += system.velocity_collection[i, 0]
                for j in range(3):
                    current_point_position[i] += (
                        self.distance_to_point_from_center[block]
                        * system.director_collection[i, j, 0]
                        * ((self.direction_to_point_from_center[block])[j])
                    )  # rp = rcom + dQN
                    current_point_velocity[i] += (
                        self.distance_to_point_from_center[block]
                        * system_omega_collection_skew[i, j, 0]
                        * ((self.direction_to_point_from_center[block])[j])
                    )  # vp = vcom + d(wxN)

            end_distance_vector = self.point[block] - current_point_position
            elastic_force = self.k[block] * end_distance_vector
            damping_force = self.nu[block] * current_point_velocity

            contact_force = elastic_force + damping_force
            system.external_forces[..., 0] += contact_force
            system.external_torques[..., 0] -= self.distance_to_point_from_center[
                block
            ] * np.cross(
                system.director_collection[..., 0]
                @ self.direction_to_point_from_center[block],
                contact_force,
            )


class MeshRigidBodyPointForce(NoForces):
    def __init__(
        self,
        distance_to_point_from_center,
        direction_to_point_from_center,
        force,
        ramp_up_time,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        distance_to_point_from_center : float
            distance of point spring connection on the rigid body with respect to rigid body center.
        direction_to_point_from_center : numpy array (3,)
            direction of point spring connection on the rigid body with respect to rigid body center.
        force : numpy array (3,)
            the point force with respect to the world frame
        ramp_up_time: float
            time to reach maximum force


        """
        try:
            self.block_size = force.shape[1]
        except IndexError:
            self.block_size = 1
        if self.block_size == 1:
            self.distance_to_point_from_center = [distance_to_point_from_center]
            self.direction_to_point_from_center = [direction_to_point_from_center]
            self.force = [force]
            self.ramp_up_time = [ramp_up_time]
        else:
            self.distance_to_point_from_center = distance_to_point_from_center
            self.direction_to_point_from_center = direction_to_point_from_center
            self.force = force
            self.ramp_up_time = ramp_up_time

    def apply_forces(self, system, time: np.float64 = 0.0):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            Mesh rigid-body object
        Returns
        -------

        """

        for block in range(self.block_size):
            factor = min(1, time / self.ramp_up_time[block])
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            system_omega_collection_skew = _skew_symmetrize(system.omega_collection)
            for i in range(3):
                current_point_position[i] += system.position_collection[i, 0]
                current_point_velocity[i] += system.velocity_collection[i, 0]
                for j in range(3):
                    current_point_position[i] += (
                        self.distance_to_point_from_center[block]
                        * system.director_collection[i, j, 0]
                        * ((self.direction_to_point_from_center[block])[j])
                    )  # rp = rcom + dQN
                    current_point_velocity[i] += (
                        self.distance_to_point_from_center[block]
                        * system_omega_collection_skew[i, j, 0]
                        * ((self.direction_to_point_from_center[block])[j])
                    )  # vp = vcom + d(wxN)
            system.external_forces[..., 0] += factor * self.force[block]
            system.external_torques[..., 0] -= self.distance_to_point_from_center[
                block
            ] * np.cross(
                system.director_collection[..., 0]
                @ self.direction_to_point_from_center[block],
                factor * self.force[block],
            )


class MeshRigidBodyRelativePointForce(NoForces):
    def __init__(
        self,
        distance_to_point_from_center,
        direction_to_point_from_center,
        force,
        ramp_up_time,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        distance_to_point_from_center : float
            distance of point spring connection on the rigid body with respect to rigid body center.
        direction_to_point_from_center : numpy array (3,)
            direction of point spring connection on the rigid body with respect to rigid body center.
        force : numpy array (3,)
            the point force with respect to the rigid body frame
        ramp_up_time: float
            time to reach maximum force


        """
        try:
            self.block_size = force.shape[1]
        except IndexError:
            self.block_size = 1
        if self.block_size == 1:
            self.distance_to_point_from_center = [distance_to_point_from_center]
            self.direction_to_point_from_center = [direction_to_point_from_center]
            self.force = [force]
            self.ramp_up_time = [ramp_up_time]
        else:
            self.distance_to_point_from_center = distance_to_point_from_center
            self.direction_to_point_from_center = direction_to_point_from_center
            self.force = force
            self.ramp_up_time = ramp_up_time

    def apply_forces(self, system, time: np.float64 = 0.0):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            Mesh rigid-body object
        Returns
        -------

        """

        for block in range(self.block_size):
            factor = min(1, time / self.ramp_up_time[block])
            moment_arm = (
                self.distance_to_point_from_center[block]
                * system.director_collection[..., 0]
                @ self.direction_to_point_from_center[block]
            )
            # current_point_position = system.position_collection[...,0] + moment_arm
            # current_point_velocity = system.velocity_collection[...,0] + np.cross(omeg)
            current_point_force = (
                factor * system.director_collection[..., 0] @ self.force[block]
            )
            # print(system.director_collection[..., 0]@(np.cross(moment_arm,current_point_force)))
            # system.external_forces[..., 0] += current_point_force
            system.external_torques[..., 0] += system.director_collection[..., 0] @ (
                np.cross(moment_arm, current_point_force)
            )
