__doc__ = """ Module containing forcing classes for rigid bodies."""
__all__ = ["RigidBodyPointSpring", "RigidBodyPointForce"]

from elastica import NoForces
import numpy as np
from numba import njit


class RigidBodyPointSpring(NoForces):
    """
    Parameters
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    vector_to_point_from_CoM : numpy array (3,)
        Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
    point_position : numpy array (3,)
        Position of the spring connection point with respect to the world frame.
    point_velocity : numpy array (3,)
        velocity of the spring connection point with respect to the world frame.
    """

    def __init__(
        self,
        k,
        nu,
        vector_to_point_from_CoM,
        point_position,
        point_velocity=np.zeros(3),
    ):
        """
        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        vector_to_point_from_CoM : numpy array (3,)
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
        point_position : numpy array (3,)
            Position of the spring connection point with respect to the world frame.
        point_velocity : numpy array (3,)
            velocity of the spring connection point with respect to the world frame.
        """
        self.k = k
        self.nu = nu
        self.vector_to_point_from_CoM = vector_to_point_from_CoM
        self.point_position = point_position
        self.point_velocity = point_velocity

    def apply_forces(self, system, time):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            rigid-body object
        Returns
        -------

        """

        self.point_rigid_body_spring_damper(
            system.position_collection[..., 0],
            system.velocity_collection[..., 0],
            system.director_collection[..., 0],
            system.omega_collection[..., 0],
            system.external_forces,
            system.external_torques,
            self.vector_to_point_from_CoM,
            self.point_position,
            self.point_velocity,
            self.k,
            self.nu,
        )

    @staticmethod
    @njit(cache=True)
    def point_rigid_body_spring_damper(
        position,
        velocity,
        director,
        omega,
        external_forces,
        external_torques,
        vector_to_point_from_CoM,
        point_position,
        point_velocity,
        k,
        nu,
    ):
        vector_to_point_world = director.T @ vector_to_point_from_CoM
        connection_point_position_world = position + vector_to_point_world
        connection_point_velocity_world = velocity + np.cross(
            director.T @ omega, vector_to_point_world
        )  # v_point = v_com + omega x r_point
        end_distance_vector = point_position - connection_point_position_world
        elastic_force = k * end_distance_vector
        relative_velocity = point_velocity - connection_point_velocity_world
        damping_force = nu * relative_velocity
        total_force = elastic_force + damping_force
        external_forces[..., 0] += total_force
        # rxF, in the body frame like all torques in PyElastica
        external_torques[..., 0] += director @ np.cross(
            vector_to_point_world, total_force
        )


class RigidBodyPointForce(NoForces):
    def __init__(
        self,
        vector_to_point_from_CoM,
        force,
        ramp_up_time,
        force_frame="world",
    ):
        """

        Parameters
        ----------
        vector_to_point_from_CoM : numpy array (3,)
            Vector to force application point on the rigid body with respect to rigid body center of mass in body frame.
        force : numpy array (3,)
            The point force with respect to the world frame
        ramp_up_time: float
            Time to reach maximum force
        force_frame: string
            Specifies which frame the force is being applied. Must be one of "world" or "body".


        """
        self.vector_to_point_from_CoM = vector_to_point_from_CoM
        self.force = force
        assert ramp_up_time > 0
        self.ramp_up_time = ramp_up_time
        assert (
            force_frame == "world" or force_frame == "body"
        ), 'force_frame must be one of "world" or "body"'
        self.force_frame = force_frame

    def apply_forces(self, system, time):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system : object
            rigid-body object
        Returns
        -------

        """
        if self.force_frame == "body":
            applied_force = system.director_collection[..., 0].T @ self.force
        else:
            applied_force = self.force

        self.rigid_body_point_force(
            system.director_collection[..., 0],
            system.external_forces,
            system.external_torques,
            self.vector_to_point_from_CoM,
            applied_force,
            time,
            self.ramp_up_time,
        )

    @staticmethod
    @njit(cache=True)
    def rigid_body_point_force(
        director,
        external_forces,
        external_torques,
        vector_to_point_from_CoM,
        force,
        time,
        ramp_up_time,
    ):
        vector_to_point_world = director.T @ vector_to_point_from_CoM
        current_force = min(time / ramp_up_time, 1) * force
        external_forces[..., 0] += current_force
        # rxF, in the body frame like all torques in PyElastica
        external_torques[..., 0] += director @ np.cross(
            vector_to_point_world, current_force
        )
