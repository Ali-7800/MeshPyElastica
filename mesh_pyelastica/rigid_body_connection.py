__doc__ = (
    """ Module containing joint classes to connect rods and rigid bodies together. """
)
__all__ = [
    "RodRigidBodyFreeJoint",
    "RodRigidBodyHingeJoint",
    "RodRigidBodyFixedJoint",
    "RigidBodyRigidBodyFreeJoint",
    "RigidBodyRigidBodyHingeJoint",
    "RigidBodyRigidBodyFixedJoint",
]

from elastica.joint import FreeJoint, HingeJoint, FixedJoint
import numpy as np
from numba import njit


class RodRigidBodyFreeJoint(FreeJoint):
    """
    This class creates a free joint between a rod and a rigid body at a point offset from
    the center of mass of the rigid body. This joints constrains the relative movement between
    one rod node and a point fixed with respect to the rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    vector_to_point_from_CoM : numpy array (3,)
        vector to joint point with respect to rigid body center of mass in body frame.

    """

    def __init__(
        self,
        k,
        nu,
        vector_to_point_from_CoM,
    ):
        """

        Parameters
        ----------
        k: float
            Stiffness coefficient of the joint.
        nu: float
            Damping coefficient of the joint.
        vector_to_point_from_CoM : numpy array (3,)
            Vector to joint point with respect to rigid body center of mass in body frame.


        """
        self.k = k
        self.nu = nu
        self.vector_to_point_from_CoM = vector_to_point_from_CoM

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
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
        self.rod_rigid_body_spring_damper(
            system_one.position_collection[..., index_one],
            system_two.position_collection[..., index_two],
            system_one.velocity_collection[..., index_one],
            system_two.velocity_collection[..., index_two],
            system_two.director_collection[..., index_two],
            system_two.omega_collection[..., index_two],
            system_one.external_forces,
            system_two.external_forces,
            system_two.external_torques,
            self.vector_to_point_from_CoM,
            self.k,
            self.nu,
            index_one,
            index_two,
        )

    @staticmethod
    @njit(cache=True)
    def rod_rigid_body_spring_damper(
        system_one_position,
        system_two_position,
        system_one_velocity,
        system_two_velocity,
        system_two_director,
        system_two_omega,
        system_one_external_forces,
        system_two_external_forces,
        system_two_external_torques,
        vector_to_point_from_CoM,
        k,
        nu,
        index_one,
        index_two,
    ):
        vector_to_point_world = system_two_director.T @ vector_to_point_from_CoM
        system_two_point_position_world = system_two_position + vector_to_point_world
        system_two_point_velocity_world = system_two_velocity + np.cross(
            system_two_director.T @ system_two_omega, vector_to_point_world
        )  # v_point = v_com + omega x r_point
        end_distance_vector = system_two_point_position_world - system_one_position
        elastic_force = k * end_distance_vector
        relative_velocity = system_two_point_velocity_world - system_one_velocity
        damping_force = nu * relative_velocity
        total_force = elastic_force + damping_force
        system_one_external_forces[..., index_one] += total_force
        system_two_external_forces[..., index_two] -= total_force
        system_two_external_torques[..., index_two] += system_two_director @ np.cross(
            vector_to_point_world, -total_force
        )  # rxF


class RodRigidBodyHingeJoint(RodRigidBodyFreeJoint, HingeJoint):
    """
    Parameters
        ----------
        k: float
            Stiffness coefficient of the joint.
        nu: float
            Damping coefficient of the joint.
        vector_to_point_from_CoM : numpy array (3,)
            Vector to joint point with respect to rigid body center of mass in body frame.
        kt: float
            Rotational stiffness coefficient of the joint.
        normal_direction: numpy.ndarray
            2D (dim, 1) array containing data with 'float' type. Constraint rotation direction.
    """

    def __init__(
        self,
        k,
        nu,
        vector_to_point_from_CoM,
        kt,
        normal_direction,
    ):
        """
        Parameters
            ----------
            k: float
                Stiffness coefficient of the joint.
            nu: float
                Damping coefficient of the joint.
            vector_to_point_from_CoM : numpy array (3,)
                Vector to joint point with respect to rigid body center of mass in body frame.
            kt: float
                Rotational stiffness coefficient of the joint.
            normal_direction: numpy.ndarray
                2D (dim, 1) array containing data with 'float' type. Constraint rotation direction.
        """
        super().__init__(k, nu, vector_to_point_from_CoM)
        self.normal_direction = normal_direction / np.linalg.norm(normal_direction)
        # additional in-plane constraint through restoring torque
        # stiffness of the restoring constraint -- tuned empirically
        self.kt = kt

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        return RodRigidBodyFreeJoint.apply_forces(
            self, system_one, index_one, system_two, index_two, time
        )

    def apply_torques(self, system_one, index_one, system_two, index_two, time) -> None:
        return HingeJoint.apply_torques(
            self, system_one, index_one, system_two, index_two, time
        )


class RodRigidBodyFixedJoint(RodRigidBodyFreeJoint, FixedJoint):
    """
    Parameters
        ----------
        k: float
            Stiffness coefficient of the joint.
        nu: float
            Damping coefficient of the joint.
        vector_to_point_from_CoM : numpy array (3,)
            Vector to joint point with respect to rigid body center of mass in body frame.
        kt: float
            Rotational stiffness coefficient of the joint.
        nut: float
                Rotational damping coefficient of the joint.
        rest_rotation_matrix: np.array
            2D (3,3) array containing data with 'float' type.
            Rest 3x3 rotation matrix from system one to system two at the connected elements.
            Instead of aligning the directors of both systems directly, a desired rest rotational matrix labeled C_12*
            is enforced.
    """

    def __init__(
        self,
        k,
        nu,
        vector_to_point_from_CoM,
        kt,
        nut=0,
        rest_rotation_matrix=np.eye(3),
    ):
        """
        Parameters
            ----------
            k: float
                Stiffness coefficient of the joint.
            nu: float
                Damping coefficient of the joint.
            vector_to_point_from_CoM : numpy array (3,)
                Vector to joint point with respect to rigid body center of mass in body frame.
            kt: float
                Rotational stiffness coefficient of the joint.
            nut: float
                Rotational damping coefficient of the joint.
            rest_rotation_matrix: np.array
                2D (3,3) array containing data with 'float' type.
                Rest 3x3 rotation matrix from system one to system two at the connected elements.
                Instead of aligning the directors of both systems directly, a desired rest rotational matrix labeled C_12*
                is enforced.
        """
        super().__init__(k, nu, vector_to_point_from_CoM)
        FixedJoint.__init__(
            self,
            k,
            nu,
            kt,
            nut,
            rest_rotation_matrix,
        )

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        return RodRigidBodyFreeJoint.apply_forces(
            self, system_one, index_one, system_two, index_two, time
        )

    def apply_torques(self, system_one, index_one, system_two, index_two, time) -> None:
        return FixedJoint.apply_torques(
            self, system_one, index_one, system_two, index_two, time
        )


class RigidBodyRigidBodyFreeJoint(FreeJoint):
    """
    This class creates a free joint between two rigid bodies at a point offset from
    the center of mass of each of the rigid bodies. This joints constrains the relative movement between
    one point fixed with respect to each rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    vector_to_point_from_system_one_CoM : numpy array (3,)
        Vector to joint point with respect to the first rigid body's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to joint point with respect to the second rigid body's center of mass in body frame.
    force_limit:
        Joint force limit before it breaks, default value is np.inf (unbreakable joint)

    """

    def __init__(
        self,
        k,
        nu,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        force_limit=np.inf,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to joint point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to joint point with respect to the second rigid body's center of mass in body frame.
        force_limit:
            Joint force limit before it breaks, default value is np.inf (unbreakable joint)


        """
        self.k = k
        self.nu = nu
        self.vector_to_point_from_system_one_CoM = vector_to_point_from_system_one_CoM
        self.vector_to_point_from_system_two_CoM = vector_to_point_from_system_two_CoM
        self.force_limit = force_limit
        self.unbroken = True

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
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
        if self.unbroken:
            force_mag = self.rod_rigid_body_spring_damper(
                system_one.position_collection[..., index_one],
                system_two.position_collection[..., index_two],
                system_one.velocity_collection[..., index_one],
                system_two.velocity_collection[..., index_two],
                system_one.director_collection[..., index_one],
                system_two.director_collection[..., index_two],
                system_one.omega_collection[..., index_one],
                system_two.omega_collection[..., index_two],
                system_one.external_forces,
                system_two.external_forces,
                system_one.external_torques,
                system_two.external_torques,
                self.vector_to_point_from_system_one_CoM,
                self.vector_to_point_from_system_two_CoM,
                self.k,
                self.nu,
                index_one,
                index_two,
            )
            if force_mag > self.force_limit:
                self.unbroken = False

    @staticmethod
    @njit(cache=True)
    def rod_rigid_body_spring_damper(
        system_one_position,
        system_two_position,
        system_one_velocity,
        system_two_velocity,
        system_one_director,
        system_two_director,
        system_one_omega,
        system_two_omega,
        system_one_external_forces,
        system_two_external_forces,
        system_one_external_torques,
        system_two_external_torques,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        k,
        nu,
        index_one,
        index_two,
    ):
        vector_to_point_system_one_world = (
            system_one_director.T @ vector_to_point_from_system_one_CoM
        )
        vector_to_point_system_two_world = (
            system_two_director.T @ vector_to_point_from_system_two_CoM
        )
        system_one_point_position_world = (
            system_one_position + vector_to_point_system_one_world
        )
        system_two_point_position_world = (
            system_two_position + vector_to_point_system_two_world
        )
        system_one_point_velocity_world = system_one_velocity + np.cross(
            system_one_director.T @ system_one_omega, vector_to_point_system_one_world
        )  # v_point = v_com + omega x r_point
        system_two_point_velocity_world = system_two_velocity + np.cross(
            system_two_director.T @ system_two_omega, vector_to_point_system_two_world
        )  # v_point = v_com + omega x r_point
        end_distance_vector = (
            system_two_point_position_world - system_one_point_position_world
        )
        elastic_force = k * end_distance_vector
        relative_velocity = (
            system_two_point_velocity_world - system_one_point_velocity_world
        )
        damping_force = nu * relative_velocity
        total_force = elastic_force + damping_force
        system_one_external_forces[..., index_one] += total_force
        system_two_external_forces[..., index_two] -= total_force
        system_one_external_torques[..., index_one] += system_one_director @ np.cross(
            vector_to_point_system_one_world, total_force
        )  # rxF
        system_two_external_torques[..., index_two] += system_two_director @ np.cross(
            vector_to_point_system_two_world, -total_force
        )  # rxF
        return np.linalg.norm(total_force)


class RigidBodyRigidBodyHingeJoint(RigidBodyRigidBodyFreeJoint, HingeJoint):
    """
    This class creates a hinge joint between a two rigid bodies at a point offset from
    the center of mass of each of the rigid bodies. This joints constrains the relative movement between
    one point fixed with respect to each rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    kt: float
        Rotational stiffness coefficient of the joint.
    normal_direction: numpy.ndarray
        2D (dim, 1) array containing data with 'float' type. Constraint rotation direction.
    vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to joint point with respect to the first rigid body's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to joint point with respect to the second rigid body's center of mass in body frame.
    force_limit:
        Joint force limit before it breaks, default value is np.inf (unbreakable joint)
    """

    def __init__(
        self,
        k,
        nu,
        kt,
        normal_direction,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        force_limit=np.inf,
    ):
        """

        Parameters
        ----------
        k: float
        Stiffness coefficient of the joint.
        nu: float
            Damping coefficient of the joint.
        kt: float
            Rotational stiffness coefficient of the joint.
        normal_direction: numpy.ndarray
            2D (dim, 1) array containing data with 'float' type. Constraint rotation direction.
        vector_to_point_from_system_one_CoM : numpy array (3,)
                Vector to joint point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to joint point with respect to the second rigid body's center of mass in body frame.
        force_limit:
            Joint force limit before it breaks, default value is np.inf (unbreakable joint)


        """
        super().__init__(
            k,
            nu,
            vector_to_point_from_system_one_CoM,
            vector_to_point_from_system_two_CoM,
            force_limit,
        )
        self.normal_direction = normal_direction / np.linalg.norm(normal_direction)
        # additional in-plane constraint through restoring torque
        # stiffness of the restoring constraint -- tuned empirically
        self.kt = kt

    # Apply force is same as free joint
    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        RigidBodyRigidBodyFreeJoint.apply_forces(
            self, system_one, index_one, system_two, index_two, time
        )

    def apply_torques(self, system_one, index_one, system_two, index_two, time):
        # apply_forces decides whether the joint is broken
        if self.unbroken:
            HingeJoint.apply_torques(
                self, system_one, index_one, system_two, index_two, time
            )


class RigidBodyRigidBodyFixedJoint(RigidBodyRigidBodyFreeJoint, FixedJoint):
    """
    This class creates a fixed joint between two rigid bodies at a point offset from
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
    kt: float
            Rotational stiffness coefficient of the joint.
    nut: float
            Rotational damping coefficient of the joint.
    rest_rotation_matrix: np.array
        2D (3,3) array containing data with 'float' type.
        Rest 3x3 rotation matrix from system one to system two at the connected elements.
        Instead of aligning the directors of both systems directly, a desired rest rotational matrix labeled C_12*
        is enforced.

    """

    def __init__(
        self,
        k,
        nu,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        kt,
        nut=0.0,
        force_limit=np.inf,
        rest_rotation_matrix=None,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to joint point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to joint point with respect to the second rigid body's center of mass in body frame.
        kt: float
            Rotational stiffness coefficient of the joint.
        nut: float
                Rotational damping coefficient of the joint.
        force_limit:
            Joint force limit before it breaks, default value is np.inf (unbreakable joint)
        rest_rotation_matrix: np.array
            2D (3,3) array containing data with 'float' type.
            Rest 3x3 rotation matrix from system one to system two at the connected elements.
            Instead of aligning the directors of both systems directly, a desired rest rotational matrix labeled C_12*
            is enforced.


        """
        RigidBodyRigidBodyFreeJoint.__init__(
            self,
            k,
            nu,
            vector_to_point_from_system_one_CoM,
            vector_to_point_from_system_two_CoM,
            force_limit,
        )
        FixedJoint.__init__(
            self,
            k,
            nu,
            kt,
            nut,
            rest_rotation_matrix,
        )

    # Apply force is same as free joint
    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        return RigidBodyRigidBodyFreeJoint.apply_forces(
            self, system_one, index_one, system_two, index_two, time
        )

    def apply_torques(self, system_one, index_one, system_two, index_two, time):
        return FixedJoint.apply_torques(
            self, system_one, index_one, system_two, index_two, time
        )
