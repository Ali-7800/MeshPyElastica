__doc__ = """ Module containing joint classes to connect rods and mesh rigid bodies together. """
__all__ = ["RodMeshRigidBodyFreeJoint"]

from elastica.typing import SystemType
from elastica._rotations import _inv_rotate
from elastica import FreeJoint
import numpy as np
from numba import njit


@njit(cache=True)
def skew_symmetrize_1D(vec):
    return np.array(
        [[0.0, -vec[2], vec[1]], [vec[2], 0.0, -vec[0]], [-vec[1], vec[0], 0.0]]
    )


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
            self.distance_to_point_from_center = np.array(
                [self.distance_to_point_from_center]
            )
            self.direction_to_point_from_center = np.array(
                [self.direction_to_point_from_center]
            )
            self.k = np.array([self.k])
            self.nu = np.array([self.nu])

    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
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
        # try:
        #     iter(index_one)
        # except TypeError:
        index_one = np.array([index_one])
        index_two = np.array([index_two])

        # system_two_omega_collection_skew = _skew_symmetrize(
        #             system_two.omega_collection
        #         )
        system_two_omega_collection_skew = skew_symmetrize_1D(
            system_two.omega_collection[..., 0]
        )

        self.rod_rigid_body_spring_damper(
            system_one.position_collection,
            system_two.position_collection,
            system_one.velocity_collection,
            system_two.velocity_collection,
            system_two.director_collection,
            system_two_omega_collection_skew,
            system_one.external_forces,
            system_two.external_forces,
            system_two.external_torques,
            self.distance_to_point_from_center,
            self.direction_to_point_from_center,
            index_one,
            index_two,
            self.k,
            self.nu,
        )

        return

    @staticmethod
    @njit(cache=True)
    def rod_rigid_body_spring_damper(
        system_one_position_collection,
        system_two_position_collection,
        system_one_velocity_collection,
        system_two_velocity_collection,
        system_two_director_collection,
        system_two_omega_collection_skew,
        system_one_external_forces,
        system_two_external_forces,
        system_two_external_torques,
        distance_to_point_from_center,
        direction_to_point_from_center,
        index_one,
        index_two,
        k,
        nu,
    ):
        for c in range(len(index_two)):
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            Qd = np.zeros((3,))
            for a in range(3):
                current_point_position[a] += system_two_position_collection[
                    a, index_two[c]
                ]  # com
                current_point_velocity[a] += system_two_velocity_collection[
                    a, index_two[c]
                ]  # com
                for b in range(3):
                    current_point_position[a] += (
                        distance_to_point_from_center[c]
                        * system_two_director_collection[a, b, index_two[c]]
                        * ((direction_to_point_from_center[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity[a] += (
                        distance_to_point_from_center[c]
                        * system_two_omega_collection_skew[a, b]
                        * ((direction_to_point_from_center[c])[b])
                    )  # vp = vcom + d(wxN)
                    Qd[a] += (
                        system_two_director_collection[a, b, index_two[c]]
                        * direction_to_point_from_center[c, b]
                    )

            end_distance_vector = (
                current_point_position
                - system_one_position_collection[..., index_one[c]]
            )
            elastic_force = k[c] * end_distance_vector

            relative_velocity = (
                current_point_velocity
                - system_one_velocity_collection[..., index_one[c]]
            )
            damping_force = nu[c] * relative_velocity

            total_force = elastic_force + damping_force
            system_one_external_forces[..., index_one[c]] += total_force
            system_two_external_forces[..., index_two[c]] -= total_force
            system_two_external_torques[
                ..., index_two[c]
            ] += distance_to_point_from_center[c] * np.cross(
                Qd,
                total_force,
            )  # rxF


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
            self.distance_to_point_from_center_1 = np.array(
                [self.distance_to_point_from_center_1]
            )
            self.direction_to_point_from_center_1 = np.array(
                [self.direction_to_point_from_center_1]
            )
            self.distance_to_point_from_center_2 = np.array(
                [self.distance_to_point_from_center_2]
            )
            self.direction_to_point_from_center_2 = np.array(
                [self.direction_to_point_from_center_2]
            )
            self.k = np.array([self.k])
            self.nu = np.array([self.nu])

    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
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
        # try:
        #     iter(index_one)
        # except TypeError:
        index_one = np.array([index_one])
        index_two = np.array([index_two])

        # system_one_omega_collection_skew = _skew_symmetrize(
        #     system_one.omega_collection
        # )
        # system_two_omega_collection_skew = _skew_symmetrize(
        #     system_two.omega_collection
        # )
        system_one_omega_collection_skew = skew_symmetrize_1D(
            system_one.omega_collection[..., 0]
        )
        system_two_omega_collection_skew = skew_symmetrize_1D(
            system_two.omega_collection[..., 0]
        )

        self.rigid_body_rigid_body_spring_damper(
            system_one.position_collection,
            system_two.position_collection,
            system_one.velocity_collection,
            system_two.velocity_collection,
            system_one.external_forces,
            system_two.external_forces,
            system_one.external_torques,
            system_two.external_torques,
            system_one.director_collection,
            system_two.director_collection,
            system_one_omega_collection_skew,
            system_two_omega_collection_skew,
            self.distance_to_point_from_center_1,
            self.direction_to_point_from_center_1,
            self.distance_to_point_from_center_2,
            self.direction_to_point_from_center_2,
            index_one,
            index_two,
            self.k,
            self.nu,
        )

        return

    @staticmethod
    @njit(cache=True)
    def rigid_body_rigid_body_spring_damper(
        system_one_position_collection,
        system_two_position_collection,
        system_one_velocity_collection,
        system_two_velocity_collection,
        system_one_external_forces,
        system_two_external_forces,
        system_one_external_torques,
        system_two_external_torques,
        system_one_director_collection,
        system_two_director_collection,
        system_one_omega_collection_skew,
        system_two_omega_collection_skew,
        distance_to_point_from_center_1,
        direction_to_point_from_center_1,
        distance_to_point_from_center_2,
        direction_to_point_from_center_2,
        index_one,
        index_two,
        k,
        nu,
    ):

        for c in range(len(index_two)):
            current_point_position_1 = np.zeros((3,))
            current_point_velocity_1 = np.zeros((3,))
            current_point_position_2 = np.zeros((3,))
            current_point_velocity_2 = np.zeros((3,))
            Qd1 = np.zeros((3,))
            Qd2 = np.zeros((3,))
            for a in range(3):
                current_point_position_1[a] += system_one_position_collection[
                    a, c
                ]  # com
                current_point_velocity_1[a] += system_one_velocity_collection[
                    a, c
                ]  # com
                current_point_position_2[a] += system_two_position_collection[
                    a, c
                ]  # com
                current_point_velocity_2[a] += system_two_velocity_collection[
                    a, c
                ]  # com
                for b in range(3):
                    current_point_position_1[a] += (
                        distance_to_point_from_center_1[c]
                        * system_one_director_collection[a, b, index_one[c]]
                        * ((direction_to_point_from_center_1[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity_1[a] += (
                        distance_to_point_from_center_1[c]
                        * system_one_omega_collection_skew[a, b]
                        * ((direction_to_point_from_center_1[c])[b])
                    )  # vp = vcom + d(wxN)
                    current_point_position_2[a] += (
                        distance_to_point_from_center_2[c]
                        * system_two_director_collection[a, b, index_two[c]]
                        * ((direction_to_point_from_center_2[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity_2[a] += (
                        distance_to_point_from_center_2[c]
                        * system_two_omega_collection_skew[a, b]
                        * ((direction_to_point_from_center_2[c])[b])
                    )  # vp = vcom + d(wxN)
                    Qd1[a] += (
                        system_one_director_collection[a, b, index_one[c]]
                        * direction_to_point_from_center_1[c, b]
                    )
                    Qd2[a] += (
                        system_two_director_collection[a, b, index_two[c]]
                        * direction_to_point_from_center_2[c, b]
                    )

            end_distance_vector = current_point_position_2 - current_point_position_1
            elastic_force = k[c] * end_distance_vector

            relative_velocity = current_point_velocity_2 - current_point_velocity_1
            damping_force = nu[c] * relative_velocity

            total_force = elastic_force + damping_force
            system_one_external_forces[..., index_one[c]] += total_force
            system_two_external_forces[..., index_two[c]] -= total_force
            system_one_external_torques[
                ..., index_one[c]
            ] -= distance_to_point_from_center_1[c] * np.cross(
                Qd1,
                total_force,
            )  # rxF
            system_two_external_torques[
                ..., index_two[c]
            ] += distance_to_point_from_center_2[c] * np.cross(
                Qd2,
                total_force,
            )  # rxF


class MeshRigidBodyMeshRigidBodyHingeJoint(MeshRigidBodyMeshRigidBodyFreeJoint):
    """
    This class creates a hinge joint between a mesh rigid body and a mesh rigid body at a point offset from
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
    normal_direction: numpy.ndarray
        2D (dim, 1) array containing data with 'float' type. Constraint rotation direction.

    """

    def __init__(
        self,
        k,
        nu,
        distance_to_point_from_center_1,
        direction_to_point_from_center_1,
        distance_to_point_from_center_2,
        direction_to_point_from_center_2,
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
        distance_to_point_from_center_1 : float
            distance of joint point to rigid body center.
        direction_to_point_from_center_1 : numpy array (3,)
            direction of joint point with respect to rigid body center.
        distance_to_point_from_center_2 : float
            distance of joint point to rigid body center.
        direction_to_point_from_center_2 : numpy array (3,)
            direction of joint point with respect to rigid body center.


        """
        super().__init__(
            k,
            nu,
            distance_to_point_from_center_1,
            direction_to_point_from_center_1,
            distance_to_point_from_center_2,
            direction_to_point_from_center_2,
        )
        self.normal_direction = normal_direction / np.linalg.norm(normal_direction)
        # additional in-plane constraint through restoring torque
        # stiffness of the restoring constraint -- tuned empirically
        self.kt = kt

    # Apply force is same as free joint
    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
    ):
        return super().apply_forces(system_one, index_one, system_two, index_two, time)

    def apply_torques(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
    ):
        index_one = np.array([index_one])
        index_two = np.array([index_two])
        self.rigid_body_rigid_body_2D_rotational_spring_damper(
            self.normal_direction,
            system_one.director_collection,
            system_two.director_collection,
            index_one,
            index_two,
            system_one.external_torques,
            system_two.external_torques,
            self.kt,
        )

    @staticmethod
    @njit(cache=True)
    def rigid_body_rigid_body_2D_rotational_spring_damper(
        normal_direction,
        system_one_director_collection,
        system_two_director_collection,
        index_one,
        index_two,
        system_one_external_torques,
        system_two_external_torques,
        kt,
    ):
        for c in range(len(index_two)):
            # current tangent direction of the `index_two` element of system two
            system_two_tangent = system_two_director_collection[2, :, index_two[c]]

            # projection of the tangent of system two onto the plane normal
            force_direction = (
                -np.dot(system_two_tangent, normal_direction) * normal_direction
            )

            # compute the restoring torque
            torque = kt * np.cross(system_two_tangent, force_direction)

            # The opposite torque will be applied on link one
            system_one_external_torques[..., index_one[c]] -= (
                system_one_director_collection[..., index_one[c]] @ torque
            )
            system_two_external_torques[..., index_two[c]] += (
                system_two_director_collection[..., index_two[c]] @ torque
            )


class MeshRigidBodyMeshRigidBodyFixedJoint(MeshRigidBodyMeshRigidBodyFreeJoint):
    """
    This class creates a fixed joint between a mesh rigid body and a mesh rigid body at a point offset from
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
        distance_to_point_from_center_1,
        direction_to_point_from_center_1,
        distance_to_point_from_center_2,
        direction_to_point_from_center_2,
        kt,
        nut=0.0,
        rest_rotation_matrix=None,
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
        super().__init__(
            k,
            nu,
            distance_to_point_from_center_1,
            direction_to_point_from_center_1,
            distance_to_point_from_center_2,
            direction_to_point_from_center_2,
        )
        self.kt = kt
        self.nut = nut

        if rest_rotation_matrix is None:
            rest_rotation_matrix = np.eye(3)
        assert rest_rotation_matrix.shape == (3, 3), "Rest rotation matrix must be 3x3"
        self.rest_rotation_matrix = rest_rotation_matrix

    # Apply force is same as free joint
    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
    ):
        return super().apply_forces(system_one, index_one, system_two, index_two, time)

    def apply_torques(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
    ):
        index_one = np.array([index_one])
        index_two = np.array([index_two])
        self.rigid_body_rigid_body_rotational_spring_damper(
            self.rest_rotation_matrix,
            system_one.director_collection,
            system_two.director_collection,
            system_one.omega_collection,
            system_two.omega_collection,
            index_one,
            index_two,
            system_one.external_torques,
            system_two.external_torques,
            self.kt,
            self.nut,
        )

    @staticmethod
    @njit(cache=True)
    def rigid_body_rigid_body_rotational_spring_damper(
        rest_rotation_matrix,
        system_one_director_collection,
        system_two_director_collection,
        system_one_omega_collection,
        system_two_omega_collection,
        index_one,
        index_two,
        system_one_external_torques,
        system_two_external_torques,
        kt,
        nut,
    ):
        for c in range(len(index_two)):
            # collect directors of systems one and two
            # note that systems can be either rods or rigid bodies
            system_one_director = system_one_director_collection[..., index_one[c]]
            system_two_director = system_two_director_collection[..., index_two[c]]

            # rel_rot: C_12 = C_1I @ C_I2
            # C_12 is relative rotation matrix from system 1 to system 2
            # C_1I is the rotation from system 1 to the inertial frame (i.e. the world frame)
            # C_I2 is the rotation from the inertial frame to system 2 frame (inverse of system_two_director)
            rel_rot = system_one_director @ system_two_director.T
            # error_rot: C_22* = C_21 @ C_12*
            # C_22* is rotation matrix from current orientation of system 2 to desired orientation of system 2
            # C_21 is the inverse of C_12, which describes the relative (current) rotation from system 1 to system 2
            # C_12* is the desired rotation between systems one and two, which is saved in the static_rotation attribute
            dev_rot = rel_rot.T @ rest_rotation_matrix

            # compute rotation vectors based on C_22*
            # scipy implementation
            # rot_vec = Rotation.from_matrix(dev_rot).as_rotvec()
            #
            # implementation using custom _inv_rotate compiled with numba
            # rotation vector between identity matrix and C_22*
            matrix_array = np.zeros((3, 3, 2))
            matrix_array[:, :, 0] = np.eye(3)
            matrix_array[:, :, 1] = dev_rot.T
            rot_vec = _inv_rotate(matrix_array).reshape((3,))

            # rotate rotation vector into inertial frame
            rot_vec_inertial_frame = system_two_director.T @ rot_vec

            # deviation in rotation velocity between system 1 and system 2
            # first convert to inertial frame, then take differences
            dev_omega = (
                system_two_director.T @ system_two_omega_collection[..., index_two[c]]
                - system_one_director.T @ system_one_omega_collection[..., index_one[c]]
            )

            # we compute the constraining torque using a rotational spring - damper system in the inertial frame
            torque = kt * rot_vec_inertial_frame - nut * dev_omega

            # The opposite torques will be applied to system one and two after rotating the torques into the local frame
            system_one_external_torques[..., index_one[c]] -= (
                system_one_director @ torque
            )
            system_two_external_torques[..., index_two[c]] += (
                system_two_director @ torque
            )
