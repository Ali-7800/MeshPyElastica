from elastica.joint import FreeJoint
from elastica.external_forces import NoForces
from elastica._rotations import _inv_rotate,_rotate
from elastica.typing import RigidBodyType, RodType
from elastica.boundary_conditions import ConstraintBase
import numpy as np
from numpy.typing import NDArray
from numba import njit

class RelativeLinearMotionLimits(FreeJoint):
    def __init__(self,
                 k:float=0,
                 nu:float=0,
                 translation_limits:NDArray=np.array([[-np.inf,-np.inf,-np.inf],[np.inf,np.inf,np.inf]]),):
        super().__init__(k, nu)
        assert translation_limits.shape == (2,3), "translation limits must have shape (2,3)"
        assert np.all(translation_limits[0]<translation_limits[1]),"translation lower bounds (translation_limits[0]) must be less than translation upper bounds (translation_limits[1])"
        self.translation_limits = translation_limits
    
    def apply_forces(self, system_one,index_one, system_two, index_two, time) -> None:
        return self.apply_relative_motion_forces(
            system_one.position_collection,
            system_one.velocity_collection,
            system_one.external_forces,
            np.array(index_one),
            system_two.position_collection,
            system_two.velocity_collection,
            system_two.external_forces,
            np.array(index_two),
            self.translation_limits,
            self.k,
            self.nu,
            )

    @staticmethod
    @njit(cache=True)
    def apply_relative_motion_forces(
        system_one_position,
        system_one_velocity,
        system_one_external_forces,
        index_one,
        system_two_position,
        system_two_velocity,
        system_two_external_forces,
        index_two,
        translation_limits,
        k,
        nu,
        ):

        translation = system_two_position[...,index_two]-system_one_position[...,index_one]
        relative_velocity = system_two_velocity[...,index_two]-system_one_velocity[...,index_one]
        translation_lower_bound_difference = translation-translation_limits[0].reshape((3,1))
        translation_upper_bound_difference = translation-translation_limits[1].reshape((3,1))
        translation_lower_bound_exceeded_idx = translation_lower_bound_difference<0
        translation_upper_bound_exceeded_idx = translation_upper_bound_difference>0
        lower_bound_force = (k*translation_lower_bound_difference+nu*relative_velocity)*translation_lower_bound_exceeded_idx
        upper_bound_force = (k*translation_upper_bound_difference+nu*relative_velocity)*translation_upper_bound_exceeded_idx
        system_one_external_forces[...,index_one] += lower_bound_force
        system_two_external_forces[...,index_two] -= lower_bound_force
        system_one_external_forces[...,index_one] += upper_bound_force
        system_two_external_forces[...,index_two] -= upper_bound_force

class RelativeAngularMotionLimits(FreeJoint):
    def __init__(self,
                 kt:float=0,
                 nut:float=0,
                 rotation_axis:NDArray = np.array([0,0,1]),
                 angle_limits:NDArray=np.array([-np.pi,np.pi]),
                 rest_rotation_matrix:NDArray= np.eye(3),
                 ):
        assert angle_limits.shape == (2,), "angle limits must have shape (2,)"
        assert angle_limits[0]<angle_limits[1],"angular lower bound (angle_limits[0]) must be less than angular upper bounds (angle_limits[1])"
        self.angle_limits = angle_limits
        self.rotation_axis = rotation_axis
        self.rest_rotation_matrix = rest_rotation_matrix
        self.kt = kt
        self.nut = nut

    def apply_forces(self, system_one, index_one, system_two, index_two, time) -> None:
        pass

    def apply_torques(self, system_one,index_one, system_two, index_two, time) -> None:
        return self.apply_relative_motion_torques(
                system_one.director_collection[...,index_one],
                system_one.omega_collection[...,index_one],
                system_one.external_torques,
                index_one,
                system_two.director_collection[...,index_two],
                system_two.omega_collection[...,index_two],
                system_two.external_torques,
                index_two,
                self.rest_rotation_matrix,
                self.rotation_axis,
                self.angle_limits,
                self.kt,
                self.nut,
                )

    @staticmethod
    # @njit(cache=True)
    def apply_relative_motion_torques(
        system_one_director,
        system_one_omega,
        system_one_external_torques,
        index_one,
        system_two_director,
        system_two_omega,
        system_two_external_torques,
        index_two,
        rest_rotation_matrix,
        rotation_axis,
        angle_limits,
        kt,
        nut,
        ):

        # rel_rot: C_12 = C_1I @ C_I2
        # C_12 is relative rotation matrix from system 1 to system 2
        # C_1I is the rotation from system 1 to the inertial frame (i.e. the world frame)
        # C_I2 is the rotation from the inertial frame to system 2 frame (inverse of system_two_director)
        rel_rot = system_one_director[...,0] @ system_two_director[...,0].T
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
        rot_vec = _inv_rotate(np.dstack([np.eye(3), dev_rot.T])).squeeze()

        # rotate rotation vector into inertial frame
        rot_vec_inertial_frame = system_two_director[...,0].T @ rot_vec

        # deviation in rotation velocity between system 1 and system 2
        # first convert to inertial frame, then take differences
        dev_omega = (
            system_two_director[...,0].T @ system_two_omega
            - system_one_director[...,0].T @ system_one_omega
        )

        # we compute the constraining torque using a rotational spring - damper system in the inertial frame
        angle_error = np.dot(rot_vec_inertial_frame.reshape((3,)),rotation_axis)
        omega_axis = np.dot(dev_omega.reshape((3,)),rotation_axis)
        if angle_error < angle_limits[0]:
            torque_mag = kt * (angle_error - angle_limits[0]) - nut * omega_axis
        elif angle_error > angle_limits[1]:
            torque_mag = kt * (angle_error - angle_limits[1]) - nut * omega_axis
        else:
            torque_mag = 0.0

        # The opposite torques will be applied to system one and two after rotating the torques into the local frame
        system_one_external_torques[..., index_one] -= torque_mag*system_one_director[...,0] @ rotation_axis.reshape((3,1))
        system_two_external_torques[..., index_two] += torque_mag*system_two_director[...,0] @ rotation_axis.reshape((3,1))

class AbsoluteAngularMotionLimits(NoForces):
    def __init__(self,
                kt,
                nut,
                rest_directors,
                rotation_axes,
                angle_limits,
                constrained_director_idx,
                 ):
        self.kt = kt,
        self.nut = nut
        self.rest_directors = rest_directors
        self.N = self.rest_directors.shape[-1]
        assert angle_limits.shape[0] == 2, "angle limits must have shape (2,N)"
        assert angle_limits.shape[1] == self.N, "angle limits must have shape (2,N)"
        assert np.all(angle_limits[0]<angle_limits[1]),"angular lower bounds (angle_limits[0]) must be less than angular upper bounds (angle_limits[1])"
        self.angle_limits = angle_limits
        assert rotation_axes.shape[0] == 3, "rotation axes must have shape (3,N)"
        assert rotation_axes.shape[1] == self.N, "rotation axes must have shape (3,N)"
        self.rotation_axes = rotation_axes
        self.constrained_director_idx =constrained_director_idx
    
    def apply_forces(self, system, time) -> None:
        for i in range(self.N):
            idx = self.constrained_director_idx[i]
            current_director = system.director_collection[...,idx]
            dev_rot = current_director.T @ self.rest_directors[...,i]

            # implementation using custom _inv_rotate compiled with numba
            rot_vec = _inv_rotate(np.dstack([np.eye(3), dev_rot.T])).squeeze()

            # rotate rotation vector into inertial frame
            rot_vec_inertial_frame = current_director.T @ rot_vec

            # first convert to inertial frame, then take differences
            dev_omega = - current_director.T @ system.omega_collection[...,idx]

            # we compute the constraining torque using a rotational spring - damper system in the inertial frame
            angle_error = np.dot(rot_vec_inertial_frame,self.rotation_axes[...,i])
            # print(angle_error*180/np.pi)
            omega_axis = np.dot(dev_omega,self.rotation_axes[...,i])
            if angle_error < self.angle_limits[0,i]:
                torque_mag = self.kt * (angle_error - self.angle_limits[0]) - self.nut * omega_axis
            elif angle_error > self.angle_limits[1,i]:
                torque_mag = self.kt * (angle_error - self.angle_limits[1]) - self.nut * omega_axis
            else:
                torque_mag = 0

            # The opposite torques will be applied to system one and two after rotating the torques into the local frame
            system.external_torques[..., idx] -= torque_mag*system.director_collection[...,idx] @ self.rotation_axes[...,i]