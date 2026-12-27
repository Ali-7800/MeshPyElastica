from elastica.joint import FreeJoint
from elastica.external_forces import NoForces
from elastica._rotations import _inv_rotate
from elastica._linalg import (
    _batch_matmul,
    _batch_matrix_transpose,
    _batch_product_i_ik_to_k,
    _batch_matvec,
    _batch_product_i_k_to_ik,
)
import numpy as np
from numpy.typing import NDArray
from numba import njit


@njit(cache=True)
def batch_matmul_left(A, B):
    blocksize = B.shape[2]
    C = np.empty((3, 3, blocksize))
    for k in range(blocksize):
        for i in range(3):
            for j in range(3):
                s = 0
                for m in range(3):
                    s += A[(i, m)] * B[(m, j, k)]
                C[(i, j, k)] = s
    return C


@njit(cache=True)
def rotation_matrices_to_vectors(rotation_collection):
    """
    Convert a collection of rotation matrices (3,3,N)
    into axis-angle rotation vectors (3,N).

    Each output vector:
        direction -> rotation axis
        magnitude -> rotation angle (radians)

    Parameters
    ----------
    rotation_collection : ndarray (3,3,N)
        Collection of rotation matrices.

    Returns
    -------
    vector_collection : ndarray (3,N)
        Axis-angle rotation vectors.
    """
    blocksize = rotation_collection.shape[2]
    vector_collection = np.empty((3, blocksize))
    for k in range(blocksize):
        vx = rotation_collection[(2, 1, k)] - rotation_collection[(1, 2, k)]
        vy = rotation_collection[(0, 2, k)] - rotation_collection[(2, 0, k)]
        vz = rotation_collection[(1, 0, k)] - rotation_collection[(0, 1, k)]
        trace = (
            rotation_collection[(0, 0, k)]
            + rotation_collection[(1, 1, k)]
            + rotation_collection[(2, 2, k)]
        )
        trace = min(trace, 3)
        trace = max(trace, -1)
        theta = np.arccos(0.5 * (trace - 1))
        if theta < 1e-12:
            vector_collection[(0, k)] = 0
            vector_collection[(1, k)] = 0
            vector_collection[(2, k)] = 0
            continue
        scale = -0.5 * theta / np.sin(theta)
        vector_collection[(0, k)] = vx * scale
        vector_collection[(1, k)] = vy * scale
        vector_collection[(2, k)] = vz * scale
    return vector_collection


class RelativeLinearMotionLimits(FreeJoint):
    def __init__(
        self,
        k: float = 0,
        nu: float = 0,
        translation_limits: NDArray = np.array(
            [[-np.inf, -np.inf, -np.inf], [np.inf, np.inf, np.inf]]
        ),
    ):
        super().__init__(k, nu)
        assert translation_limits.shape == (
            2,
            3,
        ), "translation limits must have shape (2,3)"
        assert np.all(
            translation_limits[0] < translation_limits[1]
        ), "translation lower bounds (translation_limits[0]) must be less than translation upper bounds (translation_limits[1])"
        self.translation_limits = translation_limits

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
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
        translation = (
            system_two_position[..., index_two] - system_one_position[..., index_one]
        )
        relative_velocity = (
            system_two_velocity[..., index_two] - system_one_velocity[..., index_one]
        )
        translation_lower_bound_difference = translation - translation_limits[
            0
        ].reshape((3, 1))
        translation_upper_bound_difference = translation - translation_limits[
            1
        ].reshape((3, 1))
        translation_lower_bound_exceeded_idx = translation_lower_bound_difference < 0
        translation_upper_bound_exceeded_idx = translation_upper_bound_difference > 0
        # An infinite bound is never exceeded. Multiplying its difference by zero
        # would give nan, so the difference is cut off at zero instead.
        lower_bound_force = (
            k * np.minimum(translation_lower_bound_difference, 0.0)
            + nu * relative_velocity * translation_lower_bound_exceeded_idx
        )
        upper_bound_force = (
            k * np.maximum(translation_upper_bound_difference, 0.0)
            + nu * relative_velocity * translation_upper_bound_exceeded_idx
        )
        system_one_external_forces[..., index_one] += lower_bound_force
        system_two_external_forces[..., index_two] -= lower_bound_force
        system_one_external_forces[..., index_one] += upper_bound_force
        system_two_external_forces[..., index_two] -= upper_bound_force


class RelativeAngularMotionLimits(FreeJoint):
    def __init__(
        self,
        kt: float = 0,
        nut: float = 0,
        rotation_axis: NDArray = np.array([0, 0, 1]),
        angle_limits: NDArray = np.array([-np.pi, np.pi]),
        rest_rotation_matrix: NDArray = np.eye(3),
    ):
        assert angle_limits.shape == (2,), "angle limits must have shape (2,)"
        assert (
            angle_limits[0] < angle_limits[1]
        ), "angular lower bound (angle_limits[0]) must be less than angular upper bounds (angle_limits[1])"
        self.angle_limits = angle_limits
        self.rotation_axis = rotation_axis
        self.rest_rotation_matrix = rest_rotation_matrix
        self.kt = kt
        self.nut = nut

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        pass

    def apply_torques(self, system_one, index_one, system_two, index_two, time):
        return self.apply_relative_motion_torques(
            system_one.director_collection,
            system_one.omega_collection,
            system_one.external_torques,
            np.array(index_one),
            system_two.director_collection,
            system_two.omega_collection,
            system_two.external_torques,
            np.array(index_two),
            self.rest_rotation_matrix,
            self.rotation_axis,
            self.angle_limits,
            self.kt,
            self.nut,
        )

    @staticmethod
    @njit(cache=True)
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
        system_two_director_transpose = _batch_matrix_transpose(
            system_two_director[..., index_two]
        )
        rel_rot = _batch_matmul(
            system_one_director[..., index_one], system_two_director_transpose
        )
        dev_rot = batch_matmul_left(rest_rotation_matrix.T, rel_rot)
        rot_vec = rotation_matrices_to_vectors(dev_rot)
        rot_vec_inertial_frame = _batch_matvec(system_two_director_transpose, rot_vec)
        dev_omega = _batch_matvec(
            system_two_director_transpose, system_two_omega[..., index_two]
        ) - _batch_matvec(
            _batch_matrix_transpose(system_one_director[..., index_one]),
            system_one_omega[..., index_one],
        )
        angle_error = _batch_product_i_ik_to_k(rotation_axis, rot_vec_inertial_frame)
        omega_axis = _batch_product_i_ik_to_k(rotation_axis, dev_omega)
        torque_mag = np.zeros_like(angle_error)
        under_idx = np.where(angle_error < angle_limits[0])[0]
        torque_mag[under_idx] = (
            kt * (angle_error[under_idx] - angle_limits[0])
            - nut * omega_axis[under_idx]
        )
        over_idx = np.where(angle_error > angle_limits[1])[0]
        torque_mag[over_idx] = (
            kt * (angle_error[over_idx] - angle_limits[1]) - nut * omega_axis[over_idx]
        )
        system_one_external_torques[..., index_one] -= _batch_matvec(
            system_one_director[..., index_one],
            _batch_product_i_k_to_ik(rotation_axis, torque_mag),
        )
        system_two_external_torques[..., index_two] += _batch_matvec(
            system_two_director[..., index_two],
            _batch_product_i_k_to_ik(rotation_axis, torque_mag),
        )


class AbsoluteAngularMotionLimits(NoForces):
    def __init__(
        self,
        kt,
        nut,
        rest_directors,
        rotation_axes,
        angle_limits,
        constrained_director_idx,
    ):
        self.kt = kt
        self.nut = nut
        self.rest_directors = rest_directors
        self.N = self.rest_directors.shape[-1]
        assert angle_limits.shape[0] == 2, "angle limits must have shape (2,N)"
        assert angle_limits.shape[1] == self.N, "angle limits must have shape (2,N)"
        assert np.all(
            angle_limits[0] < angle_limits[1]
        ), "angular lower bounds (angle_limits[0]) must be less than angular upper bounds (angle_limits[1])"
        self.angle_limits = angle_limits
        assert rotation_axes.shape[0] == 3, "rotation axes must have shape (3,N)"
        assert rotation_axes.shape[1] == self.N, "rotation axes must have shape (3,N)"
        self.rotation_axes = rotation_axes
        self.constrained_director_idx = constrained_director_idx

    def apply_forces(self=None, system=None, time=None):
        for i in range(self.N):
            idx = self.constrained_director_idx[i]
            current_director = system.director_collection[..., idx]
            dev_rot = current_director.T @ self.rest_directors[..., i]
            # dev_rot turns the rest frame to the current one in the inertial frame,
            # so its rotation vector is in the inertial frame too.
            rot_vec_inertial_frame = _inv_rotate(
                np.dstack([np.eye(3), dev_rot.T])
            ).squeeze()
            dev_omega = -(current_director.T) @ system.omega_collection[..., idx]
            angle_error = np.dot(rot_vec_inertial_frame, self.rotation_axes[..., i])
            omega_axis = np.dot(dev_omega, self.rotation_axes[..., i])
            if angle_error < self.angle_limits[0, i]:
                torque_mag = (
                    self.kt * (angle_error - self.angle_limits[0, i])
                    - self.nut * omega_axis
                )
            elif angle_error > self.angle_limits[1, i]:
                torque_mag = (
                    self.kt * (angle_error - self.angle_limits[1, i])
                    - self.nut * omega_axis
                )
            else:
                torque_mag = 0
            system.external_torques[..., idx] -= (
                torque_mag
                * system.director_collection[..., idx]
                @ self.rotation_axes[..., i]
            )
