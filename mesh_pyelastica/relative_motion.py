from elastica.joint import FreeJoint
import numpy as np
from numpy.typing import NDArray
from numba import njit

class RelativeLinearMotionConnection(FreeJoint):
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
