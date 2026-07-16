import numpy as np
from elastica.external_forces import NoForces
from elastica.joint import FreeJoint
from numba import njit, prange
from elastica._linalg import (
    _batch_norm,
    _batch_matvec,
    _batch_matrix_transpose,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
)
from elastica.contact_utils import _node_to_element_position, _elements_to_nodes_inplace
from collections import defaultdict
from mesh_pyelastica.interaction import NoInteraction
import inspect
from numbers import Real


@njit(cache=True)
def _compute_length(control_points):
    return _batch_norm(control_points[:, :-1] - control_points[:, 1:]).sum()


@njit(cache=True)
def _compute_force_directions(control_points):
    start_muscle_direction = control_points[:, 1] - control_points[:, 0]
    end_muscle_direction = control_points[:, -2] - control_points[:, -1]
    return (
        start_muscle_direction / np.linalg.norm(start_muscle_direction),
        end_muscle_direction / np.linalg.norm(end_muscle_direction),
    )


def _compute_radial_distance(control_points):
    vectors_from_first_control_point = control_points - control_points[:, 0].reshape(
        (3, 1)
    )
    end_to_end_vector = control_points[:, -1] - control_points[:, 0]
    end_to_end_vector /= np.linalg.norm(end_to_end_vector)
    s = _batch_product_i_ik_to_k(end_to_end_vector, vectors_from_first_control_point)
    vectors_along_end_to_end_vector = _batch_product_i_k_to_ik(end_to_end_vector, s)
    radial_vector = vectors_along_end_to_end_vector - control_points
    radial_distance = _batch_norm(radial_vector)
    return (radial_distance, radial_vector / radial_distance)


@njit(cache=True)
def _compute_force(
    control_points,
    rest_length_function,
    passive_length,
    active_length,
    passive_force,
    active_force,
    forcing_function,
    activation_value,
):
    current_muscle_length = _compute_length(control_points)
    current_rest_length = rest_length_function(
        passive_length, active_length, activation_value
    )
    current_force_magnitude = forcing_function(
        passive_force(current_muscle_length - current_rest_length),
        active_force(current_muscle_length - current_rest_length),
        activation_value,
    )
    (start_direction, end_direction) = _compute_force_directions(control_points)
    return (
        current_muscle_length,
        current_force_magnitude,
        start_direction,
        end_direction,
    )


@njit(cache=True)
def linear_interp(passive, active, activation_val):
    return passive * (1 - activation_val) + active * activation_val


@njit(cache=True)
def _compute_radius(volume, current_length):
    return np.sqrt(volume / (np.pi * current_length))


class VirtualMuscle:
    def __init__(
        self,
        passive_length,
        active_length,
        radius,
        passive_force,
        active_force,
        step_skip,
    ):
        if not isinstance(passive_length, Real):
            raise TypeError("passive_length must be a real number")
        if passive_length <= 0:
            raise TypeError("passive_length must be a positive real number")
        if not isinstance(active_length, Real):
            raise TypeError("active_length must be a real number")
        if active_length <= 0:
            raise TypeError("active_length must be a positive real number")
        if not isinstance(radius, Real):
            raise TypeError("radius must be a real number")
        if radius <= 0:
            raise TypeError("radius must be a positive real number")
        self.radius = radius
        self.passive_length = passive_length
        self.volume = passive_length * np.pi * radius**2
        self.active_length = active_length
        if not callable(passive_force):
            raise TypeError("passive_force must be callable")
        try:
            inspect.signature(passive_force).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("passive_force must take one argument change_in_length")
        self.passive_force = passive_force
        if not callable(active_force):
            raise TypeError("active_force must be callable")
        try:
            inspect.signature(active_force).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("active_force must take one argument change_in_length")
        self.active_force = active_force
        self.callback_dict = defaultdict(list)
        self.callback_dict["time"].append(0)
        self.step_skip = step_skip
        self.current_step = 1
        self.rest_length_function = linear_interp
        self.forcing_function = lambda x, activation_value: linear_interp(
            self.passive_force(x), self.active_force(x), activation_value
        )

    @property
    def rest_length_function(self):
        return self._rest_length_function

    @rest_length_function.setter
    def rest_length_function(self, value):
        if not callable(value):
            raise TypeError("rest_legnth_function must be callable")
        try:
            # Pass three arbitrary values (e.g., None, None, None) to simulate the call
            inspect.signature(value).bind(None, None, None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError(
                "rest_legnth_function must take three arguments passive_length, active_length, and actuation value"
            )
        self._rest_length_function = value

    @rest_length_function.deleter
    def rest_length_function(self):
        self._rest_length_function = linear_interp

    @property
    def forcing_function(self):
        return self._forcing_function

    @forcing_function.setter
    def forcing_function(self, value):
        if not callable(value):
            raise TypeError("forcing_function must be callable")
        try:
            # Pass two arbitrary values (e.g., None, None) to simulate the call
            inspect.signature(value).bind(None, None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError(
                "forcing_function must take two arguments dx, and actuation value"
            )
        self._forcing_function = value

    @forcing_function.deleter
    def forcing_functionn(self):
        self._forcing_function = lambda x, activation_value: linear_interp(
            self.passive_force(x), self.active_force(x), activation_value
        )

    @staticmethod
    def compute_length(control_points):
        return _compute_length(control_points)

    def compute_radius(self, current_length):
        return np.sqrt(self.volume / (np.pi * current_length))

    @staticmethod
    def compute_force_directions(control_points):
        return _compute_force_directions(control_points)

    def copy(self):
        new_muscle = VirtualMuscle(
            self.passive_length,
            self.active_length,
            self.radius,
            self.passive_force,
            self.active_force,
            self.step_skip,
        )
        new_muscle.rest_length_function = self.rest_length_function
        new_muscle.forcing_function = self.forcing_function
        return new_muscle

    def update_callback(self, time, current_muscle_length, control_points):
        if self.current_step == 1:
            self.callback_dict["position"].append(control_points)
            self.callback_dict["radius"].append(
                self.compute_radius(current_muscle_length)
                + np.zeros((control_points.shape[-1] - 1,))
            )
        if self.current_step % self.step_skip == 0:
            self.callback_dict["time"].append(time)
            self.callback_dict["position"].append(control_points)
            self.callback_dict["radius"].append(
                self.compute_radius(current_muscle_length)
                + np.zeros((control_points.shape[-1] - 1,))
            )
        self.current_step += 1

    def compute_force(self, control_points, activation_value):
        current_muscle_length = self.compute_length(control_points)
        current_rest_length = self.rest_length_function(
            self.passive_length, self.active_length, activation_value
        )
        current_force_magnitude = self.forcing_function(
            current_muscle_length - current_rest_length, activation_value
        )
        (start_direction, end_direction) = self.compute_force_directions(control_points)
        return (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        )

    @staticmethod
    def compute_radial_distance(control_points):
        return _compute_radial_distance(control_points)

    def compute_contact_force(self, control_points, contact_k, cavity_radius):
        (radial_distance, unit_radial_vec) = self.compute_radial_distance(
            control_points
        )
        return (
            contact_k * np.minimum(cavity_radius - radial_distance, 0) * unit_radial_vec
        )


class RigidBodyRigidBodyVirtualMuscleConnection(FreeJoint):
    """
    This class creates a virtual muscle joint between two rigid bodies at a point offset from
    the center of mass of each of the rigid bodies. This joint constrains the relative movement between
    one point fixed with respect to each rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        virtual muscle class object
    vector_to_point_from_system_one_CoM : numpy array (3,)
        Vector to joint point with respect to the first rigid body's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to joint point with respect to the second rigid body's center of mass in body frame.
    activation_function: callable
        virtual muscle state as function of time (should be between 0 and 1)
    nu: float
        Damping coefficient of the joint.
    """

    def __init__(
        self,
        virtual_muscle,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        activation_function,
        nu,
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            virtual muscle class object
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to joint point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to joint point with respect to the second rigid body's center of mass in body frame.
        activation_function: callable
            virtual muscle state as function of time (should be between 0 and 1)
        nu: float
            Damping coefficient of the joint.


        """
        self.nu = nu
        self.vector_to_point_from_system_one_CoM = vector_to_point_from_system_one_CoM
        self.vector_to_point_from_system_two_CoM = vector_to_point_from_system_two_CoM
        self.virtual_muscle = virtual_muscle
        self.activation_function = activation_function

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
        control_points = np.zeros((3, 2))
        vector_to_point_system_one_world = (
            system_one.director_collection[..., index_one].T
            @ self.vector_to_point_from_system_one_CoM
        )
        vector_to_point_system_two_world = (
            system_two.director_collection[..., index_two].T
            @ self.vector_to_point_from_system_two_CoM
        )
        control_points[:, 0] = (
            system_one.position_collection[..., index_one]
            + vector_to_point_system_one_world
        )
        control_points[:, 1] = (
            system_two.position_collection[..., index_two]
            + vector_to_point_system_two_world
        )
        system_one_point_velocity_world = system_one.velocity_collection[
            ..., index_one
        ] + np.cross(
            system_one.director_collection[..., index_one].T
            @ system_one.omega_collection[..., index_one],
            vector_to_point_system_one_world,
        )
        system_two_point_velocity_world = system_two.velocity_collection[
            ..., index_two
        ] + np.cross(
            system_two.director_collection[..., index_two].T
            @ system_two.omega_collection[..., index_two],
            vector_to_point_system_two_world,
        )
        activation_value = self.activation_function(time)
        (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        ) = self.virtual_muscle.compute_force(control_points, activation_value)
        system_one_force = (
            current_force_magnitude * start_direction
            - self.nu * system_one_point_velocity_world
        )
        system_two_force = (
            current_force_magnitude * end_direction
            - self.nu * system_two_point_velocity_world
        )
        system_one.external_forces[..., index_one] += system_one_force
        system_two.external_forces[..., index_two] += system_two_force
        system_one.external_torques[..., index_one] += system_one.director_collection[
            ..., index_one
        ] @ np.cross(vector_to_point_system_one_world, system_one_force)
        system_two.external_torques[..., index_two] += system_two.director_collection[
            ..., index_two
        ] @ np.cross(vector_to_point_system_two_world, system_two_force)
        self.virtual_muscle.update_callback(time, current_muscle_length, control_points)


class MultiRigidBodyVirtualMuscleInteraction(NoInteraction):
    """
    This class creates a virtual muscle interaction between two rigid bodies at a point offset from
    the center of mass of each of the rigid bodies that passes through other rigid bodies. This interaction constrains the relative movement between
    one point fixed with respect to each rigid body's frame of reference by applying restoring forces.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        virtual muscle class object
    vectors_to_point_from_system_CoM : numpy array (3,N)
        Vector to joint point with respect to the each rigid body's center of mass in body frame.
    activation_function: callable
        virtual muscle state as function of time (should be between 0 and 1)
    nu: float
        Damping coefficient of the joint.
    """

    def __init__(
        self, virtual_muscle, vectors_to_point_from_system_CoM, activation_function, nu
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            virtual muscle class object
        vectors_to_point_from_system_CoM : numpy array (3,N)
            Vector to joint point with respect to the each rigid body's center of mass in body frame.
        activation_function: callable
            virtual muscle state as function of time (should be between 0 and 1)
        nu: float
            Damping coefficient of the joint.


        """
        self.nu = nu
        self.vectors_to_point_from_system_CoM = vectors_to_point_from_system_CoM
        self.virtual_muscle = virtual_muscle
        self.activation_function = activation_function

    def apply_interaction(self, time, **kwargs):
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
        vectors_to_point_system_world = []
        systems_point_velocity_world = []
        system_list = list(kwargs.values())
        control_points = np.zeros((3, len(system_list)))
        for i, system in enumerate(system_list):
            vector_to_point_system_world = (
                system.director_collection[..., 0].T
                @ self.vectors_to_point_from_system_CoM[:, i]
            )
            vectors_to_point_system_world.append(vector_to_point_system_world)
            system_point_position_world = (
                system.position_collection[..., 0] + vector_to_point_system_world
            )
            control_points[:, i] = system_point_position_world
            system_point_velocity_world = system.velocity_collection[..., 0] + np.cross(
                system.director_collection[(..., 0)].T
                @ system.omega_collection[..., 0],
                vector_to_point_system_world,
            )
            systems_point_velocity_world.append(system_point_velocity_world)
        activation_value = self.activation_function(time)
        (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        ) = self.virtual_muscle.compute_force(control_points, activation_value)
        system_one_force = (
            current_force_magnitude * start_direction
            - self.nu * systems_point_velocity_world[0]
        )
        system_two_force = (
            current_force_magnitude * end_direction
            - self.nu * systems_point_velocity_world[-1]
        )
        system_list[0].external_forces[..., 0] += system_one_force
        system_list[-1].external_forces[..., 0] += system_two_force
        system_list[0].external_torques[..., 0] += system_list[0].director_collection[
            ..., 0
        ] @ np.cross(vectors_to_point_system_world[0], system_one_force)
        system_list[-1].external_torques[..., 0] += system_list[-1].director_collection[
            ..., 0
        ] @ np.cross(vectors_to_point_system_world[-1], system_two_force)
        self.virtual_muscle.update_callback(time, current_muscle_length, control_points)


class RigidBodyVirtualMuscleForcing(NoForces):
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
    distance_function:
        distance between the two points as a function of time
    """

    def __init__(
        self,
        vector_to_point_from_CoM,
        point_position,
        virtual_muscle,
        nu,
        activation_function,
        point_velocity=np.zeros(3),
    ):
        """
        Parameters
        ----------
        vector_to_point_from_CoM : numpy array (3,)
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
        point_position : numpy array (3,)
            Position of the spring connection point with respect to the world frame.
        distance_function:
            distance between the two points as a function of time
        point_velocity : numpy array (3,)
            velocity of the spring connection point with respect to the world frame.
        """
        self.vector_to_point_from_CoM = vector_to_point_from_CoM
        self.point_position = point_position
        self.point_velocity = point_velocity
        self.virtual_muscle = virtual_muscle
        self.activation_function = activation_function
        self.nu = nu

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
        vector_to_point_world = (
            system.director_collection[..., 0].T @ self.vector_to_point_from_CoM
        )
        connection_point_position_world = (
            system.position_collection[..., 0] + vector_to_point_world
        )
        connection_point_velocity = system.velocity_collection[..., 0] + np.cross(
            system.director_collection[..., 0].T @ system.omega_collection[..., 0],
            vector_to_point_world,
        )
        control_points = np.zeros((3, 2))
        control_points[:, 0] = connection_point_position_world
        control_points[:, 1] = self.point_position
        activation_value = self.activation_function(time)
        (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        ) = self.virtual_muscle.compute_force(control_points, activation_value)
        total_force = (
            current_force_magnitude * start_direction
            - self.nu * connection_point_velocity
        )
        system.external_forces[..., 0] += total_force
        system.external_torques[..., 0] += system.director_collection[
            ..., 0
        ] @ np.cross(vector_to_point_world, total_force)
        self.virtual_muscle.update_callback(time, current_muscle_length, control_points)


class RodRodVirtualMuscleConnection(FreeJoint):
    """
    This class creates a virtual muscle joint between two rod elements at a point offset from
    the center of mass of each of the rod element.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        virtual muscle class object
    vector_to_point_from_system_one_CoM : numpy array (3,)
        Vector to joint point with respect to the first element's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to joint point with respect to the second element's center of mass in body frame.
    activation_function: callable
        virtual muscle state as function of time (should be between 0 and 1)
    nu: float
        Damping coefficient of the joint.
    """

    def __init__(
        self,
        virtual_muscle,
        vector_to_point_from_system_one_CoM,
        vector_to_point_from_system_two_CoM,
        activation_function,
        nu,
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            virtual muscle class object
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to joint point with respect to the first element's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to joint point with respect to the second element's center of mass in body frame.
        activation_function: callable
            virtual muscle state as function of time (should be between 0 and 1)
        nu: float
            Damping coefficient of the joint.


        """
        self.nu = nu
        self.vector_to_point_from_system_one_CoM = vector_to_point_from_system_one_CoM
        self.vector_to_point_from_system_two_CoM = vector_to_point_from_system_two_CoM
        self.virtual_muscle = virtual_muscle
        self.activation_function = activation_function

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
        control_points = np.zeros((3, 2))
        vector_to_point_system_one_world = (
            system_one.director_collection[..., index_one].T
            @ self.vector_to_point_from_system_one_CoM
        )
        vector_to_point_system_two_world = (
            system_two.director_collection[..., index_two].T
            @ self.vector_to_point_from_system_two_CoM
        )
        control_points[:, 0] = (
            0.5
            * (
                system_one.position_collection[..., index_one]
                + system_one.position_collection[..., index_one + 1]
            )
            + vector_to_point_system_one_world
        )
        control_points[:, 1] = (
            0.5
            * (
                system_two.position_collection[..., index_two]
                + system_two.position_collection[..., index_two + 1]
            )
            + vector_to_point_system_two_world
        )
        system_one_point_velocity_world = 0.5 * (
            system_one.velocity_collection[..., index_one]
            + system_one.velocity_collection[..., index_one + 1]
        ) + np.cross(
            system_one.director_collection[..., index_one].T
            @ system_one.omega_collection[..., index_one],
            vector_to_point_system_one_world,
        )
        system_two_point_velocity_world = 0.5 * (
            system_two.velocity_collection[..., index_two]
            + system_two.velocity_collection[..., index_two + 1]
        ) + np.cross(
            system_two.director_collection[..., index_two].T
            @ system_two.omega_collection[..., index_two],
            vector_to_point_system_two_world,
        )
        activation_value = self.activation_function(time)
        (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        ) = self.virtual_muscle.compute_force(control_points, activation_value)
        system_one_force = (
            current_force_magnitude * start_direction
            - self.nu * system_one_point_velocity_world
        )
        system_two_force = (
            current_force_magnitude * end_direction
            - self.nu * system_two_point_velocity_world
        )
        system_one.external_forces[..., index_one] += system_one_force
        system_two.external_forces[..., index_two] += system_two_force
        system_one.external_torques[..., index_one] += system_one.director_collection[
            ..., index_one
        ] @ np.cross(vector_to_point_system_one_world, system_one_force)
        system_two.external_torques[..., index_two] += system_two.director_collection[
            ..., index_two
        ] @ np.cross(vector_to_point_system_two_world, system_two_force)
        self.virtual_muscle.update_callback(time, current_muscle_length, control_points)


class RodVirtualMuscleParallelConnection(NoForces):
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
    distance_function:
        distance between the two points as a function of time
    """

    def __init__(
        self,
        vectors_to_control_points_from_rod_elements,
        start_element_connection_idx,
        end_element_connection_idx,
        virtual_muscle,
        activation_function,
        contact_k=0,
        cavity_radius=1,
    ):
        """
        Parameters
        ----------
        vectors_to_control_points_from_rod_elements : list of n_elem lists containing the vector to control points from rod elements
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
        """
        self.vectors_to_control_points_from_rod_elements = (
            vectors_to_control_points_from_rod_elements
        )
        self.start_element_connection_idx = start_element_connection_idx
        self.end_element_connection_idx = end_element_connection_idx
        self.virtual_muscle = virtual_muscle
        self.activation_function = activation_function
        self.contact_k = contact_k
        self.cavity_radius = cavity_radius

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
        control_points = []
        element_positions = _node_to_element_position(system.position_collection)
        for element_idx, element_control_point_vectors in zip(
            range(
                self.start_element_connection_idx, self.end_element_connection_idx + 1
            ),
            self.vectors_to_control_points_from_rod_elements,
        ):
            for control_point_vector in element_control_point_vectors:
                control_points.append(
                    element_positions[..., element_idx]
                    + (
                        system.director_collection[..., element_idx].T
                        @ control_point_vector
                    )
                )
        control_points = np.array(control_points).T
        activation_value = self.activation_function(time)
        (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        ) = self.virtual_muscle.compute_force(control_points, activation_value)
        element_forces = np.zeros_like(element_positions)
        start_force = current_force_magnitude * start_direction
        end_force = current_force_magnitude * end_direction
        element_forces[..., self.start_element_connection_idx] = start_force
        element_forces[..., self.end_element_connection_idx] = end_force
        contact_forces = self.virtual_muscle.compute_contact_force(
            control_points, self.contact_k, self.cavity_radius
        )
        element_forces += contact_forces
        _elements_to_nodes_inplace(element_forces, system.external_forces)
        start_torque_arm = (
            system.director_collection[..., self.start_element_connection_idx].T
            @ self.vectors_to_control_points_from_rod_elements[0][0]
        )
        system.external_torques[
            ..., self.start_element_connection_idx
        ] += system.director_collection[
            ..., self.start_element_connection_idx
        ] @ np.cross(
            start_torque_arm, start_force
        )
        end_torque_arm = (
            system.director_collection[..., self.end_element_connection_idx].T
            @ self.vectors_to_control_points_from_rod_elements[-1][-1]
        )
        system.external_torques[
            ..., self.end_element_connection_idx
        ] += system.director_collection[
            ..., self.end_element_connection_idx
        ] @ np.cross(
            end_torque_arm, end_force
        )
        self.virtual_muscle.update_callback(time, current_muscle_length, control_points)


class RodVirtualMuscleGroupParallelConnection(NoForces):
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
    distance_function:
        distance between the two points as a function of time
    """

    def __init__(
        self, muscles, elem_idx, vectors_to_control_points, activation_function
    ):
        """
        Parameters
        ----------
        vectors_to_control_points_from_rod_elements : list of n_elem lists containing the vector to control points from rod elements
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
        """
        self.muscles = muscles
        self.n_muscles = len(muscles)
        self.elem_idx = np.hstack(elem_idx)
        self.start_idx = np.zeros(self.n_muscles, dtype=np.int64)
        self.end_idx = np.zeros(self.n_muscles, dtype=np.int64)
        for i, idx in enumerate(elem_idx):
            self.start_idx[i] = self.end_idx[i - 1].copy()
            self.end_idx[i] = self.start_idx[i] + len(idx)
        self.vectors_to_control_points = np.hstack(vectors_to_control_points)
        self.activation_function = activation_function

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
        activation_values = self.activation_function(time)
        (
            control_points,
            vectors_to_control_points_world,
            element_positions,
        ) = self._apply_force_numba_1(
            system.position_collection,
            system.director_collection,
            self.elem_idx,
            self.vectors_to_control_points,
        )
        current_muscle_length = np.zeros(self.n_muscles)
        current_force_magnitude = np.zeros(self.n_muscles)
        start_direction = np.zeros((3, self.n_muscles))
        end_direction = np.zeros((3, self.n_muscles))
        for i in range(self.n_muscles):
            start = self.start_idx[i]
            end = self.end_idx[i]
            (
                current_muscle_length[i],
                current_force_magnitude[i],
                start_direction[:, i],
                end_direction[:, i],
            ) = self.muscles[i].compute_force(
                control_points[:, start:end], activation_values[i]
            )
            self.muscles[i].update_callback(
                time, current_muscle_length[i], control_points[:, start:end]
            )
        self._apply_force_numba_2(
            current_force_magnitude,
            start_direction,
            end_direction,
            element_positions,
            system.director_collection,
            self.elem_idx,
            vectors_to_control_points_world,
            self.n_muscles,
            self.start_idx,
            self.end_idx,
            system.external_forces,
            system.external_torques,
        )

    @njit(cache=True)
    def _apply_force_numba_1(
        position_collection, director_collection, elem_idx, vectors_to_control_points
    ):
        element_positions = _node_to_element_position(position_collection)
        director_transpose = _batch_matrix_transpose(director_collection)
        vectors_to_control_points_world = _batch_matvec(
            director_transpose[..., elem_idx], vectors_to_control_points
        )
        control_points = (
            element_positions[..., elem_idx] + vectors_to_control_points_world
        )
        return (control_points, vectors_to_control_points_world, element_positions)

    @njit(cache=True)
    def _apply_force_numba_2(
        current_force_magnitudes,
        start_directions,
        end_directions,
        element_positions,
        director_collection,
        elem_idx,
        vectors_to_control_points_world,
        n_muscles,
        start_idx,
        end_idx,
        external_forces,
        external_torques,
    ):
        element_forces = np.zeros_like(element_positions)
        for i in prange(n_muscles):
            start = start_idx[i]
            end = end_idx[i]
            distribute_force(
                elem_idx[start],
                elem_idx[end - 1],
                vectors_to_control_points_world[:, start],
                vectors_to_control_points_world[:, end - 1],
                current_force_magnitudes[i],
                start_directions[:, i],
                end_directions[:, i],
                element_forces,
                director_collection,
                external_torques,
            )
        _elements_to_nodes_inplace(element_forces, external_forces)


@njit(cache=True)
def distribute_force(
    start_elem,
    end_elem,
    start_torque_arm,
    end_torque_arm,
    current_force_magnitude,
    start_direction,
    end_direction,
    element_forces,
    director_collection,
    external_torques,
):
    start_force = current_force_magnitude * start_direction
    end_force = current_force_magnitude * end_direction
    element_forces[..., start_elem] += start_force
    element_forces[..., end_elem] += end_force
    external_torques[..., start_elem] += director_collection[
        ..., start_elem
    ] @ np.cross(start_torque_arm, start_force)
    external_torques[..., end_elem] += director_collection[..., end_elem] @ np.cross(
        end_torque_arm, end_force
    )
