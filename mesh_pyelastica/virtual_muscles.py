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
from collections.abc import Callable


@njit(cache=True)
def _compute_length(control_points):
    return _batch_norm(control_points[:, :-1] - control_points[:, 1:]).sum()


@njit(cache=True)
def _compute_force_directions(control_points):
    start_muscle_direction = control_points[:, 1] - control_points[:, 0]
    end_muscle_direction = control_points[:, -2] - control_points[:, -1]
    return (
        start_muscle_direction / (np.linalg.norm(start_muscle_direction) + 1e-14),
        end_muscle_direction / (np.linalg.norm(end_muscle_direction) + 1e-14),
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
    start_direction, end_direction = _compute_force_directions(control_points)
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
    """
    This class represents a muscle with configurable passive and active
    force-length behavior. The muscle is modeled as a constant-volume actuator,
    allowing its radius to change as its length changes. It also provides
    utilities for computing endpoint forces, radial contact forces, and
    recording simulation data for post-processing.

    Parameters
    ----------
    passive_length : float
        Rest length of the passive muscle (zero activation).
    active_length : float
        Rest length of the fully activated muscle.
    radius : float
        Initial muscle radius.
    passive_force : callable
        Function defining the passive force-length relationship. Must have
        the signature

            passive_force(change_in_length)

        where ``change_in_length`` is the difference between the current
        muscle length and the passive rest length.
    active_force : callable
        Function defining the active force-length relationship. Must have
        the signature

            active_force(change_in_length)

    step_skip : int
        Number of simulation steps between callback recordings.

    Notes
    -----
    By default,

    * The muscle rest length is linearly interpolated between
      ``passive_length`` and ``active_length`` according to the activation
      value.
    * The muscle force is linearly interpolated between the passive and
      active force models.

    Both behaviors can be customized by assigning new
    ``rest_length_function`` and ``forcing_function``.
    """

    def __init__(
        self,
        passive_length: np.float64,
        active_length: np.float64,
        radius: np.float64,
        passive_force: Callable,
        active_force: Callable,
        step_skip: int,
    ):
        """
        Initialize a virtual muscle.

        Parameters
        ----------
        passive_length : float
            Passive (unactuated) rest length.
        active_length : float
            Fully activated rest length.
        radius : float
            Initial muscle radius.
        passive_force : callable
            Passive force-length function.
        active_force : callable
            Active force-length function.
        step_skip : int
            Callback recording interval.
        """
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
        """
        Callable used to compute the current muscle rest length.

        Returns
        -------
        callable
            Function with signature

                f(passive_length, active_length, activation_value)

            returning the current rest length.
        """
        return self._rest_length_function

    @rest_length_function.setter
    def rest_length_function(self, value):
        """
        Set the muscle rest-length interpolation function.

        Parameters
        ----------
        value : callable
            Function with signature

                f(passive_length, active_length, activation_value)

            returning the desired rest length.
        """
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
        """
        Reset the rest-length function to the default linear interpolation.
        """
        self._rest_length_function = linear_interp

    @property
    def forcing_function(self):
        """
        Callable used to compute muscle force.

        Returns
        -------
        callable
            Function with signature

                f(change_in_length, activation_value)

            returning the scalar muscle force.
        """
        return self._forcing_function

    @forcing_function.setter
    def forcing_function(self, value):
        """
        Set the muscle force model.

        Parameters
        ----------
        value : callable
            Function with signature

                f(change_in_length, activation_value)

            returning the scalar muscle force.
        """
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
        """
        Reset the force model to the default interpolation between passive
        and active force curves.
        """
        self._forcing_function = lambda x, activation_value: linear_interp(
            self.passive_force(x), self.active_force(x), activation_value
        )

    @staticmethod
    def compute_length(control_points):
        """
        Compute the muscle centerline length.

        Parameters
        ----------
        control_points : ndarray, shape (3, N)
            Muscle control points.

        Returns
        -------
        float
            Total muscle length.
        """
        return _compute_length(control_points)

    def compute_radius(self, current_length):
        """
        Compute the current muscle radius assuming constant volume.

        Parameters
        ----------
        current_length : float
            Current muscle length.

        Returns
        -------
        float
            Updated muscle radius.
        """
        return np.sqrt(self.volume / (np.pi * current_length))

    @staticmethod
    def compute_force_directions(control_points):
        """
        Compute endpoint force directions.

        Parameters
        ----------
        control_points : ndarray, shape (3, N)
            Muscle control points.

        Returns
        -------
        tuple
            Tuple containing

            - start_direction : ndarray, shape (3,)
            - end_direction : ndarray, shape (3,)

            Unit vectors describing the force directions at the two muscle
            attachment points.
        """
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
        """
        Create a copy of the muscle.

        Returns
        -------
        VirtualMuscle
            Independent copy with identical parameters and custom force/rest
            length functions.
        """
        new_muscle.rest_length_function = self.rest_length_function
        new_muscle.forcing_function = self.forcing_function
        return new_muscle

    def update_callback(self, time, current_muscle_length, control_points):
        """
        Record muscle state for post-processing.

        Parameters
        ----------
        time : float
            Simulation time.
        current_muscle_length : float
            Current muscle length.
        control_points : ndarray, shape (3, N)
            Current muscle control points.
        """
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
        """
        Compute the muscle endpoint forces.

        Parameters
        ----------
        control_points : ndarray, shape (3, N)
            Muscle control points.
        activation_value : float
            Muscle activation level, typically between 0 and 1.

        Returns
        -------
        tuple
            Tuple containing

            - current_muscle_length : float
            - current_force_magnitude : float
            - start_direction : ndarray, shape (3,)
            - end_direction : ndarray, shape (3,)

            The force applied at each attachment point is

            ``force = current_force_magnitude * direction``.
        """
        current_muscle_length = self.compute_length(control_points)
        current_rest_length = self.rest_length_function(
            self.passive_length, self.active_length, activation_value
        )
        current_force_magnitude = self.forcing_function(
            current_muscle_length - current_rest_length, activation_value
        )
        start_direction, end_direction = self.compute_force_directions(control_points)
        return (
            current_muscle_length,
            current_force_magnitude,
            start_direction,
            end_direction,
        )

    @staticmethod
    def compute_radial_distance(control_points):
        """
        Compute the radial distance of the muscle from its reference axis.

        Parameters
        ----------
        control_points : ndarray, shape (3, N)

        Returns
        -------
        tuple
            Tuple containing

            - radial_distance : float
            - unit_radial_vec : ndarray, shape (3,)

            Radial distance and outward unit radial direction.
        """
        return _compute_radial_distance(control_points)

    def compute_contact_force(self, control_points, contact_k, cavity_radius):
        """
        Compute the contact force between the muscle and a cylindrical cavity.

        Contact is modeled as a linear penalty force that activates only when
        the muscle extends beyond the cavity radius.

        Parameters
        ----------
        control_points : ndarray, shape (3, N)
            Muscle control points.
        contact_k : float
            Contact stiffness coefficient.
        cavity_radius : float
            Radius of the enclosing cavity.

        Returns
        -------
        ndarray, shape (3,)
            Contact force acting on the muscle.
        """
        radial_distance, unit_radial_vec = self.compute_radial_distance(control_points)
        return (
            contact_k * np.minimum(cavity_radius - radial_distance, 0) * unit_radial_vec
        )


class RigidBodyRigidBodyVirtualMuscleConnection(FreeJoint):
    """
    This class creates a virtual muscle between two rigid bodies using two control points offset from
    the center of mass of each of the rigid bodies. The forces on the two rigid bodies are
    based on the given virtual muscle, activation function, and distance between defined control points.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        Virtual muscle class instance
    vector_to_point_from_system_one_CoM : numpy array (3,)
        Vector to control point with respect to the first rigid body's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to control point with respect to the second rigid body's center of mass in body frame.
    activation_function: callable
        Virtual muscle state as function of time (should be return 1 value)
    nu: float
        Damping coefficient of the muscle.
    """

    def __init__(
        self,
        virtual_muscle: VirtualMuscle,
        vector_to_point_from_system_one_CoM: np.ndarray,
        vector_to_point_from_system_two_CoM: np.ndarray,
        activation_function: Callable,
        nu: np.float64 = np.float64(0.0),
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            Virtual muscle class instance
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to control point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to control point with respect to the second rigid body's center of mass in body frame.
        activation_function: callable
            Virtual muscle state as function of time (should be return 1 value)
        nu: float
            Damping coefficient of the muscle.

        """
        if not isinstance(virtual_muscle, VirtualMuscle):
            raise TypeError(
                "virtual_muscle must be an instance of the VirtualMuscle class"
            )
        self.virtual_muscle = virtual_muscle
        if not isinstance(vector_to_point_from_system_one_CoM, np.ndarray):
            raise TypeError("vector_to_point_from_system_one_CoM must be a numpy array")
        if not (vector_to_point_from_system_one_CoM.shape) == (3,):
            raise ValueError(
                f"vector_to_point_from_system_one_CoM must have shape (3,) but has shape {vector_to_point_from_system_one_CoM.shape}"
            )
        self.vector_to_point_from_system_one_CoM = vector_to_point_from_system_one_CoM
        if not isinstance(vector_to_point_from_system_two_CoM, np.ndarray):
            raise TypeError("vector_to_point_from_system_two_CoM must be a numpy array")
        if not (vector_to_point_from_system_two_CoM.shape) == (3,):
            raise ValueError(
                f"vector_to_point_from_system_two_CoM must have shape (3,) but has shape {vector_to_point_from_system_two_CoM.shape}"
            )
        self.vector_to_point_from_system_two_CoM = vector_to_point_from_system_two_CoM
        if not callable(activation_function):
            raise TypeError("activation must be callable")
        try:
            inspect.signature(activation_function).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("activation function must take one argument time")
        self.activation_function = activation_function
        if not isinstance(nu, Real):
            raise TypeError("Damping constant nu must be a real number")
        if nu < 0:
            raise ValueError("Damping constant nu must be a non negative number")
        self.nu = nu

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        """
        Apply muscle forces to the connected objects.

        Parameters
        ----------
        system_one : object
            rigid-body object
        system_two : object
            rigid-body object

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
    This class creates a virtual muscle between N rigid bodies using N control points offset from
    the center of mass of each of the rigid bodies. The forces on the first and last rigid bodies are
    based on the given virtual muscle, activation function, and total distance between defined control points.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        Virtual muscle class instance
    vectors_to_point_from_system_CoM : numpy array (3,N)
        Vectors to control points with respect to the each rigid body's center of mass in body frame.
    activation_function: callable
        Virtual muscle state as function of time (should be return 1 value)
    nu: float
        Damping coefficient of the muscle.
    """

    def __init__(
        self,
        virtual_muscle: VirtualMuscle,
        vectors_to_point_from_system_CoM: np.ndarray,
        activation_function: Callable,
        nu: np.float64 = np.float64(0.0),
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            Virtual muscle class instance
        vectors_to_point_from_system_CoM : numpy array (3,N)
            Vectors to control points with respect to the each rigid body's center of mass in body frame.
        activation_function: callable
            Virtual muscle state as function of time (should be return 1 value)
        nu: float
            Damping coefficient of the muscle.

        """
        if not isinstance(virtual_muscle, VirtualMuscle):
            raise TypeError(
                "virtual_muscle must be an instance of the VirtualMuscle class"
            )
        self.virtual_muscle = virtual_muscle
        if not isinstance(vectors_to_point_from_system_CoM, np.ndarray):
            raise TypeError("vectors_to_point_from_system_CoM must be a numpy array")
        if not (vectors_to_point_from_system_CoM.shape[0]) == 3:
            raise ValueError(
                f"vector_to_point_from_system_one_CoM must have shape (3,N) but has shape {vectors_to_point_from_system_CoM.shape}"
            )
        self.vectors_to_point_from_system_CoM = vectors_to_point_from_system_CoM

        if not callable(activation_function):
            raise TypeError("activation must be callable")
        try:
            inspect.signature(activation_function).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("activation function must take one argument time")
        self.activation_function = activation_function
        if not isinstance(nu, Real):
            raise TypeError("Damping constant nu must be a real number")
        if nu < 0:
            raise ValueError("Damping constant nu must be a non negative number")
        self.nu = nu

    def apply_interaction(self, time, **kwargs):
        """
        Apply muscle force to the connected objects.

        Parameters
        ----------
        systems : object
            rigid-body object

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
    This class creates a virtual muscle between a rigid body and the world using two control points, one offset from
    the center of mass of the rigid body and the other one at a fixed world position. The forces on rigid body are
    based on the given virtual muscle, activation function, and distance between defined control points.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        Virtual muscle class instance
    vector_to_point_from_CoM : numpy array (3,)
        Vector to control point with respect to the rigid body's center of mass in body frame.
    point_position : numpy array (3,)
        Vector to second control point in world frame.
    activation_function: callable
        Virtual muscle state as function of time (should be return 1 value)
    nu: float
        Damping coefficient of the muscle.
    point_velocity: numpy array (3,)
        Second control point velocity in world frame.
    """

    def __init__(
        self,
        virtual_muscle: VirtualMuscle,
        vector_to_point_from_CoM: np.ndarray,
        point_position: np.ndarray,
        activation_function: Callable,
        nu: np.float64 = np.float64(0.0),
        point_velocity: np.ndarray = np.zeros(3),
    ):
        """
        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            Virtual muscle class instance
        vector_to_point_from_CoM : numpy array (3,)
            Vector to control point with respect to the rigid body's center of mass in body frame.
        point_position : numpy array (3,)
            Vector to second control point in world frame.
        activation_function: callable
            Virtual muscle state as function of time (should be return 1 value)
        nu: float
            Damping coefficient of the muscle.
        point_velocity: numpy array (3,)
            Second control point velocity in world frame.
        """
        if not isinstance(virtual_muscle, VirtualMuscle):
            raise TypeError(
                "virtual_muscle must be an instance of the VirtualMuscle class"
            )
        self.virtual_muscle = virtual_muscle
        if not isinstance(vector_to_point_from_CoM, np.ndarray):
            raise TypeError("vector_to_point_from_CoM must be a numpy array")
        if not (vector_to_point_from_CoM.shape) == (3,):
            raise ValueError(
                f"vector_to_point_from_CoM must have shape (3,) but has shape {vector_to_point_from_CoM.shape}"
            )
        self.vector_to_point_from_CoM = vector_to_point_from_CoM
        if not isinstance(point_position, np.ndarray):
            raise TypeError("point_position must be a numpy array")
        if not (point_position.shape) == (3,):
            raise ValueError(
                f"point_position must have shape (3,) but has shape {point_position.shape}"
            )
        self.point_position = point_position
        if not callable(activation_function):
            raise TypeError("activation must be callable")
        try:
            inspect.signature(activation_function).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("activation function must take one argument time")
        self.activation_function = activation_function
        if not isinstance(nu, Real):
            raise TypeError("Damping constant nu must be a real number")
        if nu < 0:
            raise ValueError("Damping constant nu must be a non negative number")
        self.nu = nu
        if not isinstance(point_velocity, np.ndarray):
            raise TypeError("point_velocity must be a numpy array")
        if not (point_velocity.shape) == (3,):
            raise ValueError(
                f"point_velocity must have shape (3,) but has shape {point_velocity.shape}"
            )
        self.point_velocity = point_velocity

    def apply_forces(self, system, time):
        """
        Apply force to the connected rigid body object.

        Parameters
        ----------
        system : object
            rigid-body object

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
    This class creates a virtual muscle between two rod elements using two control points offset from
    the center of mass of each of element. The forces on the two rod elements are
    based on the given virtual muscle, activation function, and distance between defined control points.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        Virtual muscle class instance
    vector_to_point_from_system_one_CoM : numpy array (3,)
        Vector to control point with respect to the first rigid body's center of mass in body frame.
    vector_to_point_from_system_two_CoM : numpy array (3,)
        Vector to control point with respect to the second rigid body's center of mass in body frame.
    activation_function: callable
        Virtual muscle state as function of time (should be return 1 value)
    nu: float
        Damping coefficient of the muscle.
    """

    def __init__(
        self,
        virtual_muscle: VirtualMuscle,
        vector_to_point_from_system_one_CoM: np.ndarray,
        vector_to_point_from_system_two_CoM: np.ndarray,
        activation_function: Callable,
        nu: np.float64 = np.float64(0.0),
    ):
        """

        Parameters
        ----------
        virtual_muscle: VirtualMuscle
            Virtual muscle class instance
        vector_to_point_from_system_one_CoM : numpy array (3,)
            Vector to control point with respect to the first rigid body's center of mass in body frame.
        vector_to_point_from_system_two_CoM : numpy array (3,)
            Vector to control point with respect to the second rigid body's center of mass in body frame.
        activation_function: callable
            Virtual muscle state as function of time (should be return 1 value)
        nu: float
            Damping coefficient of the muscle.

        """
        if not isinstance(virtual_muscle, VirtualMuscle):
            raise TypeError(
                "virtual_muscle must be an instance of the VirtualMuscle class"
            )
        self.virtual_muscle = virtual_muscle
        if not isinstance(vector_to_point_from_system_one_CoM, np.ndarray):
            raise TypeError("vector_to_point_from_system_one_CoM must be a numpy array")
        if not (vector_to_point_from_system_one_CoM.shape) == (3,):
            raise ValueError(
                f"vector_to_point_from_system_one_CoM must have shape (3,) but has shape {vector_to_point_from_system_one_CoM.shape}"
            )
        self.vector_to_point_from_system_one_CoM = vector_to_point_from_system_one_CoM
        if not isinstance(vector_to_point_from_system_two_CoM, np.ndarray):
            raise TypeError("vector_to_point_from_system_two_CoM must be a numpy array")
        if not (vector_to_point_from_system_two_CoM.shape) == (3,):
            raise ValueError(
                f"vector_to_point_from_system_two_CoM must have shape (3,) but has shape {vector_to_point_from_system_two_CoM.shape}"
            )
        self.vector_to_point_from_system_two_CoM = vector_to_point_from_system_two_CoM
        if not callable(activation_function):
            raise TypeError("activation must be callable")
        try:
            inspect.signature(activation_function).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("activation function must take one argument time")
        self.activation_function = activation_function
        if not isinstance(nu, Real):
            raise TypeError("Damping constant nu must be a real number")
        if nu < 0:
            raise ValueError("Damping constant nu must be a non negative number")
        self.nu = nu

    def apply_forces(self, system_one, index_one, system_two, index_two, time):
        """
        Apply muscles forces to the connected elements.

        Parameters
        ----------
        system_one : object
            rod object
        system_two : object
            rod object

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
    This class creates a virtual muscle along rod element using control points offset from
    the center of mass of each of element. The forces on the first and last rod elements are
    based on the given virtual muscle, activation function, and distance between defined control points.


    Attributes
    ----------
    virtual_muscle: VirtualMuscle
        Virtual muscle class instance
    start_element_connection_idx : int
        index of the first element connected to the muscle.
    start_element_connection_idx : int
        index of the last element connected to the muscle.
    vectors_to_control_points_from_rod_elements : list of n_elem lists containing the m vectors to control points from rod elements
            Vector to connection point on the rigid body with respect to rigid body center of mass in body frame.
    activation_function: callable
        Virtual muscle state as function of time (should be return 1 value)
    contact_k: float
        Contact constant assuming the muscle is in a cavity in the rod.
    cavity_radius: float
        Cavity radius assuming the muscle is in a cavity in the rod.
    press_on_rod: bool
        Whether the muscle also presses on the rod where its path bends, like a
        tendon that slides in the rod without friction. Its forces and torques on
        the rod then add up to zero. By default it only pulls at its two ends.
    """

    def __init__(
        self,
        virtual_muscle: VirtualMuscle,
        start_element_connection_idx: int,
        end_element_connection_idx: int,
        vectors_to_control_points_from_rod_elements: list[list[np.ndarray]],
        activation_function: Callable,
        contact_k: np.float64 = np.float64(0),
        cavity_radius: np.float64 = np.float64(1),
        press_on_rod: bool = False,
    ):
        """
        Parameters
        ----------

        """

        if not isinstance(virtual_muscle, VirtualMuscle):
            raise TypeError(
                "virtual_muscle must be an instance of the VirtualMuscle class"
            )
        self.virtual_muscle = virtual_muscle

        if not isinstance(start_element_connection_idx, int):
            raise TypeError("start_element_connection_idx must be an integer")
        if not start_element_connection_idx >= 0:
            raise ValueError("start_element_connection_idx must be non negative")
        self.start_element_connection_idx = start_element_connection_idx

        if not isinstance(end_element_connection_idx, int):
            raise TypeError("end_element_connection_idx must be an integer")
        if not end_element_connection_idx >= 0:
            raise ValueError("end_element_connection_idx must be non negative")
        self.end_element_connection_idx = end_element_connection_idx

        _check_control_points_of_rod_elements(
            vectors_to_control_points_from_rod_elements
        )
        self.vectors_to_control_points_from_rod_elements = (
            vectors_to_control_points_from_rod_elements
        )

        if not callable(activation_function):
            raise TypeError("activation must be callable")
        try:
            inspect.signature(activation_function).bind(None)
        except (TypeError, ValueError):
            # ValueError handles non-callable objects passed to inspect.signature
            raise ValueError("activation function must take one argument time")
        self.activation_function = activation_function
        if not isinstance(contact_k, Real):
            raise TypeError("contact_k must be a real number")
        if contact_k < 0:
            raise ValueError("contact_k must be a non negative number")
        self.contact_k = contact_k
        if not isinstance(cavity_radius, Real):
            raise TypeError("cavity_radius must be a real number")
        if cavity_radius <= 0:
            raise ValueError("cavity_radius must be a positive number")
        self.cavity_radius = cavity_radius
        if not isinstance(press_on_rod, bool):
            raise TypeError("press_on_rod must be True or False")
        self.press_on_rod = press_on_rod

    def apply_forces(self, system, time):
        """
        Apply muscle forces to rod object.

        Parameters
        ----------
        system : object
            rod object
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
        if self.press_on_rod:
            control_point_elements = np.concatenate(
                [
                    np.full(len(vectors), element_idx)
                    for element_idx, vectors in enumerate(
                        self.vectors_to_control_points_from_rod_elements,
                        self.start_element_connection_idx,
                    )
                ]
            )
            _apply_pressing_forces(
                np.array([current_force_magnitude], dtype=np.float64),
                control_points,
                element_positions,
                system.director_collection,
                control_point_elements,
                np.array([0]),
                np.array([control_points.shape[1]]),
                system.external_forces,
                system.external_torques,
            )
        self.virtual_muscle.update_callback(time, current_muscle_length, control_points)


class RodVirtualMuscleGroupParallelConnection(NoForces):
    """
    Apply multiple virtual muscles to a Cosserat rod in parallel.

    This class efficiently evaluates a collection of :class:`VirtualMuscle`
    objects and applies their forces and torques to a rod. Each muscle is
    attached to one or more rod elements through user-defined control points
    specified by local offsets from the element centers.

    During each simulation step:

    1. Control points are computed from the rod configuration.
    2. Each muscle computes its current length and tensile force.
    3. Muscle forces are distributed to the rod as external forces and torques.

    Parameters
    ----------
    muscles : list[VirtualMuscle]
        List of virtual muscle objects. Each muscle is responsible for
        computing its own force magnitude from the current control point
        positions and activation value.

    elem_idx : list[array_like]
        List containing the rod element indices associated with each muscle.

        - A muscle spanning two cylinders typically contains two indices
          (e.g. ``[0, 5]``).
        - A spine muscle spanning the entire arm may contain many indices.

        The length of each array determines the number of control points
        supplied to the corresponding muscle.

    vectors_to_control_points : list[(3, N) ndarray]
        Local vectors from each element center to the corresponding muscle
        control points, expressed in the element reference frame.

        Each entry must have shape ``(3, len(elem_idx[i]))``.

        For example

        * a centered spine muscle uses zero vectors;
        * bending muscles use radial offsets from the rod centerline.

    activation_function : Callable
        Function with signature

        ``activation_function(time) -> ndarray``

        returning one activation value for every muscle in ``muscles``.
        The returned array must have length ``len(muscles)``.

    press_on_rod : bool
        Whether the muscles also press on the rod where their paths bend, like
        tendons that slide in the rod without friction. The forces and torques of
        each muscle on the rod then add up to zero. By default muscles only pull
        at their first and last control points.

    Notes
    -----
    The ordering of

    * ``muscles``,
    * ``elem_idx``,
    * ``vectors_to_control_points``,

    must be identical so that entry ``i`` of each list describes the same
    virtual muscle.

    In the typical usage

    - the first muscle is a spine muscle spanning the full arm;
    - the remaining muscles connect adjacent cylinders and are positioned
      around the arm circumference.
    """

    def __init__(
        self,
        muscles: list[VirtualMuscle],
        elem_idx,
        vectors_to_control_points,
        activation_function: Callable,
        press_on_rod: bool = False,
    ):
        if not isinstance(muscles, list):
            raise TypeError("muscles must be a list of VirtualMuscle instances")
        if len(muscles) == 0:
            raise ValueError("muscles cannot be empty")
        for muscle in muscles:
            if not isinstance(muscle, VirtualMuscle):
                raise TypeError(
                    "every element in muscles must be an instance of the VirtualMuscle class"
                )
        self.muscles = muscles
        self.n_muscles = len(muscles)

        if not isinstance(elem_idx, list):
            raise TypeError("elem_idx must be a list")
        if len(elem_idx) != self.n_muscles:
            raise ValueError("elem_idx must have the same length as muscles")

        _check_element_indices(elem_idx)

        if not isinstance(vectors_to_control_points, list):
            raise TypeError("vectors_to_control_points must be a list")
        if len(vectors_to_control_points) != self.n_muscles:
            raise ValueError(
                "vectors_to_control_points must have the same length as muscles"
            )

        _check_control_points(vectors_to_control_points, elem_idx)

        if not callable(activation_function):
            raise TypeError("activation_function must be callable")
        try:
            inspect.signature(activation_function).bind(None)
        except (TypeError, ValueError):
            raise ValueError("activation_function must take one argument, time")

        self.elem_idx = np.hstack(elem_idx)

        self.start_idx = np.zeros(self.n_muscles, dtype=np.int64)
        self.end_idx = np.zeros(self.n_muscles, dtype=np.int64)
        for i, idx in enumerate(elem_idx):
            if i > 0:
                self.start_idx[i] = self.end_idx[i - 1]
            self.end_idx[i] = self.start_idx[i] + len(idx)

        self.vectors_to_control_points = np.hstack(vectors_to_control_points)
        self.activation_function = activation_function
        if not isinstance(press_on_rod, bool):
            raise TypeError("press_on_rod must be True or False")
        self.press_on_rod = press_on_rod

    def apply_forces(self, system, time):
        """
        Compute and apply all virtual muscle forces.

        Parameters
        ----------
        system : CosseratRod
            Rod receiving the muscle forces.

        time : float
            Current simulation time.

        Notes
        -----
        The procedure performed each timestep is

        1. Evaluate the activation function.
        2. Compute the world-space locations of every muscle control point.
        3. Evaluate each virtual muscle to obtain
           - current muscle length,
           - force magnitude,
           - force directions at both ends.
        4. Update each muscle's callback.
        5. Distribute the resulting forces and torques onto the rod.
        """
        activation_values = self.activation_function(time)
        (
            control_points,
            vectors_to_control_points_world,
            element_positions,
        ) = _apply_force_numba_1(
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
        _apply_force_numba_2(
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
        if self.press_on_rod:
            _apply_pressing_forces(
                current_force_magnitude,
                control_points,
                element_positions,
                system.director_collection,
                self.elem_idx,
                self.start_idx,
                self.end_idx,
                system.external_forces,
                system.external_torques,
            )


@njit(cache=True)
def _apply_pressing_forces(
    current_force_magnitudes,
    control_points,
    element_positions,
    director_collection,
    elem_idx,
    start_idx,
    end_idx,
    external_forces,
    external_torques,
):
    """
    Press on the rod at the control points between the two ends of each muscle.

    A muscle has the same tension along its whole path. At a control point it pulls
    toward the next one and toward the previous one, so if the path is straight there
    the two pulls cancel, and if it bends they add up to a force to the inside of the
    bend. Together with the pulls at its ends, this is the force of a tendon that
    slides without friction.

    Parameters
    ----------
    current_force_magnitudes : (n_muscles,) ndarray
        Tensile force generated by each muscle.

    control_points : (3, n_control_points) ndarray
        World-space muscle control point positions.

    element_positions : (3, n_elements) ndarray
        Rod element center positions.

    director_collection : (3, 3, n_elements) ndarray
        Rod directors.

    elem_idx : (n_control_points,) ndarray
        Element index of every control point.

    start_idx, end_idx : (n_muscles,) ndarray
        Indices into the control-point arrays defining the control points
        belonging to each muscle.

    external_forces : (3, n_nodes) ndarray
        Node forces to be updated in-place.

    external_torques : (3, n_elements) ndarray
        Element torques to be updated in-place.
    """
    element_forces = np.zeros_like(element_positions)
    for i in range(len(start_idx)):
        for j in range(start_idx[i] + 1, end_idx[i] - 1):
            from_previous, from_next = _compute_force_directions(
                control_points[:, j - 1 : j + 2]
            )
            # These point from the neighbors to this control point
            force = -current_force_magnitudes[i] * (from_previous + from_next)
            elem = elem_idx[j]
            element_forces[:, elem] += force
            torque = np.cross(control_points[:, j] - element_positions[:, elem], force)
            for k in range(3):
                external_torques[k, elem] += (
                    director_collection[k, :, elem] * torque
                ).sum()
    _elements_to_nodes_inplace(element_forces, external_forces)


@njit(cache=True)
def _apply_force_numba_1(
    position_collection, director_collection, elem_idx, vectors_to_control_points
):
    """
    Compute world-space control point locations.

    Parameters
    ----------
    position_collection : (3, n_nodes) ndarray
        Rod node positions.

    director_collection : (3, 3, n_elements) ndarray
        Rod directors.

    elem_idx : (n_control_points,) ndarray
        Flattened element indices corresponding to every control point.

    vectors_to_control_points : (3, n_control_points) ndarray
        Local offsets from each element center to its control point.

    Returns
    -------
    control_points : (3, n_control_points) ndarray
        World-space muscle control point positions.

    vectors_to_control_points_world : (3, n_control_points) ndarray
        Offset vectors expressed in the world frame.

    element_positions : (3, n_elements) ndarray
        Element center positions.
    """
    element_positions = _node_to_element_position(position_collection)
    director_transpose = _batch_matrix_transpose(director_collection)
    vectors_to_control_points_world = _batch_matvec(
        director_transpose[..., elem_idx], vectors_to_control_points
    )
    control_points = element_positions[..., elem_idx] + vectors_to_control_points_world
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
    """
    Distribute muscle forces to the rod.

    Each muscle contributes a tensile force at its first and last control
    points together with the corresponding moments generated by the offset
    between the control point and the element center.

    Parameters
    ----------
    current_force_magnitudes : (n_muscles,) ndarray
        Tensile force generated by each muscle.

    start_directions : (3, n_muscles) ndarray
        Force directions at the first control point of each muscle.

    end_directions : (3, n_muscles) ndarray
        Force directions at the last control point of each muscle.

    element_positions : (3, n_elements) ndarray
        Rod element center positions.

    director_collection : (3, 3, n_elements) ndarray
        Rod directors.

    elem_idx : ndarray
        Flattened element indices for all control points.

    vectors_to_control_points_world : ndarray
        World-space torque arms for all control points.

    n_muscles : int
        Number of muscles.

    start_idx, end_idx : (n_muscles,) ndarray
        Indices into the flattened control-point arrays defining the
        control points belonging to each muscle.

    external_forces : (3, n_nodes) ndarray
        Node forces to be updated in-place.

    external_torques : (3, n_elements) ndarray
        Element torques to be updated in-place.
    """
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
    """
    Apply the endpoint forces of a single virtual muscle.

    The muscle is modeled as applying equal tensile forces at its first and
    last control points. Because the control points may be offset from the rod
    centerline, corresponding torques are generated using

    ``tau = r × F``.

    Parameters
    ----------
    start_elem : int
        Element index of the first control point.

    end_elem : int
        Element index of the last control point.

    start_torque_arm : (3,) ndarray
        World-space vector from the start element center to its control point.

    end_torque_arm : (3,) ndarray
        World-space vector from the end element center to its control point.

    current_force_magnitude : float
        Muscle tensile force magnitude.

    start_direction : (3,) ndarray
        Unit force direction at the first control point.

    end_direction : (3,) ndarray
        Unit force direction at the last control point.

    element_forces : (3, n_elements) ndarray
        Element forces accumulated in-place.

    director_collection : (3, 3, n_elements) ndarray
        Rod directors.

    external_torques : (3, n_elements) ndarray
        Element torques accumulated in-place.
    """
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


def _check_control_points_of_rod_elements(vectors_to_control_points_from_rod_elements):
    """Raise an error unless this is a list with a list of vectors for each element."""
    if not isinstance(vectors_to_control_points_from_rod_elements, list):
        raise TypeError("vectors_to_control_points_from_rod_elements must be a list")
    for element in vectors_to_control_points_from_rod_elements:
        if not isinstance(element, list):
            raise TypeError(
                "every element in vectors_to_control_points_from_rod_elements must be a list"
            )
        for control_point in element:
            if not isinstance(control_point, np.ndarray):
                raise TypeError(
                    "every vector to control point in every list in vectors_to_control_points_from_rod_elements"
                    " must be a numpy array"
                )
            if not control_point.shape == (3,):
                raise ValueError(
                    "every vector to control point in every list in vectors_to_control_points_from_rod_elements"
                    " must have shape (3,)"
                )


def _check_element_indices(elem_idx):
    """Raise an error unless every muscle has a 1D array of element indices."""
    for idx in elem_idx:
        if not isinstance(idx, np.ndarray):
            raise TypeError("every element in elem_idx must be a numpy array")
        if idx.ndim != 1:
            raise ValueError(
                "every element in elem_idx must be a one-dimensional array"
            )
        if len(idx) == 0:
            raise ValueError(
                "every element in elem_idx must contain at least one element index"
            )
        if not np.issubdtype(idx.dtype, np.integer):
            raise TypeError("every element in elem_idx must contain integer indices")
        if np.any(idx < 0):
            raise ValueError("element indices must be non-negative")


def _check_control_points(vectors_to_control_points, elem_idx):
    """Raise an error unless every muscle has a (3, N) array for its N elements."""
    for i, vectors in enumerate(vectors_to_control_points):
        if not isinstance(vectors, np.ndarray):
            raise TypeError(
                "every element in vectors_to_control_points must be a numpy array"
            )
        if vectors.ndim != 2:
            raise ValueError(
                "every element in vectors_to_control_points must be a two-dimensional array"
            )
        if vectors.shape[0] != 3:
            raise ValueError(
                "every element in vectors_to_control_points must have shape (3, N)"
            )
        if vectors.shape[1] != len(elem_idx[i]):
            raise ValueError(
                "each vectors_to_control_points array must have one control point for every corresponding element index"
            )
