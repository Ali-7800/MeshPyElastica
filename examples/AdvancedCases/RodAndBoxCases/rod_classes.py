from typing import TypeAlias, Callable, cast
import numpy as np
from numba import njit
from numpy.typing import NDArray
from elastica.typing import RodType
from elastica.external_forces import NoForces
from elastica.callback_functions import CallBackBaseClass
from mesh_pyelastica.rigid_body_connection import RodRigidBodyFixedJoint
from numba import njit
from elastica.contact_utils import _node_to_element_position

Position: TypeAlias = NDArray[np.float64]  # vector (3)
Orientation: TypeAlias = NDArray[np.float64]  # SO3 matrix (3, 3)
Pose: TypeAlias = tuple[Position, Orientation]


class TargetPoseProportionalControl(NoForces):
    """
    This class applies directional forces on the end node towards a sequence of targets.
    """

    def __init__(
        self,
        elem_index: int,
        p_linear_value: float,
        p_angular_value: float,
        target: Pose | Callable[[float, RodType], Pose],
        ramp_up_time: float = 1.0,
    ) -> None:
        """

        Parameters
        ----------
        elem_index: int
            index of the element to apply the force
        p_linear_value: float
            proportional linear gain
        p_angular_value: float
            proportional angular gain
        target: Pose | Callable[[float, RodType], Pose]
            Target position and orientation.
            array (3,) containing data with 'float' type, or a function that returns the target Pose
            given time and rod.
        ramp_up_time: float
            Applied forces are ramped up until ramp up time.
        """
        super().__init__()
        assert ramp_up_time > 0.0
        self.elem_index = elem_index
        self.linear_gain = p_linear_value
        self.angular_gain = p_angular_value
        self.ramp_up_time = ramp_up_time

        self.target: Callable[[float, RodType], Pose]
        if callable(target):
            self.target = target
        else:
            self.target = cast(Callable[[float, RodType], Pose], lambda t, _: target)

    def apply_forces(self, system: RodType, time: float = 0.0) -> None:
        target_position, target_orientation = self.target(time, system)

        self.compute_node_force(
            system.external_forces,
            system.external_torques,
            system.position_collection,
            system.director_collection,
            self.linear_gain,
            self.angular_gain,
            time,
            self.ramp_up_time,
            target_position,
            target_orientation,
            self.elem_index,
        )

    @staticmethod
    @njit(cache=True)  # type: ignore
    def compute_node_force(
        external_forces: NDArray[np.float64],
        external_torques: NDArray[np.float64],
        positions: NDArray[np.float64],
        orientations: NDArray[np.float64],
        linear_gain: float,
        angular_gain: float,
        time: float,
        ramp_up_time: float,
        target_position: NDArray[np.float64],
        target_orientation: NDArray[np.float64],
        index: int,
    ) -> None:
        factor = min(1.0, time / ramp_up_time)

        # Linear
        position = 0.5 * (positions[..., index] + positions[..., index + 1])
        force = target_position - position
        external_forces[..., index] += 0.5 * linear_gain * factor * force
        external_forces[..., index + 1] += 0.5 * linear_gain * factor * force

        # Angular
        orientation = orientations[..., index]
        rotation = orientation.T @ target_orientation
        angle = np.arccos((np.trace(rotation) - 1) / 2 - 1e-10)
        vector = (1.0 / (2 * np.sin(angle) + 1e-14)) * np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
        torque = factor * angular_gain * angle * vector

        external_torques[..., index] -= orientation @ torque


# Add callback functions for plotting position of the rod later on
class ArmCallBack(CallBackBaseClass):
    """ """

    def __init__(
        self, step_skip: int, callback_params: dict, marker_callback_params: dict
    ):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params
        self.marker_callback_params = marker_callback_params

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["radius"].append(system.radius.copy())
            self.marker_callback_params["time"].append(time)
            self.marker_callback_params["radius"].append(
                0.02 * np.ones_like(system.radius.copy()[:-1])
            )
            self.marker_callback_params["position"].append(
                _node_to_element_position(system.position_collection.copy())
                - system.radius.copy() * system.director_collection[0, :, :]
            )
            return


class RodRigidBodyActivatableJoint(RodRigidBodyFixedJoint):
    """
    The fixed joint class restricts the relative movement and rotation
    between a rod element and a rigid body by applying restoring forces and torques when activated.
    For fixed joint implementation details, refer to Zhang et al. Nature
    Communications (2019).

        Attributes
        ----------
        k: float
            Stiffness coefficient of the joint.
        nu: float
            Damping coefficient of the joint.
        kt: float
            Rotational stiffness coefficient of the joint.
        nut: float
            Rotational damping coefficient of the joint.
        on_flag: np.array
            Array with a single bool value, when this bool value is True the joint activates when it is off it deactivates.
    """

    def __init__(
        self,
        k,
        nu,
        kt,
        nut,
        on_flag,
    ) -> None:
        """

        Parameters
        ----------
        k: float
            Stiffness coefficient of the joint.
        nu: float
            Damping coefficient of the joint.
        kt: float
            Rotational stiffness coefficient of the joint.
        nut: float
            Rotational damping coefficient of the joint.
        on_flag: np.array
            Array with a single bool value, when this bool value is True the joint activates when it is off it deactivates.
        """
        super().__init__(
            k=k,
            nu=nu,
            vector_to_point_from_CoM=None,
            kt=kt,
            nut=nut,
            rest_rotation_matrix=None,
        )
        self.on_flag = on_flag
        self.properties_set = False

    def apply_forces(self, system_one, index_one, system_two, index_two, time):

        if self.on_flag[0] and (not self.properties_set):
            # compute joint properties when on_flag is set to True and properties_set is set False
            self.rest_rotation_matrix = (
                system_one.director_collection[..., index_one]
                @ system_two.director_collection[..., index_two].T
            )
            self.vector_to_point_from_CoM = system_two.director_collection[
                ..., index_two
            ] @ (
                0.5
                * (
                    system_one.position_collection[..., index_one + 1]
                    + system_one.position_collection[..., index_one]
                )
                - system_two.position_collection[..., index_two]
            )
            self.properties_set = True

        if self.on_flag[0]:
            RodRigidBodyFixedJoint.apply_forces(
                self, system_one, index_one, system_two, index_two, time
            )
        else:
            self.properties_set = False  # when the on_flag is set to False set properties_set to False so they are recomputed again once on_flag is True

    def apply_torques(self, system_one, index_one, system_two, index_two, time) -> None:
        if self.on_flag[0]:
            return RodRigidBodyFixedJoint.apply_torques(
                self, system_one, index_one, system_two, index_two, time
            )


target_idx = 1
prev_idx = 0
start_time = 0


def linear_path_between_targets(
    t: float, rod, target_set, normal_set, tangent_set, speed, activation, on_flag
):
    global prev_idx
    global target_idx
    global start_time
    n_elem = rod.director_collection.shape[-1]
    elem_position = 0.5 * (
        rod.position_collection[..., n_elem - 1] + rod.position_collection[..., n_elem]
    )
    distance = np.linalg.norm(
        target_set[target_idx] - target_set[target_idx - 1]
    )  # distance between targets
    if (
        np.linalg.norm(elem_position - target_set[target_idx]) < 5e-3
    ):  # if element position is close to target switch to new target
        if target_idx < len(target_set) - 1:
            print("Target changed!")
        on_flag[0] = activation[target_idx]  # activate based on target
        target_idx = min(target_idx + 1, len(target_set) - 1)  # new target idx
        prev_idx = min(prev_idx + 1, len(target_set) - 1)  # prev target idx
        start_time = t

    factor = min(1, (t - start_time) / (distance / speed[target_idx - 1]))
    position = target_set[target_idx] * (factor) + target_set[prev_idx] * (
        1 - factor
    )  # linear interpolation between previous and current target positions
    normal = normal_set[target_idx] * (factor) + normal_set[prev_idx] * (
        1 - factor
    )  # linear interpolation between previous and current targets normals
    normal /= np.linalg.norm(
        normal
    )  # normalize since interpolation is not guarnteed to be a unit vector
    tangent = tangent_set[target_idx] * (factor) + tangent_set[prev_idx] * (
        1 - factor
    )  # linear interpolation between previous and current targets tangents
    tangent /= np.linalg.norm(
        tangent
    )  # normalize since interpolation is not guarnteed to be a unit vector
    binormal = np.cross(tangent, normal)
    director = np.zeros((3, 3))
    # create target director
    director[0, ...] = normal
    director[1, ...] = binormal
    director[2, ...] = tangent
    return position, director
