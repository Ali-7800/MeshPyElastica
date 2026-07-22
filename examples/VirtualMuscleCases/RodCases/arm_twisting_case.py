import numpy as np
import os
from elastica import *
from mesh_pyelastica import VirtualMuscle, RodVirtualMuscleParallelConnection, SceneRod
from collections import defaultdict
from svt import Scene
from elastica.contact_utils import _node_to_element_position


class TwistingCase(
    BaseSystemCollection, Connections, Forcing, CallBacks, Damping, Constraints, Contact
):
    pass


if __name__ == "__main__":
    twisting_sim = TwistingCase()

    final_time = 10
    base_length = 2
    density = 1e3
    n_elem = 30
    E = 1e5

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # Rest of the rod parameters and construct rod
    base_radius = base_length * 0.1

    direction = np.array([0.0, -1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)
    start = np.zeros(3)

    arm = CosseratRod.straight_rod(
        n_elem,
        start,
        direction,
        normal,
        base_length,
        base_radius * np.linspace(1, 0.4, n_elem),
        density,
        youngs_modulus=E,
    )
    twisting_sim.append(arm)

    # Add damping
    twisting_sim.dampen(arm).using(
        AnalyticalLinearDamper,
        damping_constant=1e0,
        time_step=dt,
    )

    # add spine
    element_positions = 0.5 * (
        arm.position_collection[:, :-1] + arm.position_collection[:, 1:]
    )
    spine_length = VirtualMuscle.compute_length(element_positions)
    spine = VirtualMuscle(
        passive_length=spine_length,
        active_length=spine_length,
        radius=0.1 * base_radius,
        passive_force=lambda x: 1e1 * E * x,  # stiffer than rod to support it
        active_force=lambda x: 0,  # spine is completely passive
        step_skip=step_skip,
    )
    twisting_sim.add_forcing_to(arm).using(
        RodVirtualMuscleParallelConnection,
        vectors_to_control_points_from_rod_elements=[
            [np.zeros(3)] for elem in range(n_elem)
        ],
        start_element_connection_idx=0,
        end_element_connection_idx=n_elem - 1,
        virtual_muscle=spine,
        activation_function=lambda t: 0,
    )

    # connect muscle and arm
    muscle_callbacks = []
    ramp_up_time = 5
    a = 0.9
    element_length = base_length / n_elem
    k = 10 * np.pi / base_length
    N_muscles = 2  # need an even number to get pure twist
    for i in range(N_muscles):
        vectors_to_control_points_from_rod_elements = []
        control_points = []
        phi = i * 2 * np.pi / N_muscles
        for elem_idx in range(n_elem):
            rotation_vector = (
                a
                * arm.radius[elem_idx]
                * (
                    np.cos(k * elem_idx * element_length + phi) * normal
                    + np.sin(k * elem_idx * element_length + phi) * binormal
                )
            )
            vectors_to_control_points_from_rod_elements.append(
                [arm.director_collection[..., elem_idx] @ (rotation_vector)]
            )  # control point at the middle of each element
            control_points.append((element_positions[:, elem_idx] + rotation_vector))

        muscle_length = VirtualMuscle.compute_length(np.array(control_points).T)
        muscle = VirtualMuscle(
            passive_length=muscle_length,
            active_length=0.7 * muscle_length,
            radius=0.05 * base_radius,
            passive_force=lambda x: 5e2 * x,
            active_force=lambda x: 5e2 * x,
            step_skip=step_skip,
        )

        muscle_callbacks.append(muscle.callback_dict)
        twisting_sim.add_forcing_to(arm).using(
            RodVirtualMuscleParallelConnection,
            vectors_to_control_points_from_rod_elements=vectors_to_control_points_from_rod_elements,
            start_element_connection_idx=0,
            end_element_connection_idx=n_elem - 1,
            virtual_muscle=muscle,
            activation_function=lambda t: min(t / ramp_up_time, 1),
        )

    # constrain arm base
    twisting_sim.constrain(arm).using(
        FixedConstraint, constrained_position_idx=(0,), constrained_director_idx=(0,)
    )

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
                self.callback_params["position"].append(
                    system.position_collection.copy()
                )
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

    arm_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    marker_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    # set the diagnostics for rod and collect data
    twisting_sim.collect_diagnostics(arm).using(
        ArmCallBack,
        step_skip=step_skip,
        callback_params=arm_post_processing_dict,
        marker_callback_params=marker_post_processing_dict,
    )

    # finalize simulation
    twisting_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, twisting_sim, final_time, total_steps)

    scene = Scene()
    scene.background.color = [1, 1, 1, 0]

    # add arm data
    scene_arm = SceneRod("arm", arm_post_processing_dict)
    scene_arm.transmit = 0.8
    scene_arm.precision = 5
    scene.append(scene_arm)
    scene_spine = SceneRod("spine", spine.callback_dict)
    scene_spine.color = [0, 0, 0]
    scene_spine.shadow = False
    scene_spine.precision = 5
    scene.append(scene_spine)
    for muscle_callback in muscle_callbacks:
        scene_muscle = SceneRod("muscle", muscle_callback)
        scene_muscle.color = [0, 1, 0]
        scene_muscle.shadow = False
        scene_muscle.precision = 5
        scene.append(scene_muscle)
    scene_marker = SceneRod("marker", marker_post_processing_dict)
    scene_marker.color = [1, 0.5, 0]
    scene_marker.shadow = False
    scene_marker.precision = 5
    scene.append(scene_marker)

    # Add camera
    camera_id = scene.add_camera(
        location=[0, -base_length / 2, 5 * base_length],
        angle=30,
        look_at=[0.0, -base_length / 2, 0.0],
        sky=[0, 1, 0],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[base_length, 5 * base_length, 5 * base_length],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="arm_twisting",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
