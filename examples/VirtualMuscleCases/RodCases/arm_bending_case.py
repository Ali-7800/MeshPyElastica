import numpy as np
import os
from elastica import *
from mesh_pyelastica import VirtualMuscle, RodVirtualMuscleParallelConnection, SceneRod
from collections import defaultdict
from svt import Scene


class BendingCase(
    BaseSystemCollection, Connections, Forcing, CallBacks, Damping, Constraints, Contact
):
    pass


if __name__ == "__main__":
    bending_sim = BendingCase()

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
    bending_sim.append(arm)

    # Add damping
    bending_sim.dampen(arm).using(
        AnalyticalLinearDamper,
        damping_constant=1e0,
        time_step=dt,
    )

    # connect muscle and arm
    vectors_to_control_points_from_rod_elements = []
    element_positions = 0.5 * (
        arm.position_collection[:, :-1] + arm.position_collection[:, 1:]
    )
    control_points = []
    a = 0.5
    for elem_idx in range(n_elem):
        vectors_to_control_points_from_rod_elements.append(
            [
                arm.director_collection[..., elem_idx]
                @ (a * arm.radius[elem_idx] * normal)
            ]
        )  # control point at the middle of each element
        control_points.append(
            (element_positions[:, elem_idx] + a * arm.radius[elem_idx] * normal)
        )

    muscle_length = VirtualMuscle.compute_length(np.array(control_points).T)
    muscle = VirtualMuscle(
        passive_length=muscle_length,
        active_length=0.7 * muscle_length,
        radius=0.05 * base_radius,
        passive_force=lambda x: 5e2 * x,
        active_force=lambda x: 5e2 * x,
        step_skip=step_skip,
    )
    spine_length = VirtualMuscle.compute_length(element_positions)
    spine = VirtualMuscle(
        passive_length=spine_length,
        active_length=spine_length,
        radius=0.1 * base_radius,
        passive_force=lambda x: 1e1 * E * x,  # stiffer than arm to support it
        active_force=lambda x: 0,  # spine is completely passive
        step_skip=step_skip,
    )
    ramp_up_time = 0.1
    bending_sim.add_forcing_to(arm).using(
        RodVirtualMuscleParallelConnection,
        virtual_muscle=muscle,
        vectors_to_control_points_from_rod_elements=vectors_to_control_points_from_rod_elements,
        start_element_connection_idx=0,
        end_element_connection_idx=n_elem - 1,
        activation_function=lambda t: min(t / ramp_up_time, 1),
    )

    bending_sim.add_forcing_to(arm).using(
        RodVirtualMuscleParallelConnection,
        virtual_muscle=spine,
        vectors_to_control_points_from_rod_elements=[
            [np.zeros(3)] for i in range(n_elem)
        ],
        start_element_connection_idx=0,
        end_element_connection_idx=n_elem - 1,
        activation_function=lambda t: 0,
    )
    # constrain arm base
    bending_sim.constrain(arm).using(
        FixedConstraint, constrained_position_idx=(0,), constrained_director_idx=(0,)
    )

    # Add callback functions for plotting position of the rod later on
    class RodCallBack(CallBackBaseClass):
        """ """

        def __init__(self, step_skip: int, callback_params: dict):
            CallBackBaseClass.__init__(self)
            self.every = step_skip
            self.callback_params = callback_params

        def make_callback(self, system, time, current_step: int):
            if current_step % self.every == 0:
                self.callback_params["time"].append(time)
                self.callback_params["step"].append(current_step)
                self.callback_params["position"].append(
                    system.position_collection.copy()
                )
                self.callback_params["radius"].append(system.radius.copy())
                return

    arm_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    # set the diagnostics for rod and collect data
    bending_sim.collect_diagnostics(arm).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=arm_post_processing_dict,
    )

    # finalize simulation
    bending_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, bending_sim, final_time, total_steps)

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
    scene_muscle = SceneRod("muscle", muscle.callback_dict)
    scene_muscle.color = [1, 0, 0]
    scene_muscle.shadow = False
    scene_muscle.precision = 5
    scene.append(scene_muscle)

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
        rendering_name="arm_bending",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
