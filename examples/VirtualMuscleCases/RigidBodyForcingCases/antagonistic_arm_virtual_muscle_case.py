import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    VirtualMuscle,
    RigidBodyVirtualMuscleForcing,
    GeneralRigidBody,
    RigidBodyPointSpring,
    DynamicMeshCallBack,
    SceneDynamicMesh,
    SceneRod,
)
from svt import Scene
import pyvista as pv
from collections import defaultdict


class AntagonsticCase(
    BaseSystemCollection, Connections, Forcing, CallBacks, Damping, Constraints
):
    pass


if __name__ == "__main__":
    antagonstic_sim = AntagonsticCase()
    muscle_type = "mono"  # "mono" or "super"
    final_time = 5

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create arm
    arm = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1060,
        mesh=pv.read(r"lower_arm.stl").scale(1e-3 * np.array([1, 1, 1])),
    )
    antagonstic_sim.append(arm)
    antagonstic_sim.constrain(arm).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([False, False, False]),
        rotational_constraint_selector=np.array([True, False, True]),
    )

    # constrain cuboid position at a point off the center of mass
    direction = np.array([0, 0, 1])
    normal = np.array([0, 1, 0])
    arm_vertices_world = arm.position_collection + arm.director_collection[..., 0].T @ (
        arm.mesh.points.T - arm.center_of_mass
    )

    pivot_position = np.array([33.3, -5, 0]) * 1e-3
    antagonstic_sim.add_forcing_to(arm).using(
        RigidBodyPointSpring,
        k=1e4 * arm.mass[0],
        nu=1e1 * arm.mass[0],
        vector_to_point_from_CoM=arm.director_collection[..., 0]
        @ (pivot_position - arm.position_collection[..., 0]),
        point_position=pivot_position,
    )

    passive_data = np.loadtxt("{0}_passive.txt".format(muscle_type))
    active_data = np.loadtxt("{0}_active.txt".format(muscle_type))
    muscle_coil_radius = 2.43e-3 / 2
    muscle_fiber_radius = 0.4
    passive_muscle_length = 40e-3
    muscle_area = np.pi * muscle_fiber_radius**2
    from numpy.polynomial import Polynomial

    active_muscle_length = (1 + active_data[0, 0] / 100) * passive_muscle_length
    passive_x = passive_data[:, 0] * passive_muscle_length / 100
    passive_y = passive_data[:, 1] * muscle_area
    active_x = (active_data[:, 0] - active_data[0, 0]) * active_muscle_length / 100
    active_y = (active_data[:, 1]) * muscle_area
    if muscle_type == "mono":
        passive_function = (
            lambda d: passive_x.dot(passive_y) * d / passive_x.dot(passive_x)
        )
    elif muscle_type == "super":
        passive_function = Polynomial.fit(
            passive_x, passive_y, deg=3
        )  # because super passive curve is nonlinear
    else:
        raise ValueError("muscle_type must be 'mono' or 'super'")
    active_function = lambda d: active_x.dot(active_y) * d / active_x.dot(active_x)

    test_muscle = VirtualMuscle(
        passive_length=passive_muscle_length,
        radius=muscle_coil_radius,
        active_length=active_muscle_length,
        passive_force=passive_function,
        active_force=active_function,
        step_skip=step_skip,
    )

    # connect virtual muscles
    bicep_position = np.array([18.3, -5, 0]) * 1e-3
    bicep_hang_point = bicep_position + direction * passive_muscle_length
    ramp_up_time = 4
    bicep = test_muscle.copy()
    antagonstic_sim.add_forcing_to(arm).using(
        RigidBodyVirtualMuscleForcing,
        vector_to_point_from_CoM=arm.director_collection[..., 0]
        @ (bicep_position - arm.position_collection[..., 0]),
        point_position=bicep_hang_point,
        virtual_muscle=bicep,
        nu=1e2 * arm.mass[0],
        activation_function=lambda t: min(t / ramp_up_time, 1),
    )

    tricep_position = np.array([48.3, -5, 0]) * 1e-3
    tricep_hang_point = tricep_position + direction * passive_muscle_length
    tricep = test_muscle.copy()
    antagonstic_sim.add_forcing_to(arm).using(
        RigidBodyVirtualMuscleForcing,
        vector_to_point_from_CoM=arm.director_collection[..., 0]
        @ (tricep_position - arm.position_collection[..., 0]),
        point_position=tricep_hang_point,
        virtual_muscle=tricep,
        nu=1e1 * arm.mass[0],
        activation_function=lambda t: 0,
    )

    # Add callback functions for plotting position of the cuboid rigid body later on
    arm_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    antagonstic_sim.collect_diagnostics(arm).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=arm_post_processing_dict,
    )

    # finalize simulation
    antagonstic_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, antagonstic_sim, final_time, total_steps)

    scene = Scene()
    scene.background.transparent = True

    # add rod data
    for muscle_callback in [bicep.callback_dict, tricep.callback_dict]:
        scene.append(SceneRod("muscle", muscle_callback))
    final_bicep_position = bicep.callback_dict["position"][-1]
    print(
        "Bicep Muscle Stroke ({0})".format(muscle_type),
        100
        - np.linalg.norm(final_bicep_position[:, -1] - final_bicep_position[:, 0])
        * 100
        / passive_muscle_length,
    )

    # add arm data
    scene_arm = SceneDynamicMesh("arm", arm, arm_post_processing_dict)
    scene_arm.color = [0.9, 0.9, 0.9]
    scene.append(scene_arm)

    # Add camera
    camera_id = scene.add_camera(
        location=[0, -0.21, 0],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[0, -0.21, 0],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="virtual_muscle_antagonstic_{0}".format(muscle_type),
        multiprocessing_flag=True,
        final_time=final_time,
        width=960,
        height=1080,
        frames_per_second=rendering_fps,
    )
