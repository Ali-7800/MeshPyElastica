import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
    VirtualMuscle,
    RigidBodyRigidBodyVirtualMuscleConnection,
    SceneCylinder,
    SceneDynamicMesh,
)
import svt
from collections import defaultdict


class WalkerCase(BaseSystemCollection, Contact, Forcing, CallBacks, Connections):
    pass


if __name__ == "__main__":
    walker_sim = WalkerCase()

    final_time = 30

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create cubes
    back_cube = GeneralRigidBody(
        position=np.array([-2, 0.0, 1.0]),
        director=np.eye(3),
        density=1e0,
        mesh=pv.Box(),
    )
    walker_sim.append(back_cube)
    front_cube = GeneralRigidBody(
        position=np.array([2, 0.0, 1.0]), director=np.eye(3), density=1e0, mesh=pv.Box()
    )
    walker_sim.append(front_cube)

    # create plane below cubes
    normal = np.array([0.0, 0.0, 1.0])
    plane = Plane(
        np.array([0.0, 0.0, 0.0]),
        normal,
    )

    walker_sim.append(plane)

    # detect contact between cubes and plane
    mu = 0.1
    gamma = 1e5
    walker_sim.detect_contact_between(front_cube, plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e4,
        nu=1e1,
        velocity_damping_coefficient=gamma,
        friction_coefficient=mu,
    )
    walker_sim.detect_contact_between(back_cube, plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e4,
        nu=1e1,
        velocity_damping_coefficient=gamma,
        friction_coefficient=3
        * mu,  # friction ratios must be different in order for forward motion to occur
    )

    # connect cubes with virtual muscle
    muscle_length = (
        front_cube.position_collection[0, 0] - back_cube.position_collection[0, 0]
    ) - 2
    muscle = VirtualMuscle(
        passive_length=muscle_length,
        active_length=0.7 * muscle_length,
        radius=0.2,
        passive_force=lambda x: 5e0 * front_cube.mass[0] * x,
        active_force=lambda x: 3e1 * front_cube.mass[0] * x,
        step_skip=step_skip,
    )
    period = 1
    walker_sim.connect(front_cube, back_cube, 0, 0).using(
        RigidBodyRigidBodyVirtualMuscleConnection,
        virtual_muscle=muscle,
        vector_to_point_from_system_one_CoM=front_cube.director_collection[..., 0]
        @ (np.array([-1, 0.0, 0.0])),  # point on back face of front cube
        vector_to_point_from_system_two_CoM=back_cube.director_collection[..., 0]
        @ (np.array([1, 0.0, 0.0])),  # point on front face of back cube
        activation_function=lambda t: max(
            0, np.sin(2 * np.pi * t / period)
        ),  # actuate muscle periodically
        nu=front_cube.mass[0],
    )

    # Add gravity to cubes
    g = 9.81
    walker_sim.add_forcing_to(front_cube).using(
        GravityForces, acc_gravity=-g * np.array([0.0, 0.0, 1.0])
    )
    walker_sim.add_forcing_to(back_cube).using(
        GravityForces, acc_gravity=-g * np.array([0.0, 0.0, 1.0])
    )

    # Add callback functions
    front_cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    walker_sim.collect_diagnostics(front_cube).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=front_cube_post_processing_dict,
    )
    back_cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    walker_sim.collect_diagnostics(back_cube).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=back_cube_post_processing_dict,
    )

    # finalize simulation
    walker_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, walker_sim, final_time, total_steps)

    scene = svt.Scene()
    # add cube simulation data
    scene_front_cube = SceneDynamicMesh(
        "front_cube", front_cube, front_cube_post_processing_dict
    )
    scene_front_cube.transmit = 0.5
    scene.append(scene_front_cube)
    scene_back_cube = SceneDynamicMesh(
        "back_cube", back_cube, back_cube_post_processing_dict
    )
    scene_back_cube.transmit = 0.5
    scene.append(scene_back_cube)

    # add muscle
    scene_muscle = SceneCylinder("muscle", muscle.callback_dict)
    scene_muscle.color = [0.45, 0.39, 1]
    scene.append(scene_muscle)

    # add ground plane
    scene_ground_plane = svt.Plane("ground_plane", normal=normal, distance=0)
    scene_ground_plane.color = [0.5, 0.5, 0.5]
    scene.append(scene_ground_plane)
    start_line = svt.Cylinder(
        "start_line", start_position=[0, -10, 0], end_position=[0, 10, 0], radius=1e-2
    )
    start_line.color = [1, 0.5, 0]
    scene.append(start_line)

    # Add camera
    camera_id = scene.add_camera(
        location=[0, 0, 20],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[15, 15, 80],
        color=[0.6, 0.6, 0.6],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="simple_walker",
        multiprocessing_flag=True,
        final_time=final_time,
        frames_per_second=rendering_fps,
    )
