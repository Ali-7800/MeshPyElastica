import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
    SceneDynamicMesh,
)
import svt
from collections import defaultdict


class PlaneContactCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    contact_sim = PlaneContactCase()

    final_time = 2

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # ground plane
    normal = np.array([0.0, 0.0, 1.0])
    distance = 0.1
    plane = Plane(
        distance * normal,
        normal,
    )

    contact_sim.append(plane)

    # create cubes
    thetas = [
        (0, 0),  # falls flat
        (np.pi / 3, 0),  # falls on edge then rotates to closest face
        (np.pi / 4, 0),  # falls on edge and balances there
        (np.arctan(np.sqrt(2)), -np.pi / 4),  # falls on vertex and balances there
        (np.pi / 3, np.pi / 4),  # falls on vertex then balances on edge
        (np.pi / 3, np.pi / 3),  # falls on vertex then balances on face
    ]
    cubes = []
    cubes_post_processing_dicts = []
    for i, theta in enumerate(thetas):
        theta_y, theta_z = theta
        rotation_y = np.array(
            [
                [np.cos(theta_y), 0, np.sin(theta_y)],
                [0, 1, 0],
                [-np.sin(theta_y), 0, np.cos(theta_y)],
            ]
        )
        rotation_z = np.array(
            [
                [np.cos(theta_z), -np.sin(theta_z), 0],
                [np.sin(theta_z), np.cos(theta_z), 0],
                [0, 0, 1],
            ]
        )
        cubes.append(
            GeneralRigidBody(
                position=np.array([4 * (i - 0.5 * len(thetas) + 0.5), 0, 2.0]),
                director=(rotation_y @ rotation_z).T,
                density=1e1,
                mesh=pv.Box(),
            )
        )
        contact_sim.append(cubes[i])

        # add contact between cubes and plane
        contact_sim.detect_contact_between(cubes[i], plane).using(
            GeneralRigidBodyPlaneContact,
            k=1e4,
            nu=1e3,
        )

        # add gravity to cube
        contact_sim.add_forcing_to(cubes[i]).using(
            GravityForces, acc_gravity=-9.81 * np.array([0.0, 0.0, 1.0])
        )

        # Add callback functions for plotting position of the cube rigid body later on
        cubes_post_processing_dicts.append(
            defaultdict(list)
        )  # list which collected data will be append
        contact_sim.collect_diagnostics(cubes[i]).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=cubes_post_processing_dicts[i],
        )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    scene = svt.Scene()
    scene.background.color = [1, 1, 1, 0]

    # add cube mesh data
    for i, cube in enumerate(cubes):
        cube = SceneDynamicMesh(
            "cube_" + str(i), cubes[i], cubes_post_processing_dicts[i]
        )
        cube.transmit = 0.5
        scene.append(cube)

    # add ground plane
    scene_plane = svt.Plane("ground_plane", normal, distance)
    scene_plane.color = [0.5, 0.5, 0.5]
    scene.append(scene_plane)

    # Add camera
    camera_id = scene.add_camera(
        location=[0, 60, 5],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[0, 60, 20],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cube_plane_contact",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
