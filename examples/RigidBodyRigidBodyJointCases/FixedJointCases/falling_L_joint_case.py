import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    GeneralRigidBody,
    RigidBodyRigidBodyFixedJoint,
    GeneralRigidBodyPlaneContact,
    DynamicMeshCallBack,
    Geometry,
    SceneDynamicMesh,
)
import svt
from collections import defaultdict
import matplotlib.pyplot as plt


class LJointCase(BaseSystemCollection, Connections, Forcing, CallBacks, Contact):
    pass


if __name__ == "__main__":
    L_joint_sim = LJointCase()

    final_time = 3

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    direction = np.array([0.0, 1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)

    # create links
    width = 1
    length = 6
    density = 1e1
    link_1 = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=density,
        mesh=pv.Box(
            bounds=(
                -width / 2,
                width / 2,
                -length / 2,
                length / 2,
                -width / 2,
                width / 2,
            )
        ),
    )

    link_2 = GeneralRigidBody(
        position=0.5 * (length + width) * direction + 0.5 * (length - width) * binormal,
        director=np.eye(3),
        density=density,
        mesh=pv.Box(
            bounds=(
                -width / 2,
                width / 2,
                -width / 2,
                width / 2,
                -length / 2,
                length / 2,
            )
        ),
    )
    L_joint_sim.append(link_1)
    L_joint_sim.append(link_2)

    # connect links
    connection_point = link_1.position_collection[..., 0] + 0.5 * length * direction
    L_joint_sim.connect(
        link_1, link_2, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyFixedJoint,
        k=1e3 * link_1.mass[0],
        nu=1e3,
        kt=1e5 * link_1.mass[0],
        nut=1e5,
        vector_to_point_from_system_one_CoM=link_1.director_collection[..., 0]
        @ (connection_point - link_1.position_collection[..., 0]),
        vector_to_point_from_system_two_CoM=link_2.director_collection[..., 0]
        @ (connection_point - link_2.position_collection[..., 0]),
    )

    # ground plane
    distance = -0.5 * length
    ground = Plane(plane_origin=distance * direction, plane_normal=direction)
    L_joint_sim.append(ground)

    links = [link_1, link_2]
    post_processing_dicts = []
    for link in links:
        L_joint_sim.add_forcing_to(link).using(
            GravityForces, acc_gravity=-9.81 * direction
        )

        L_joint_sim.detect_contact_between(link, ground).using(
            GeneralRigidBodyPlaneContact,
            k=1e4,
            nu=1e4,
        )

        # Add callback functions for plotting position of the tip position later on
        post_processing_dicts.append(
            defaultdict(list)
        )  # list which collected data will be append
        L_joint_sim.collect_diagnostics(link).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=post_processing_dicts[-1],
        )

    # finalize simulation
    L_joint_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, L_joint_sim, final_time, total_steps)

    # create plots
    t = np.array(post_processing_dicts[0]["time"])

    scene = svt.Scene()
    scene.background.color = [1, 1, 1, 0]

    # add link data
    names = ["link_1", "link_2"]
    colors = [[1, 0, 0], [0, 0, 1]]
    for link, post_processing_dict, name, color in zip(
        links, post_processing_dicts, names, colors
    ):
        # add link data
        scene_link = SceneDynamicMesh(name, link, post_processing_dict)
        scene_link.color = color
        scene.append(scene_link)

    scene_plane = svt.Plane(name, direction, distance)
    scene_plane.color = [0.5, 0.5, 0.5]
    scene.append(scene_plane)

    # Add camera
    camera_id = scene.add_camera(
        location=[30, 0, 0],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 1, 0],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[30, 15, 0],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="L_joint",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
