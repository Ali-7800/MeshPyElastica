import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
    DynamicMeshCallBack,
    SceneDynamicMesh,
)
import pyvista as pv
from collections import defaultdict
from svt import Scene


class CylinderTorusContactCase(
    BaseSystemCollection, Contact, Constraints, CallBacks, Damping
):
    pass


if __name__ == "__main__":
    contact_sim = CylinderTorusContactCase()

    final_time = 10
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create cylinder rigid body
    cylinder_radius = 0.5
    cylinder = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1e2,
        mesh=pv.Cylinder(
            center=(0, 0, 0), direction=(0, 0, 1), radius=cylinder_radius, height=3
        ),
        SDF=SDF.Cylinder(cylinder_radius, 3),
    )
    contact_sim.append(cylinder)

    # create torus rigid body
    torus = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1e1,
        mesh=pv.ParametricTorus(1.0, 0.5).triangulate(),
    )
    contact_sim.append(torus)

    # Detect contact between torus and cylinder
    contact_sim.detect_contact_between(torus, cylinder).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e5,
        nu=1e4,
    )

    cylinder.velocity_collection[..., 0] = np.array([0.0, 1.0, 0.0])

    # Add callback functions for plotting position of the torus later on
    torus_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(torus).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=torus_post_processing_dict,
    )

    cylinder_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cylinder).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=cylinder_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    scene = Scene()
    scene.background.transparent = True

    # add torus mesh data
    scene_torus = SceneDynamicMesh("torus", torus, torus_post_processing_dict)
    scene_torus.transmit = 0.5  # slightly transparent to show contact
    scene.append(scene_torus)

    # add cylinder mesh data
    scene_cylinder = SceneDynamicMesh(
        "cylinder", cylinder, cylinder_post_processing_dict
    )
    scene_cylinder.color = [0.5, 0.5, 0.5]  # grey mesh
    scene.append(scene_cylinder)

    # Add camera
    camera_id = scene.add_camera(
        location=[30, 0, 0],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[30, 10, 10],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cylinder_torus_hole_translation_contact",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
