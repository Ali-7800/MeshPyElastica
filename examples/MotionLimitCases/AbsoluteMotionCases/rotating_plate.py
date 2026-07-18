import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    AbsoluteAngularMotionLimits,
    DynamicMeshCallBack,
    GeneralRigidBody,
    SceneDynamicMesh,
)
from svt import Scene
from collections import defaultdict
import pyvista as pv


class RotatingPlateAbsoluteMotionCase(
    BaseSystemCollection, Connections, Forcing, CallBacks, Constraints
):
    pass


if __name__ == "__main__":
    absolute_motion_sim = RotatingPlateAbsoluteMotionCase()
    direction = np.array([0.0, 0.0, 1.0])

    final_time = 10
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create top plate
    half_length = 1
    half_width = 0.1
    plate = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1e1,
        mesh=pv.Box(
            (
                -half_length,
                half_length,
                -half_length,
                half_length,
                -half_width,
                half_width,
            )
        ),
    )
    absolute_motion_sim.append(plate)

    # constrain absolute motion
    absolute_motion_sim.add_forcing_to(plate).using(
        AbsoluteAngularMotionLimits,
        rest_directors=plate.director_collection.copy(),
        kt=1e3,
        nut=1e2,
        angle_limits=np.array([-np.pi / 4, np.pi / 4]).reshape(
            (2, 1)
        ),  # plates can at most be pi/4 offset from each other
        rotation_axes=np.array([0, 0, 1]).reshape((3, 1)),
        constrained_director_idx=(0,),
    )

    speed = np.pi / 4
    # rotate plate
    plate.omega_collection[..., 0] = speed * direction

    # Add callback functions for plotting position of the rigid bodies later on
    plate_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append

    absolute_motion_sim.collect_diagnostics(plate).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=plate_post_processing_dict,
    )

    # finalize simulation
    absolute_motion_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, absolute_motion_sim, final_time, total_steps)

    scene = Scene()
    scene.background.transparent = True

    # add plate mesh data
    scene.append(SceneDynamicMesh("plate", plate, plate_post_processing_dict))

    # Add camera
    camera_id = scene.add_camera(
        location=[0, 0, 10],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 1, 0],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[0, 5, 10],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="rotating_plate",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
