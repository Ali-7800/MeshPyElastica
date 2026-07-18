import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    RodGeneralRigidBodyContact,
    SceneDynamicMesh,
    SceneRod,
)
import pyvista as pv
from collections import defaultdict
from svt import Scene
from post_processing import RodCallBack, RigidBodyCallBack


class RodCubeContactCase(
    BaseSystemCollection, Contact, Constraints, CallBacks, Damping
):
    pass


if __name__ == "__main__":
    contact_sim = RodCubeContactCase()
    # create cube mesh
    direction = np.array([0.0, 0.0, 1.0])
    normal = np.array([0.0, 1.0, 0.0])

    final_time = 10
    base_length = 4
    density = 1e3
    n_elem = 100
    E = 1e5
    poisson_ratio = 0.5
    shear_modulus = E / 2 * (poisson_ratio + 1.0)

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    rod = CosseratRod.straight_rod(
        n_elem,
        -2 * direction,
        direction,
        normal,
        base_length,
        0.01 * base_length,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )
    contact_sim.append(rod)

    contact_sim.constrain(rod).using(
        FixedConstraint,
        constrained_position_idx=(0, -1),
        constrained_director_idx=(0, -1),
    )

    contact_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=0.1,
        rotational_damping_constant=0.1,
        time_step=dt,
    )

    # Create cube
    cube = GeneralRigidBody(
        position=-2 * normal,
        director=np.array(
            [
                [1, 0, 0],
                [0, np.sqrt(2) / 2, -np.sqrt(2) / 2],
                [0, np.sqrt(2) / 2, np.sqrt(2) / 2],
            ]
        ),
        density=1e1,
        mesh=pv.Box(),
        SDF=SDF.Box(1, 1, 1),
    )
    contact_sim.append(cube)

    # Detect contact between cube and rod
    contact_sim.detect_contact_between(rod, cube).using(
        RodGeneralRigidBodyContact,
        k=1e3,
        nu=1e1,
    )

    cube.velocity_collection[..., 0] = normal

    # Add callback functions for plotting position of the cube later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube).using(
        RigidBodyCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    rod_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    # create new scene
    scene = Scene()
    scene.background.transparent = True

    # add rod data
    scene_rod = SceneRod("rod", rod_post_processing_dict)
    scene_rod.precision = 5
    scene.append(scene_rod)

    # add cube mesh data
    scene_cube = SceneDynamicMesh("cube", cube, cube_post_processing_dict)
    scene_cube.transmit = 0.5
    scene.append(scene_cube)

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
        location=[30, 0, 10],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cube_rod_contact",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
