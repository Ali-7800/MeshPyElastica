import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    RodGeneralRigidBodyContact,
)
import pyvista as pv
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence


class RodCubeContactCase(
    BaseSystemCollection, Contact, Constraints, CallBacks, Damping
):
    pass

from post_processing import (RigidBodyCallBack,RodCallBack,ContactAppearence)

if __name__ == "__main__":
    contact_sim = RodCubeContactCase()
    direction = np.array([0.0, 0.0, 1.0])
    normal = np.array([0.0, 1.0, 0.0])

    final_time = 10
    base_length = 4
    density = 1e3
    E = 1e4
    n_elem = 100
    poisson_ratio = 0.5
    shear_modulus = E / 2 * (poisson_ratio + 1.0)

    povray_viz = True
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))
    rod_radius = 0.01 * base_length
    rod = CosseratRod.straight_rod(
        n_elem,
        -2 * direction,
        direction,
        normal,
        base_length,
        rod_radius,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )
    contact_sim.append(rod)

    contact_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=1e-1,
        rotational_damping_constant=1e-1,
        time_step=dt,
    )

    #Create cube rigid body
    cube = GeneralRigidBody(position = -(1+rod_radius)*normal,
                            director=np.eye(3),
                            density=1e1,
                            mesh=pv.Box(), #for visualization purposes only, not used for contact calculation
                            SDF=SDF.Box(1,1,1), #for contact calculation
                            )
    contact_sim.append(cube)

    #Detect contact between cube and rod
    contact_sim.detect_contact_between(rod, cube).using(
        RodGeneralRigidBodyContact,
        k=1e4,
        nu=1e1,
    )

    cube.omega_collection[..., 0] = np.array([1.0, 0.0, 0.0]) #make cube rotate

    # Add callback functions for plotting position of the mesh rigid body later on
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

    datafile = PovraySceneDataFile(
        "cube_rod_contact_rotation",
        times=np.array(cube_post_processing_dict["time"]),
    )
    # add rod data
    datafile.add_rod_group("rod", [rod_post_processing_dict])
    # add cube mesh data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    # create new scene
    scene = PovrayScene(FPS=20, appearence=ContactAppearence())

    # Add camera
    location = [30, 0, 0]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=location,
        color=[1, 1, 1],
    )

    # add simulation objects to scene
    scene.add_simulation_data(data=datafile.data_dict())

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cube_rod_contact_rotation",
        multiprocessing_flag=True,
    )
