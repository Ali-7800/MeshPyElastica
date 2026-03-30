import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    Geometry,
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import matplotlib.pyplot as plt

class PlaneContactCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    contact_sim = PlaneContactCase()

    final_time = 10

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    #ground plane
    plane = Plane(
        np.array([0.0, 0.0, 0.1]),
        np.array([0.0, 0.0, 1.0]),
    )

    contact_sim.append(plane)

    # create cubes
    cubes = []
    cubes_post_processing_dicts = []
    damping_values = [
        0,
        1,
        1e1,
        1e2,
        1e3,
    ]
    for i,nu in enumerate(damping_values):
        cubes.append(GeneralRigidBody(position = np.array([4.0*(i-int(0.5*len(damping_values))),0,2.0]),
                                director=np.eye(3),
                                density=1e1,
                                mesh=pv.Box()))
        contact_sim.append(cubes[i])


        # add contact between cubes and plane
        contact_sim.detect_contact_between(cubes[i], plane).using(
            GeneralRigidBodyPlaneContact,
            k=1e4,
            nu=nu,
        )

        # add gravity to cube
        contact_sim.add_forcing_to(cubes[i]).using(
            GravityForces, acc_gravity=-9.81 * np.array([0.0, 0.0, 1.0])
        )

        # Add callback functions for plotting position of the cube rigid body later on
        cubes_post_processing_dicts.append(defaultdict(list))  # list which collected data will be append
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

    t = np.array(cubes_post_processing_dicts[0]["time"])
    fig, ax = plt.subplots(figsize=(10, 6))

    for cube_post_processing_dict, nu in zip(cubes_post_processing_dicts, damping_values):
        position_simulated = np.array(cube_post_processing_dict["position"])
        if nu>0:
            label = fr"$\nu = 10^{{{int(np.log10(nu))}}}$"
        else:
            label = fr"$\nu = 0$"
        ax.plot(
            t,
            position_simulated[:, 2, 0],
            linewidth=2,
            label=label
        )

    # Labels and title
    ax.set_title("Cube Vertical Position vs Time", fontsize=16)
    ax.set_xlabel("Time [s]", fontsize=14)
    ax.set_ylabel("z [m]", fontsize=14)

    # Grid
    ax.grid(True, linestyle="--", alpha=0.6)

    # Legend outside
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        frameon=True
    )

    # Tight layout to fit legend
    plt.tight_layout()

    plt.savefig("plot_damping.png", dpi=300, bbox_inches="tight")
    plt.show()


    datafile = PovraySceneDataFile(
        "cube_plane_contact_damping", times=t
    )
    # add cube mesh data
    for i,cube in enumerate(cubes):
        datafile.add_dynamic_mesh("cube_"+str(i), cubes[i], cubes_post_processing_dicts[i])

    #add ground plane
    datafile.add_static_mesh("ground_plane",Geometry(mesh=pv.Box((-15, 15, -2, 2, -0.1, 0.1))))

    # create new scene
    class CubeAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self,name):
            texture_path = None
            normal_path = None
            if "cube" in name:
                def color_func(frame):
                    def _color_func(face):
                        #transparent red mesh
                        return 0,[[1,0,0,0.5]]
                    return _color_func
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

        def static_mesh(self,name):
            texture_path = None
            normal_path = None
            def color_func(face):
                #static mesh appearence
                return 0,[[0.5,0.5,0.5,0]]
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

    scene = PovrayScene(FPS=20, appearence=CubeAppearence())

    # Add camera
    location = [0, 60, 10]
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
        rendering_name="cube_plane_contact_damping",
        multiprocessing_flag=True,
    )
