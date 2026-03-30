import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    RodRigidBodyFreeJoint,
    GeneralRigidBody,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import matplotlib.pyplot as plt

class TranslationCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping):
    pass

if __name__ == "__main__":
    translation_sim = TranslationCase()

    final_time = 10
    base_length = 2
    density = 1e6
    n_elem = 100
    E = 1e7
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

    # Rest of the rod parameters and construct rod
    base_radius = base_length * 0.01
    base_area = np.pi * base_radius**2
    I = np.pi / 4 * base_radius**4
    volume = base_area * base_length
    nu = 3e-3

    direction = np.array([0.0, 1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)
    start = np.array([0.0, 1.0, 0.0])

    volume = base_area * base_length

    rod = CosseratRod.straight_rod(
        n_elem,
        start,
        direction,
        normal,
        base_length,
        base_radius,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )

    translation_sim.append(rod)

    # Add damping
    translation_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        damping_constant=nu,
        time_step=dt,
    )

    # create cube
    cube = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1e1,
        mesh = pv.Box(),
    )
    translation_sim.append(cube)

    # connect cube and rod
    vector_to_point_from_CoM = cube.director_collection[...,0]@direction #vector to point needs to be in body frame
    translation_sim.connect(
        rod, cube, first_connect_idx=0, second_connect_idx=0
    ).using(
        RodRigidBodyFreeJoint,
        k=1e4,
        nu=1e2,
        vector_to_point_from_CoM = vector_to_point_from_CoM , 
    )

    # pull rod upwards
    translation_sim.add_forcing_to(rod).using(
        UniformForces,
        force=1e2,
        direction=direction,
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
                self.callback_params["velocity"].append(
                    system.velocity_collection.copy()
                )
                self.callback_params["radius"].append(system.radius.copy())
                return

    rod_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    # set the diagnostics for rod and collect data
    translation_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
    )

    class CubeCallBack(CallBackBaseClass):
        """ """

        def __init__(self, step_skip: int, callback_params: dict, **kwargs):
            CallBackBaseClass.__init__(self)
            self.every = step_skip
            self.callback_params = callback_params
            self.kwargs = kwargs

        def make_callback(
            self,
            system,
            time,
            current_step: int,
        ):
            if current_step % self.every == 0:
                self.callback_params["time"].append(time)
                self.callback_params["step"].append(current_step)
                self.callback_params["position"].append(system.position_collection.copy())
                self.callback_params["velocity"].append(
                    system.velocity_collection.copy()
                )
                self.callback_params["directors"].append(system.director_collection.copy())
                self.callback_params["vertices"].append(system.position_collection+system.director_collection[..., 0].T @ (system.mesh.points.T-system.center_of_mass))
                self.callback_params["connection_point_position"].append(system.position_collection[..., 0]+system.director_collection[..., 0].T@vector_to_point_from_CoM)
                self.callback_params["connection_point_velocity"].append(
                    system.velocity_collection[..., 0]+
                    np.cross(system.omega_collection[...,0],system.director_collection[..., 0].T@vector_to_point_from_CoM))


    # Add callback functions for plotting position of the cube rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    translation_sim.collect_diagnostics(cube).using(
        CubeCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    # finalize simulation
    translation_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, translation_sim, final_time, total_steps)

    #create plots
    t = np.array(rod_post_processing_dict["time"]) 
    rod_first_element_y_position = np.array(rod_post_processing_dict["position"])[:,1,0]
    rod_first_element_y_velocity = np.array(rod_post_processing_dict["velocity"])[:,1,0]
    cube_connection_point_y_position = np.array(cube_post_processing_dict["connection_point_position"])[:,1]
    cube_connection_point_y_velocity = np.array(cube_post_processing_dict["connection_point_velocity"])[:,1]
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # --- Position ---
    axs[0].plot(t, rod_first_element_y_position, linewidth=2, label="Rod (y-pos)")
    axs[0].plot(t, cube_connection_point_y_position, linewidth=2, linestyle="--", label="Cube (y-pos)")
    axs[0].set_ylabel("Position [m]", fontsize=13)
    axs[0].set_title("Connection Point Position and Velocity vs Time", fontsize=15)
    axs[0].grid(True, linestyle="--", alpha=0.6)

    # --- Velocity ---
    axs[1].plot(t, rod_first_element_y_velocity, linewidth=2, label="Rod (y-vel)")
    axs[1].plot(t, cube_connection_point_y_velocity, linewidth=2, linestyle="--", label="Cube (y-vel)")
    axs[1].set_ylabel("Velocity [m/s]", fontsize=13)
    axs[1].set_xlabel("Time [s]", fontsize=13)
    axs[1].grid(True, linestyle="--", alpha=0.6)

    # --- Shared legend ---
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")

    # Layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save
    plt.savefig("plot_position_velocity_translation.png", dpi=300, bbox_inches="tight")
    plt.close()

    datafile = PovraySceneDataFile(
        "rod_pulling_cube", times=t
    )
    # add rod data
    datafile.add_rod_group("rod", [rod_post_processing_dict])

    # add pipe mesh surface data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    # create new scene
    class CubeAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            def color_func(frame):
                def _color_func(face):
                    return 0,[[1, 0, 0, 0]]  # red mesh
                return _color_func

            smooth_triangle = False  # no smooth triangle since cube shape
            return texture_path, normal_path, color_func, smooth_triangle

    scene = PovrayScene(FPS=20, appearence=CubeAppearence())

    # Add camera
    location = [20, 5, 0]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 1, 0],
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
        rendering_name="rod_pulling_cube",
        multiprocessing_flag=True,
    )
