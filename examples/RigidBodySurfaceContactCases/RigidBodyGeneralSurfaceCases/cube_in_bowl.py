import numpy as np
import os
from elastica import *
from elastica._linalg import _batch_norm,_batch_dot
from mesh_pyelastica import (
    GeneralSurface,
    GeneralRigidBody,
    GeneralRigidBodyGeneralSurfaceContact,
    SDF,
)
from svt import PovraySceneDataFile,PovrayScene,DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt


class BowlCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping,Constraints):
    pass


if __name__ == "__main__":
    bowl_sim = BowlCase()
    final_time = 5

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)


    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create bowl surface
    outer_radius = 2.1
    inner_radius = 2
    bowl_surface = GeneralSurface(
                                SDF=SDF.CutHollowSphere(outer_radius,inner_radius,-1),
                                mesh = pv.Sphere(radius=inner_radius, theta_resolution=100, phi_resolution=60).clip(origin=(0,0,-1),normal=(0, 0, 1)) #for rendering purposes, not used in contact
                                )
    bowl_sim.append(bowl_surface)

    cube_start_h = -inner_radius+0.1
    cube = GeneralRigidBody(
        position=np.array([0,0,cube_start_h]),
        director=np.eye(3),
        density=1e1,
        mesh=pv.Box((-0.1,0.1,-0.1,0.1,-0.1,0.1),level=10),
    )
    bowl_sim.append(cube)
    
    #start the cube with some initial velocity
    cube.velocity_collection[...,0] = np.array([-3,0,0])

    g = 9.81
    bowl_sim.add_forcing_to(cube).using(
        GravityForces,
        acc_gravity = np.array([0,0,-g])
    )

    bowl_sim.detect_contact_between(cube, bowl_surface).using(
        GeneralRigidBodyGeneralSurfaceContact,
        k=1e5,
        nu=1e1,
        surface_tol=1e-4,
    )

    post_processing_dict = defaultdict(list)  # list which collected data will be append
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
                self.callback_params["velocity"].append(system.velocity_collection.copy()[:,0])
                self.callback_params["omega"].append(system.omega_collection.copy()[:,0])
                self.callback_params["directors"].append(system.director_collection.copy())
                self.callback_params["vertices"].append(system.position_collection+system.director_collection[..., 0].T @ (system.mesh.points.T-system.center_of_mass))

    # set the diagnostics for cube and collect data
    bowl_sim.collect_diagnostics(cube).using(
        CubeCallBack,
        step_skip=step_skip,
        callback_params=post_processing_dict,
    )

    # finalize simulation
    bowl_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, bowl_sim, final_time, total_steps)


    # Create plots
    t = np.array(post_processing_dict["time"]) 
    cube_height = np.array(post_processing_dict["position"])[:, 2, 0]
    potential_energy = cube.mass[0] * g * (cube_height - cube_start_h)

    cube_velocity = np.array(post_processing_dict["velocity"]).T
    cube_omega = np.array(post_processing_dict["omega"]).T

    kinetic_energy = (
        0.5 * cube.mass[0] * _batch_norm(cube_velocity)**2 +
        0.5 * _batch_dot(cube_omega, cube.mass_second_moment_of_inertia[..., 0] @ cube_omega)
    )

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- Energy Plots ---
    ax.plot(t, kinetic_energy, linewidth=2, label="Kinetic Energy")
    ax.plot(t, potential_energy, linewidth=2, label="Potential Energy")
    ax.plot(t, kinetic_energy + potential_energy, linewidth=2, linestyle="--", label="Total Energy")

    # Labels and title
    ax.set_ylabel("Energy [J]", fontsize=13)  # Corrected label from "Time [s]" to Energy
    ax.set_xlabel("Time [s]", fontsize=13)
    ax.set_title("Cube Energy vs Time", fontsize=15)

    # Grid
    ax.grid(True, linestyle="--", alpha=0.6)

    # Equal aspect ratio
    ax.set_aspect("equal", adjustable="box")

    # Legend
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))  # legend outside right
    plt.tight_layout()  # keeps the figure layout clean

    # Layout adjustment and save
    plt.tight_layout()
    plt.savefig("plot_energy.png", dpi=300, bbox_inches="tight")
    plt.close()

    datafile = PovraySceneDataFile(
        "cube_in_bowl", times=t
    )

    # add cube data
    datafile.add_dynamic_mesh("cube",cube,post_processing_dict)

    # add bowl surface data
    datafile.add_static_mesh("bowl", bowl_surface)

    # create new scene
    class CubeInBowlAppearence(DefaultAppearence):
        def __init__(self) -> None:
            self.background_color = [1, 1, 1]
        
        def dynamic_mesh(self,name):
            texture_path = None
            normal_path = None
            def color_func(frame):
                def _color_func(face):
                    #red transparent mesh
                    return 0,[[1,0,0,0.5]]
                return _color_func
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

        def static_mesh(self, name):
            texture_path = None
            normal_path = None
            def color_func(face):
                return 0,[[0.5, 0.5, 0.5, 0.8]] #grey mesh
            smooth_triangle = False
            return texture_path, normal_path, color_func, smooth_triangle


    scene = PovrayScene(FPS=20, appearence=CubeInBowlAppearence())

    # Add side viewpoint
    side_location = [0, 10, -inner_radius/2]
    side_camera_id = scene.add_camera(
        location=side_location,
        angle=30,
        look_at=[0.0, 0.0, -inner_radius/2],
        sky=[0, 0, 1],
        name="side",
    )

    # add light where camera is located
    scene.add_light(
        camera_id=side_camera_id,
        location=side_location,
        color=[1, 1, 1],
    )


    # add simulation objects
    scene.add_simulation_data(data=datafile.data_dict())

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cube_in_bowl",
        multiprocessing_flag=True,
    )
