import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
    SceneDynamicMesh,
)
import svt
from collections import defaultdict
import matplotlib.pyplot as plt
from elastica._linalg import _batch_dot, _batch_cross


class ContactCallBack(CallBackBaseClass):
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
                system.velocity_collection.copy()[:, 0]
            )
            self.callback_params["omega"].append(system.omega_collection.copy()[:, 0])
            self.callback_params["directors"].append(
                system.director_collection.copy()[..., 0]
            )
            self.callback_params["vertices"].append(
                system.position_collection
                + system.director_collection[..., 0].T
                @ (system.mesh.points.T - system.center_of_mass)
            )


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

    # ground plane
    normal = np.array([0.0, 0.0, 1.0])
    distance = 0.1
    plane = Plane(
        distance * normal,
        normal,
    )
    contact_sim.append(plane)

    # create cubes
    cube = GeneralRigidBody(
        position=np.array([0.0, 0, 2.0]), director=np.eye(3), density=1e1, mesh=pv.Box()
    )
    contact_sim.append(cube)

    # add contact between cubes and plane
    contact_sim.detect_contact_between(cube, plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e4,
        nu=0,
    )

    # make cube move towards plane
    cube.velocity_collection[..., 0] = np.array([0.0, 0.0, -1.0])

    # Add callback functions for plotting position of the cube rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube).using(
        ContactCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    # plot results
    t = np.array(cube_post_processing_dict["time"])
    cube_velocity = np.array(cube_post_processing_dict["velocity"]).T
    cube_omega = np.array(cube_post_processing_dict["omega"]).T
    cube_kinetic_energy = 0.5 * cube.mass[0] * _batch_dot(
        cube_velocity, cube_velocity
    ) + 0.5 * _batch_dot(
        cube_omega, cube.mass_second_moment_of_inertia[..., 0] @ cube_omega
    )
    cube_position = np.array(cube_post_processing_dict["position"])[..., 0].T
    cube_linear_momentum = cube.mass[0] * cube_velocity
    cube_directors = np.array(cube_post_processing_dict["directors"])
    N = t.shape[0]
    cube_angular_momentum = _batch_cross(cube_position, cube_linear_momentum)
    for i in range(N):
        cube_angular_momentum[:, i] += (
            cube_directors[i].T
            @ cube.mass_second_moment_of_inertia[..., 0]
            @ cube_omega[..., i]
        )

    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # --- Kinetic Energy ---
    axs[0].plot(t, cube_kinetic_energy, linewidth=2)
    axs[0].set_ylabel("Energy [J]", fontsize=13)
    axs[0].set_title("Kinetic Energy and Momentum", fontsize=15)
    axs[0].grid(True, linestyle="--", alpha=0.6)

    # --- Linear Momentum (z) ---
    axs[1].plot(t, cube_linear_momentum[2, :], linewidth=2)
    axs[1].set_ylabel("P [N·s]", fontsize=13)
    axs[1].set_xlabel("Time [s]", fontsize=13)
    axs[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    # Save
    plt.savefig("plot_momentum_energy.png", dpi=300, bbox_inches="tight")
    plt.close()

    scene = svt.Scene()
    scene.background.color = [1, 1, 1, 0]

    cube = SceneDynamicMesh("cube", cube, cube_post_processing_dict)
    cube.transmit = 0.5
    scene.append(cube)

    # add ground plane
    scene_plane = svt.Plane("plane", normal, distance)
    scene_plane.color = [0.5, 0.5, 0.5]
    scene.append(scene_plane)

    # Add camera
    camera_id = scene.add_camera(
        location=[0, 60, 1],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[1, 0, 0],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[20, 60, 10],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cube_plane_contact_energy_momentum",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
