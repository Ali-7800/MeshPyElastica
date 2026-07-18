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

    final_time = 5
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create cube
    cube = GeneralRigidBody(
        position=np.array([0.0, 0.0, 1.0]),
        director=np.eye(3),
        density=1e1,
        mesh=pv.Box(),
    )
    contact_sim.append(cube)

    # create plane below cube
    normal = np.array([0.0, 0.0, 1.0])
    plane = Plane(
        np.array([0.0, 0.0, 0.0]),
        normal,
    )

    contact_sim.append(plane)

    # detect contact between cube and plane
    mu = 0.1
    gamma = 1e5
    contact_sim.detect_contact_between(cube, plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e4,
        nu=1e1,
        velocity_damping_coefficient=gamma,
        friction_coefficient=mu,
    )

    omega0 = 5
    cube.omega_collection[..., 0] += np.array(
        [0, 0, omega0]
    )  # start cube with some velocity to show friction effects

    # Add gravity to cube
    g = 9.81
    contact_sim.add_forcing_to(cube).using(
        GravityForces, acc_gravity=-g * np.array([0.0, 0.0, 1.0])
    )

    # Add callback functions for plotting position of the cube later on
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
    omega = np.array(cube_post_processing_dict["omega"])
    theta = np.cumsum(omega[:, 2] * (1 / rendering_fps))
    final_angle = omega0**2 / (6 * mu * g)
    plt.plot(t, theta, "-", label="Angle")
    plt.plot(t, final_angle + np.zeros_like(t), "--", label="Analytical Final Angle")

    plt.title("Cube Angle vs Time")
    plt.grid()
    plt.legend()
    plt.xlabel("time [s]", fontsize=16)
    plt.ylabel("Angle [rad]", fontsize=16)
    plt.savefig("plot_angle.png", dpi=300)
    plt.show()

    scene = svt.Scene()
    scene.background.color = [1, 1, 1, 0]
    cube = SceneDynamicMesh("cube", cube, cube_post_processing_dict)
    cube.transmit = 0.5
    scene.append(cube)

    # add ground plane
    scene_plane = svt.Plane("plane", normal, 0)
    scene_plane.color = [0.5, 0.5, 0.5]
    scene.append(scene_plane)

    # Add camera
    camera_id = scene.add_camera(
        location=[0, 0, 15],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 1, 0],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[10, 10, 20],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="cube_rotation_friction_work",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
