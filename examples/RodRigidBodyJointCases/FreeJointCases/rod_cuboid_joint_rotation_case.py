import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    RodRigidBodyFreeJoint,
    GeneralRigidBody,
    RigidBodyPointSpring,
    SceneDynamicMesh,
    SceneRod,
)
from collections import defaultdict
from svt import Scene
import matplotlib.pyplot as plt


class RotationCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    rotation_sim = RotationCase()

    final_time = 20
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
    start = 0.5 * direction + 1 * binormal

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

    rotation_sim.append(rod)

    # Add damping
    rotation_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        damping_constant=nu,
        time_step=dt,
    )

    # create cuboid
    cuboid = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1e1,
        mesh=pv.Box(bounds=(-0.5, 0.5, -0.5, 0.5, -3, 3)),
    )
    rotation_sim.append(cuboid)

    # connect cuboid and rod
    vector_to_rod_connection_point_from_CoM = cuboid.director_collection[..., 0] @ (
        start - cuboid.position_collection[..., 0]
    )  # vector to point needs to be in body frame
    rotation_sim.connect(rod, cuboid, first_connect_idx=0, second_connect_idx=0).using(
        RodRigidBodyFreeJoint,
        k=1e4,
        nu=1e2,
        vector_to_point_from_CoM=vector_to_rod_connection_point_from_CoM,
    )

    # constrain cuboid position at a point off the center of mass
    point_position = -2 * binormal
    vector_to_constraint_point_from_CoM = cuboid.director_collection[..., 0] @ (
        point_position - cuboid.position_collection[..., 0]
    )
    rotation_sim.add_forcing_to(cuboid).using(
        RigidBodyPointSpring,
        k=1e4,
        nu=1e2,
        vector_to_point_from_CoM=vector_to_constraint_point_from_CoM,
        point_position=point_position,
    )

    # pull rod upwards
    rotation_sim.add_forcing_to(rod).using(
        EndpointForces,
        start_force=np.zeros(3),
        end_force=1e1 * direction,
        ramp_up_time=1,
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
    rotation_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
    )

    class CuboidCallBack(CallBackBaseClass):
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
                self.callback_params["position"].append(
                    system.position_collection.copy()
                )
                self.callback_params["velocity"].append(
                    system.velocity_collection.copy()
                )
                self.callback_params["directors"].append(
                    system.director_collection.copy()
                )
                self.callback_params["vertices"].append(
                    system.position_collection
                    + system.director_collection[..., 0].T
                    @ (system.mesh.points.T - system.center_of_mass)
                )
                self.callback_params["connection_point_position"].append(
                    system.position_collection[..., 0]
                    + system.director_collection[..., 0].T
                    @ vector_to_rod_connection_point_from_CoM
                )
                self.callback_params["connection_point_velocity"].append(
                    system.velocity_collection[..., 0]
                    + np.cross(
                        system.omega_collection[..., 0],
                        system.director_collection[..., 0].T
                        @ vector_to_rod_connection_point_from_CoM,
                    )
                )
                self.callback_params["constraint_point_position"].append(
                    system.position_collection[..., 0]
                    + system.director_collection[..., 0].T
                    @ vector_to_constraint_point_from_CoM
                )
                self.callback_params["constraint_point_velocity"].append(
                    system.velocity_collection[..., 0]
                    + np.cross(
                        system.omega_collection[..., 0],
                        system.director_collection[..., 0].T
                        @ vector_to_constraint_point_from_CoM,
                    )
                )

    # Add callback functions for plotting position of the cuboid rigid body later on
    cuboid_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    rotation_sim.collect_diagnostics(cuboid).using(
        CuboidCallBack,
        step_skip=step_skip,
        callback_params=cuboid_post_processing_dict,
    )

    # finalize simulation
    rotation_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, rotation_sim, final_time, total_steps)

    # create plots
    t = np.array(rod_post_processing_dict["time"])
    rod_first_element_y_position = np.array(rod_post_processing_dict["position"])[
        :, 1, 0
    ]
    rod_first_element_y_velocity = np.array(rod_post_processing_dict["velocity"])[
        :, 1, 0
    ]
    cuboid_connection_point_y_position = np.array(
        cuboid_post_processing_dict["connection_point_position"]
    )[:, 1]
    cuboid_connection_point_y_velocity = np.array(
        cuboid_post_processing_dict["connection_point_velocity"]
    )[:, 1]
    cuboid_constraint_point_y_position = np.array(
        cuboid_post_processing_dict["constraint_point_position"]
    )[:, 1]
    cuboid_constraint_point_y_velocity = np.array(
        cuboid_post_processing_dict["constraint_point_velocity"]
    )[:, 1]
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # --- Position ---
    axs[0].plot(
        t,
        rod_first_element_y_position,
        linewidth=2,
        label="Rod Connection Point (y-pos)",
    )
    axs[0].plot(
        t,
        cuboid_connection_point_y_position,
        linewidth=2,
        linestyle="--",
        label="Cuboid Connection Point (y-pos)",
    )
    axs[0].plot(
        t,
        cuboid_constraint_point_y_position,
        linewidth=2,
        linestyle="-",
        label="Cuboid Constraint Point (y-pos)",
    )
    axs[0].set_ylabel("Position [m]", fontsize=13)
    axs[0].set_title("Position and Velocity vs Time", fontsize=15)
    axs[0].grid(True, linestyle="--", alpha=0.6)

    # --- Velocity ---
    axs[1].plot(t, rod_first_element_y_velocity, linewidth=2, label="Rod (y-vel)")
    axs[1].plot(
        t,
        cuboid_connection_point_y_velocity,
        linewidth=2,
        linestyle="--",
        label="Cuboid Connection Point (y-vel)",
    )
    axs[1].plot(
        t,
        cuboid_constraint_point_y_velocity,
        linewidth=2,
        linestyle="-",
        label="Cuboid Constraint Point (y-vel)",
    )
    axs[1].set_ylabel("Velocity [m/s]", fontsize=13)
    axs[1].set_xlabel("Time [s]", fontsize=13)
    axs[1].grid(True, linestyle="--", alpha=0.6)

    # --- Shared legend ---
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")

    # Layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save
    plt.savefig("plot_position_velocity_rotation.png", dpi=300, bbox_inches="tight")
    plt.close()

    scene = Scene()
    scene.background.transparent = True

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

    # add rod data
    scene.append(SceneRod("rod", rod_post_processing_dict))

    # add cube data
    scene.append(SceneDynamicMesh("cuboid", cuboid, cuboid_post_processing_dict))

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="rod_pulling_cuboid",
        final_time=final_time,
        multiprocessing_flag=True,
        frames_per_second=rendering_fps,
    )
