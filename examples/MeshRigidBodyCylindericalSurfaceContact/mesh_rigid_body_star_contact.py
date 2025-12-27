import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    MeshFromFile,
    MeshRigidBodyCallBack,
    MeshRigidBody,
    MeshRigidBodyCylindericalSurfaceContact,
)
from numba import njit
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence


class MeshRigidBodyStarContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping
):
    pass


if __name__ == "__main__":
    contact_sim = MeshRigidBodyStarContactCase()
    y_axis = np.array([0.0, 1.0, 0.0])
    x_axis = np.array([1.0, 0.0, 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    base_length = 2
    base_radius = 0.5
    star_mesh = MeshFromFile(filepath=r"star.stl")
    star_rigid_body = MeshRigidBody(star_mesh, star_mesh.center, np.eye(3), 1, 1)
    contact_sim.append(star_rigid_body)
    rock_mesh = MeshFromFile(filepath=r"rock.obj")
    rock_mesh.rescale(2 * np.array([1, 1, 1]) / np.max(rock_mesh.scale))
    rock_mesh.translate(-0.2 * x_axis + 2 * y_axis - rock_mesh.center)

    final_time = 10

    povray_viz = True
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    rock_rigid_body = MeshRigidBody(
        rock_mesh,
        center_of_mass=rock_mesh.center,
        mass_second_moment_of_inertia=np.eye(3),
        density=1,
        volume=1,
    )
    contact_sim.append(rock_rigid_body)

    # contact between star and rock
    @njit(cache=True)
    def radius_function(z, theta):
        return np.cos(2 * np.pi / 5) / (
            np.cos((2 * np.arcsin(np.cos(5 * theta)) + 3 * np.pi) / (10))
        )

    @njit(cache=True)
    def normal_function(z, theta):
        s = np.sin(5 * theta)
        nx = np.zeros_like(theta)
        ny = np.zeros_like(theta)
        cusp = np.where(np.abs(s) < 1e-5)[0]
        A = 2 * np.pi / 5
        B = (2 * np.arcsin(np.cos(5 * theta)) + 3 * np.pi) / 10
        rt = np.cos(A) / np.cos(B)
        Bp = -np.sign(np.sin(5 * theta))  # branch-aware derivative
        rpt = np.cos(A) * np.sin(B) / np.cos(B) ** 2 * Bp
        tx = rpt * np.cos(theta) - rt * np.sin(theta)
        ty = rpt * np.sin(theta) + rt * np.cos(theta)
        nx = ty
        ny = -tx
        nx[cusp] = np.cos(theta[cusp])
        ny[cusp] = np.sin(theta[cusp])
        norm = np.sqrt(nx**2 + ny**2)
        return (nx / norm, ny / norm, np.zeros_like(theta))

    contact_sim.detect_contact_between(star_rigid_body, rock_rigid_body).using(
        MeshRigidBodyCylindericalSurfaceContact,
        k=1e4,
        nu=1e1,
        surface_tol=1e-5,
        z_axis_lagrangian=z_axis,
        x_axis_lagrangian=x_axis,
        length=1,
        radius_function=radius_function,
        normal_function=normal_function,
    )

    rock_rigid_body.velocity_collection[..., 0] = -y_axis
    star_rigid_body.omega_collection[..., 0] = 0.3 * z_axis

    # Add callback functions for plotting position of the mesh rigid body later on
    star_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(star_rigid_body).using(
        MeshRigidBodyCallBack,
        step_skip=step_skip,
        callback_params=star_post_processing_dict,
    )

    rock_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(rock_rigid_body).using(
        MeshRigidBodyCallBack,
        step_skip=step_skip,
        callback_params=rock_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    if povray_viz:
        datafile = PovraySceneDataFile(
            "star_rock_contact", times=np.array(rock_post_processing_dict["time"])
        )
        # add star data
        datafile.add_dynamic_mesh("star", star_mesh, star_post_processing_dict)

        # add rock mesh data
        datafile.add_dynamic_mesh("rock", rock_mesh, rock_post_processing_dict)

        # create new scene
        class MyAppearence(DefaultAppearence):
            def __init__(self) -> None:
                DefaultAppearence.__init__(self)

            def dynamic_mesh(self, name):
                texture_path = None
                normal_path = None

                if name == "star":

                    def color_func(frame):
                        return [1, 0, 0, 0.5]  # red mesh

                else:

                    def color_func(frame):
                        return [0.3, 0.3, 0.3, 0]  # grey mesh

                smooth_triangle = False
                return texture_path, normal_path, color_func, smooth_triangle

        scene = PovrayScene(FPS=20, appearence=MyAppearence())

        # Add camera
        location = [0, 0, 30]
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
            rendering_name="star_rock_contact",
            multiprocessing_flag=True,
        )
