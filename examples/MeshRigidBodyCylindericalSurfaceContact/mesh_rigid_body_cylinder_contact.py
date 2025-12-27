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


class MeshRigidBodyCylinderContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping
):
    pass


# Add callback functions for plotting position of the rod later on
class CylinderCallBack(CallBackBaseClass):
    """ """

    def __init__(self, step_skip: int, callback_params: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            position = np.zeros((2, 3))
            tangent = system.director_collection[2, :, 0]
            position[0, :] = (
                system.position_collection[:, 0] + 0.5 * system.length * tangent
            )
            position[1, :] = (
                system.position_collection[:, 0] - 0.5 * system.length * tangent
            )
            self.callback_params["position"].append(position)
            self.callback_params["radius"].append(system.radius.copy())
            return


if __name__ == "__main__":
    contact_sim = MeshRigidBodyCylinderContactCase()
    x_axis = np.array([0.0, 1.0, 0.0])
    z_axis = np.array([1.0, 0.0, 0.0])
    base_length = 2
    base_radius = 0.5
    cylinder = Cylinder(
        -2 * x_axis - 0.5 * base_length * z_axis,
        direction=z_axis,
        normal=x_axis,
        base_length=base_length,
        base_radius=base_radius,
        density=1,
    )
    contact_sim.append(cylinder)
    rock_mesh = MeshFromFile(filepath=r"rock.obj")
    rock_mesh.rescale(2 * np.array([1, 1, 1]) / np.max(rock_mesh.scale))
    rock_mesh.translate(0.5 * z_axis + 2 * x_axis - rock_mesh.center)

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

    # contact between cylinder and rock
    @njit(cache=True)
    def radius_function(z, theta):
        return base_radius

    @njit(cache=True)
    def normal_function(z, theta):
        return np.cos(theta), np.sin(theta), np.zeros_like(theta)

    contact_sim.detect_contact_between(cylinder, rock_rigid_body).using(
        MeshRigidBodyCylindericalSurfaceContact,
        k=1e3,
        nu=0,
        surface_tol=1e-5,
        z_axis_lagrangian=z_axis,
        x_axis_lagrangian=x_axis,
        length=base_length,
        radius_function=radius_function,
        normal_function=normal_function,
    )

    rock_rigid_body.velocity_collection[..., 0] = -1 * x_axis
    # rock_rigid_body.omega_collection[..., 0] = np.array([1, 1, 1])

    # Add callback functions for plotting position of the mesh rigid body later on
    cylinder_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cylinder).using(
        CylinderCallBack,
        step_skip=step_skip,
        callback_params=cylinder_post_processing_dict,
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
            "cylinder_rock_contact", times=np.array(rock_post_processing_dict["time"])
        )
        # add cylinder data
        datafile.add_cylinder("cylinder", cylinder_post_processing_dict)

        # add rock mesh data
        datafile.add_dynamic_mesh("rock", rock_mesh, rock_post_processing_dict)

        # create new scene
        class MyAppearence(DefaultAppearence):
            def __init__(self) -> None:
                DefaultAppearence.__init__(self)

            def dynamic_mesh(self, name):
                texture_path = None
                normal_path = None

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
            rendering_name="cylinder_rock_contact",
            multiprocessing_flag=True,
        )
