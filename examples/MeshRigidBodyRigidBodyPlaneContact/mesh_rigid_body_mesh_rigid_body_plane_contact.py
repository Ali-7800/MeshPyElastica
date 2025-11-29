import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    MeshFromFile,
    MeshRigidBodyCallBack,
    MeshRigidBody,
    MeshRigidBodyMeshRigidBodyPlaneContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence


class MeshRigidBodyMeshRigidBodyPlaneContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping
):
    pass


if __name__ == "__main__":
    contact_sim = MeshRigidBodyMeshRigidBodyPlaneContactCase()
    # import cube mesh

    direction = np.array([0.0, 1.0, 0.0])
    cube_mesh = MeshFromFile(filepath=r"cube.stl", invert_normals=True)
    cube_mesh.rescale(np.array([1, 1, 1]))
    cube_mesh.translate(-2 * direction - cube_mesh.center)
    rock_mesh = MeshFromFile(filepath=r"rock.obj")
    rock_mesh.rescale(2 * np.array([1, 1, 1]) / np.max(rock_mesh.scale))
    rock_mesh.translate(2 * direction - rock_mesh.center)
    print(rock_mesh.scale)

    final_time = 10
    base_length = 2
    density = 1e6
    n_elem = 100
    E = 1e7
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

    # create mesh rigid body
    cube_rigid_body = MeshRigidBody(
        cube_mesh,
        center_of_mass=cube_mesh.center,
        mass_second_moment_of_inertia=np.eye(3),
        density=1,
        volume=1,
    )
    contact_sim.append(cube_rigid_body)

    rock_rigid_body = MeshRigidBody(
        rock_mesh,
        center_of_mass=rock_mesh.center,
        mass_second_moment_of_inertia=np.eye(3),
        density=1,
        volume=1,
    )
    contact_sim.append(rock_rigid_body)

    # connect mesh rigid body and rod
    contact_sim.detect_contact_between(cube_rigid_body, rock_rigid_body).using(
        MeshRigidBodyMeshRigidBodyPlaneContact,
        k=1e3,
        nu=1e1,
        direction_to_plane_center=direction,
        distance_to_plane_center=1,
        plane_normal_lagrangian=direction,
        plane_width_direction=np.array([0.0, 0.0, 1.0]),
        plane_width=1,
        plane_length_direction=np.array([1.0, 0.0, 0.0]),
        plane_length=1,
        max_penetration_depth=1e-1,
    )

    rock_rigid_body.velocity_collection[..., 0] = -1 * direction
    rock_rigid_body.omega_collection[..., 0] = np.array([1, 1, 1])

    # Add callback functions for plotting position of the mesh rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube_rigid_body).using(
        MeshRigidBodyCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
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
            "cube_rock_contact", times=np.array(cube_post_processing_dict["time"])
        )
        # add cube mesh data
        datafile.add_dynamic_mesh("cube", cube_mesh, cube_post_processing_dict)

        # add rock mesh data
        datafile.add_dynamic_mesh("rock", rock_mesh, rock_post_processing_dict)

        # create new scene
        class CubeAppearence(DefaultAppearence):
            def __init__(self) -> None:
                DefaultAppearence.__init__(self)

            def dynamic_mesh(self, name):
                texture_path = None
                normal_path = None

                if name == "cube":

                    def color_func(frame):
                        return [1, 0, 0, 0.5]  # red mesh

                else:

                    def color_func(frame):
                        return [0.3, 0.3, 0.3, 0]  # red mesh

                smooth_triangle = False  # no smooth triangle since cube shape
                return texture_path, normal_path, color_func, smooth_triangle

        scene = PovrayScene(FPS=20, appearence=CubeAppearence())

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
            rendering_name="cube_rock_contact",
            multiprocessing_flag=True,
        )
