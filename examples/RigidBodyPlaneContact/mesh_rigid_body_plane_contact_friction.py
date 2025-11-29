import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    MeshFromFile,
    MeshRigidBodyCallBack,
    MeshRigidBody,
    MeshRigidBodyPlaneContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence


class PlaneContactCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    FRICTION_FLAG = True
    contact_sim = PlaneContactCase()
    # import cube mesh
    mesh = MeshFromFile(filepath=r"cube.stl", invert_normals=True)
    mesh.translate(-mesh.center)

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
    mesh_rigid_body = MeshRigidBody(
        mesh,
        center_of_mass=mesh.center,
        mass_second_moment_of_inertia=np.eye(3),
        density=1,
        volume=1,
    )
    contact_sim.append(mesh_rigid_body)

    plane = Plane(
        np.array([0.0, -2.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )

    contact_sim.append(plane)

    # connect mesh rigid body and rod
    contact_sim.detect_contact_between(mesh_rigid_body, plane).using(
        MeshRigidBodyPlaneContact,
        k=1e3,
        nu=1e1,
        velocity_damping_coefficient=1e1 * FRICTION_FLAG,
        friction_coefficient=0.1 * FRICTION_FLAG,
    )

    mesh_rigid_body.velocity_collection[..., 0] += np.array(
        [0, 0, -1]
    )  # start cube with some velocity to show friction effects

    # pull rod upwards
    contact_sim.add_forcing_to(mesh_rigid_body).using(
        GravityForces, acc_gravity=-9.81 * np.array([0, 1.0, 0])
    )

    # Add callback functions for plotting position of the mesh rigid body later on
    mesh_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(mesh_rigid_body).using(
        MeshRigidBodyCallBack,
        step_skip=step_skip,
        callback_params=mesh_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    if povray_viz:
        datafile = PovraySceneDataFile(
            "cube_plane_contact_with_friction_{0}".format(FRICTION_FLAG),
            times=np.array(mesh_post_processing_dict["time"]),
        )
        # add cube mesh surface data
        datafile.add_dynamic_mesh("cube", mesh, mesh_post_processing_dict)

        # create new scene
        class CubeAppearence(DefaultAppearence):
            def __init__(self) -> None:
                DefaultAppearence.__init__(self)

            def dynamic_mesh(self, name):
                texture_path = None
                normal_path = None

                def color_func(frame):
                    return [1, 0, 0, 0]  # red mesh

                smooth_triangle = False  # no smooth triangle since cube shape
                return texture_path, normal_path, color_func, smooth_triangle

        scene = PovrayScene(FPS=20, appearence=CubeAppearence())

        # Add camera
        location = [30, 1, 0]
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
            rendering_name="cube_plane_contact_with_friction_{0}".format(FRICTION_FLAG),
            multiprocessing_flag=True,
        )
