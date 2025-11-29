import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    MeshFromFile,
    MeshRigidBodyCallBack,
    RodMeshRigidBodyFreeJoint,
    MeshRigidBody,
    MeshRigidBodyPointSpring,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence


class RotationCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    rotation_sim = RotationCase()
    # import cube mesh
    mesh = MeshFromFile(filepath=r"cube.stl", invert_normals=True)
    mesh.rescale([1, 1, 3])  # rescale to make it rectangular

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

    # Rest of the rod parameters and construct rod
    base_radius = base_length * 0.01
    base_area = np.pi * base_radius**2
    I = np.pi / 4 * base_radius**4
    volume = base_area * base_length
    nu = 3e-3

    direction = np.array([0.0, 1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)
    start = direction + 2 * binormal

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

    # create mesh rigid body
    mesh_rigid_body = MeshRigidBody(
        mesh,
        center_of_mass=mesh.center,
        mass_second_moment_of_inertia=1e3 * np.eye(3),
        density=1e3,
        volume=1,
    )
    rotation_sim.append(mesh_rigid_body)

    # connect mesh rigid body and rod
    connection_point_direction = start - mesh.center
    distance_to_connection_point = np.linalg.norm(connection_point_direction)
    connection_point_direction /= distance_to_connection_point
    rotation_sim.connect(
        rod, mesh_rigid_body, first_connect_idx=0, second_connect_idx=0
    ).using(
        RodMeshRigidBodyFreeJoint,
        k=1e3,
        nu=1e-1,
        distance_to_point_from_center=distance_to_connection_point,
        direction_to_point_from_center=connection_point_direction,
    )

    # constrain mesh rigid body at a point off the center
    rotation_sim.add_forcing_to(mesh_rigid_body).using(
        MeshRigidBodyPointSpring,
        k=1e3,
        nu=1e-1,
        distance_to_point_from_center=2,
        direction_to_point_from_center=-binormal,
        point=-2 * binormal,
    )

    # pull rod upwards
    rotation_sim.add_forcing_to(rod).using(
        UniformForces,
        force=3e1,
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

    # Add callback functions for plotting position of the mesh rigid body later on
    mesh_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    rotation_sim.collect_diagnostics(mesh_rigid_body).using(
        MeshRigidBodyCallBack,
        step_skip=step_skip,
        callback_params=mesh_post_processing_dict,
    )

    # finalize simulation
    rotation_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, rotation_sim, final_time, total_steps)

    if povray_viz:
        datafile = PovraySceneDataFile(
            "rod_pulling_rectangular_prism",
            times=np.array(rod_post_processing_dict["time"]),
        )
        # add rod data
        datafile.add_rod_group("rod", [rod_post_processing_dict])

        # add pipe mesh surface data
        datafile.add_dynamic_mesh("rectangular_prism", mesh, mesh_post_processing_dict)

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
            rendering_name="rod_pulling_rectangular_prism",
            multiprocessing_flag=True,
        )
