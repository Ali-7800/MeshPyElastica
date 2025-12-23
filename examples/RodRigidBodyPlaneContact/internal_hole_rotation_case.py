import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    Mesh,
    MeshRigidBodyCallBack,
    MeshRigidBody,
    RodMeshRigidBodyPlaneContact,
)
import pyvista as pv
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence


class RodMeshRigidBodyPlaneContactCase(
    BaseSystemCollection, Contact, Constraints, CallBacks, Damping
):
    pass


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
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["radius"].append(system.radius.copy())
            return


if __name__ == "__main__":
    contact_sim = RodMeshRigidBodyPlaneContactCase()
    # create cube mesh
    direction = np.array([0.0, 0.0, 1.0])
    normal = np.array([0.0, 1.0, 0.0])
    cube_mesh = Mesh(pv.Box(), invert_normals=True)
    cube_mesh.translate(-cube_mesh.center)

    final_time = 10
    base_length = 4
    density = 1e3
    n_elem = 100
    E = 1e5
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

    rod = CosseratRod.straight_rod(
        n_elem,
        -2 * direction,
        direction,
        normal,
        base_length,
        0.01 * base_length,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )
    contact_sim.append(rod)

    contact_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=0.1,
        rotational_damping_constant=0.1,
        time_step=dt,
    )

    # create mesh rigid body
    cube_rigid_body = MeshRigidBody(
        cube_mesh,
        center_of_mass=cube_mesh.center,
        mass_second_moment_of_inertia=16e1 * np.eye(3),
        density=1e1,
        volume=8,
    )
    contact_sim.append(cube_rigid_body)

    # connect mesh rigid body and rod
    contact_sim.detect_contact_between(rod, cube_rigid_body).using(
        RodMeshRigidBodyPlaneContact,
        k=1e3,
        nu=1e1,
        direction_to_plane_center=normal,
        distance_to_plane_center=1,
        plane_normal_lagrangian=-normal,
        plane_width_direction=direction,
        plane_width=1,
        plane_length_direction=np.array([1.0, 0.0, 0.0]),
        plane_length=1,
        max_penetration_depth=1e-1,
    )
    contact_sim.detect_contact_between(rod, cube_rigid_body).using(
        RodMeshRigidBodyPlaneContact,
        k=1e3,
        nu=1e1,
        direction_to_plane_center=-normal,
        distance_to_plane_center=1,
        plane_normal_lagrangian=normal,
        plane_width_direction=direction,
        plane_width=1,
        plane_length_direction=np.array([1.0, 0.0, 0.0]),
        plane_length=1,
        max_penetration_depth=1e-1,
    )

    cube_rigid_body.omega_collection[..., 0] = np.array([1.0, 0.0, 0.0])

    # Add callback functions for plotting position of the mesh rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube_rigid_body).using(
        MeshRigidBodyCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    rod_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    if povray_viz:
        datafile = PovraySceneDataFile(
            "cube_rod_hole_contact_rotation",
            times=np.array(cube_post_processing_dict["time"]),
        )
        # add rod data
        datafile.add_rod_group("rod", [rod_post_processing_dict])
        # add cube mesh data
        datafile.add_dynamic_mesh("cube", cube_mesh, cube_post_processing_dict)

        # create new scene
        class CubeAppearence(DefaultAppearence):
            def __init__(self) -> None:
                DefaultAppearence.__init__(self)

            def dynamic_mesh(self, name):
                texture_path = None
                normal_path = None

                def color_func(frame):
                    return [1, 0, 0, 0.5]  # red mesh

                smooth_triangle = False  # no smooth triangle since cube shape
                return texture_path, normal_path, color_func, smooth_triangle

        scene = PovrayScene(FPS=20, appearence=CubeAppearence())

        # Add camera
        location = [10, 0, 0]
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
            rendering_name="cube_rod_hole_contact_rotation",
            multiprocessing_flag=True,
            WIDTH=800,
            HEIGHT=800,
        )
