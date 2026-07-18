import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
    Interactions,
    NoInteraction,
    DynamicMeshCallBack,
    SceneDynamicMesh,
    SceneSphere,
)
from svt import Scene
from collections import defaultdict
import pyvista as pv


class RockCubeContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping, Interactions
):
    pass


class SphereCallBack(CallBackBaseClass):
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
                system.position_collection[:, 0].copy()
            )
            self.callback_params["radius"].append(system.radius.copy())


if __name__ == "__main__":
    three_body_interaction_sim = RockCubeContactCase()
    direction = np.array([0.0, 1.0, 0.0])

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

    # create cube
    cube = GeneralRigidBody(
        position=-2 * direction,
        director=np.eye(3),
        density=1,
        mesh=pv.Box(),
        SDF=SDF.Box(1, 1, 1),
    )
    three_body_interaction_sim.append(cube)

    # creat rock
    rock_mesh = pv.read("rock.obj")
    rock_mesh_scale = np.zeros(3)
    axis = 0
    for i in range(0, 5, 2):
        rock_mesh_scale[axis] = rock_mesh.bounds[i + 1] - rock_mesh.bounds[i]
        axis += 1
    rock_mesh.scale(2 * np.array([1, 1, 1]) / np.max(rock_mesh_scale), inplace=True)
    rock_mesh.translate(2 * direction - rock_mesh.center)
    rock = GeneralRigidBody(
        position=2 * direction,
        director=np.eye(3),
        density=1e1,
        mesh=rock_mesh,
    )
    three_body_interaction_sim.append(rock)

    # create sphere
    sphere = Sphere(
        center=np.array([2, 0, 3]),
        base_radius=0.4,
        density=1e1,
    )
    three_body_interaction_sim.append(sphere)

    # detect contact between rock and cube
    three_body_interaction_sim.detect_contact_between(rock, cube).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e4,
        nu=0,
    )

    class ConditionalLinearAttraction(NoInteraction):
        """this class applies attractive forces between two rigid bodies given a third system is within some radius of both bodies"""

        def __init__(self, k: float, condition_radius: float):
            self.k = k
            self.condition_radius = condition_radius

        def apply_interaction(
            self, system_one, system_two, system_three, time, **kwargs
        ) -> None:
            d1 = np.linalg.norm(
                system_one.position_collection[:, 0]
                - system_three.position_collection[:, 0]
            )
            d2 = np.linalg.norm(
                system_two.position_collection[:, 0]
                - system_three.position_collection[:, 0]
            )
            if d1 < self.condition_radius and d2 < self.condition_radius:
                # if condition is satisfied attract both bodies
                attractive_force = self.k * (
                    system_two.position_collection[:, 0]
                    - system_one.position_collection[:, 0]
                )
                system_one.external_forces[..., 0] += attractive_force
                system_two.external_forces[..., 0] -= attractive_force

    three_body_interaction_sim.define_interaction_between(
        system_one=cube, system_two=rock, system_three=sphere
    ).using(
        ConditionalLinearAttraction,
        k=1e1,
        condition_radius=3,
    )
    sphere.velocity_collection[..., 0] = np.array(
        [0, 0, -1.0]
    )  # move sphere closer to both bodies so condition is satisfied

    # Add callback functions for plotting position of the mesh rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    three_body_interaction_sim.collect_diagnostics(cube).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    rock_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    three_body_interaction_sim.collect_diagnostics(rock).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=rock_post_processing_dict,
    )

    sphere_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    three_body_interaction_sim.collect_diagnostics(sphere).using(
        SphereCallBack,
        step_skip=step_skip,
        callback_params=sphere_post_processing_dict,
    )

    # finalize simulation
    three_body_interaction_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, three_body_interaction_sim, final_time, total_steps)

    scene = Scene()
    scene.background.color = [1, 1, 1, 0]

    # add cube mesh data
    scene_cube = SceneDynamicMesh("cube", cube, cube_post_processing_dict)
    scene_cube.transmit = 0.5  # some transparency to check for penetration
    scene.append(scene_cube)

    # add rock mesh data
    scene_rock = SceneDynamicMesh("rock", rock, rock_post_processing_dict)
    scene_rock.color = [0.4, 0.4, 0.4]  # grey
    scene_rock.ambient = 0.4
    scene_rock.diffuse = 0.7
    scene_rock.roughness = 0.6
    scene_rock.phong = 0
    scene.append(scene_rock)

    # add sphere data
    scene_sphere = SceneSphere("sphere", sphere_post_processing_dict)
    scene_sphere.color = [1, 1, 0]
    scene_sphere.finish.metallic = True
    scene.append(scene_sphere)

    # Add camera
    camera_id = scene.add_camera(
        location=[30, 0, 0],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[30, 0, 10],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="three_way_interaction",
        multiprocessing_flag=True,
        final_time=final_time,
        frames_per_second=rendering_fps,
    )
