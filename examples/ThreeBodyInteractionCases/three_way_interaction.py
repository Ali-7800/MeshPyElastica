from elastica.typing import RigidBodyType, RodType
import numpy as np
import os
from elastica import *
from elastica._linalg import _batch_dot,_batch_cross
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
    Interactions,
    NoInteraction,
    DynamicMeshCallBack
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class RockCubeContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping,Interactions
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
            self.callback_params["position"].append(system.position_collection[:,0].copy())
            self.callback_params["radius"].append(system.radius)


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
    cube = GeneralRigidBody(position = -2 * direction,
                            director=np.eye(3),
                            density=1,
                            mesh=pv.Box(),
                            SDF=SDF.Box(1,1,1))
    three_body_interaction_sim.append(cube)

    #creat rock
    rock_mesh = pv.read("rock.obj")
    rock_mesh_scale = np.zeros(3)
    axis = 0
    for i in range(0, 5, 2):
        rock_mesh_scale[axis] = rock_mesh.bounds[i + 1] - rock_mesh.bounds[i]
        axis += 1
    rock_mesh.scale(2 * np.array([1, 1, 1]) / np.max(rock_mesh_scale), inplace=True)
    rock_mesh.translate(2 * direction - rock_mesh.center)
    rock = GeneralRigidBody(position = 2 * direction,
                            director=np.eye(3),
                            density=1e1,
                            mesh=rock_mesh,
    )
    three_body_interaction_sim.append(rock)

    #create sphere
    sphere = Sphere(
        center= np.array([2,0,3]),
        base_radius=0.4,
        density=1e1,
    )
    three_body_interaction_sim.append(sphere)

    # connect mesh rigid body and rod
    three_body_interaction_sim.detect_contact_between(rock, cube).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e4,
        nu=0,
    )

    class ConditionalLinearAttraction(NoInteraction):
        """this class applies attractive forces between two rigid bodies given a third system is within some radius of both bodies """
        def __init__(self,k:float,condition_radius:float):
            self.k = k
            self.condition_radius = condition_radius
        
        def apply_interaction(self,system_one,system_two,system_three,time,**kwargs) -> None:
            d1 = np.linalg.norm(system_one.position_collection[:,0]-system_three.position_collection[:,0])
            d2 = np.linalg.norm(system_two.position_collection[:,0]-system_three.position_collection[:,0])
            if d1<self.condition_radius and d2<self.condition_radius:
                # if condition is satisfied attract both bodies
                attractive_force = self.k*(system_two.position_collection[:,0]-system_one.position_collection[:,0])
                system_one.external_forces[...,0] +=attractive_force
                system_two.external_forces[...,0] -=attractive_force

    three_body_interaction_sim.define_interaction_between(system_one = cube,system_two=rock,system_three=sphere).using(
        ConditionalLinearAttraction,
        k=1e1,
        condition_radius = 3,
    )
    sphere.velocity_collection[..., 0] = np.array([0,0,-1]) #move sphere closer to both bodies so condition is satisfied
    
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


    datafile = PovraySceneDataFile(
        "cube_rock_contact", times=np.array(cube_post_processing_dict["time"])
    )
    # add cube mesh data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    # add rock mesh data
    datafile.add_dynamic_mesh("rock", rock, rock_post_processing_dict)

    #add sphere data
    datafile.add_sphere("sphere",sphere_post_processing_dict)

    # create new scene
    class CubeAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)
        
        def sphere(self,name,frame):
            return 1,1,0,0 #yellow sphere

        def dynamic_mesh(self,name):
            texture_path = None
            normal_path = None
            if "cube" in name:
                def color_func(frame):
                    def _color_func(face):
                        #transparent red mesh for cube
                        return 0,[[1,0,0,0.5]]
                    return _color_func
            else:
                def color_func(frame):
                    def _color_func(face):
                        #grey mesh for rock
                        return 0,[[0.5,0.5,0.5,0]]
                    return _color_func
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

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
        rendering_name="three_way_interaction",
        multiprocessing_flag=True,
    )
