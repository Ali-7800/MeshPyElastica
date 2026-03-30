import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    GeneralRigidBody,
    RigidBodyRigidBodyFreeJoint,
    DynamicMeshCallBack,
    RigidBodyPointSpring,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import matplotlib.pyplot as plt

class DoublePendulumCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping):
    pass

if __name__ == "__main__":
    double_pendulum_sim = DoublePendulumCase()

    final_time = 100

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    direction = np.array([0.0, 1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)


    # create links for first pendulum
    link_mesh = pv.Box(bounds=(-0.5,0.5,-3,3,-0.5,0.5))
    link_1_1_position = 10*binormal
    link_1_1 = GeneralRigidBody(
        position=link_1_1_position,
        director=np.eye(3),
        density=1e1,
        mesh = link_mesh,
    )
    theta_1 = np.pi/4
    link_1_2_position = link_1_1_position-3*direction + 3*(np.cos(theta_1)*direction+np.sin(theta_1)*binormal)
    link_1_2_director = np.array([
        [1,0,0],
        [0,np.cos(theta_1),-np.sin(theta_1)],
        [0,np.sin(theta_1),np.cos(theta_1)],
    ])
    link_1_2 = GeneralRigidBody(
        position=link_1_2_position,
        director=link_1_2_director,
        density=1e1,
        mesh = link_mesh,
    )
    double_pendulum_sim.append(link_1_1)
    double_pendulum_sim.append(link_1_2)

    #create second pendulum
    link_2_1_position = -10*binormal
    link_2_1 = GeneralRigidBody(
        position=link_2_1_position,
        director=np.eye(3),
        density=1e1,
        mesh = link_mesh,
    )
    theta_2 = theta_1 + 1e-2 #small change in initial condition
    link_2_2_position = link_2_1_position-3*direction + 3*(np.cos(theta_2)*direction+np.sin(theta_2)*binormal)
    link_2_2_director = np.array([
        [1,0,0],
        [0,np.cos(theta_2),-np.sin(theta_2)],
        [0,np.sin(theta_2),np.cos(theta_2)],
    ])
    link_2_2 = GeneralRigidBody(
        position=link_2_2_position,
        director=link_2_2_director,
        density=1e1,
        mesh = link_mesh,
    )
    double_pendulum_sim.append(link_2_1)
    double_pendulum_sim.append(link_2_2)

    # connect pendulum links
    connection_point_1 = link_1_1_position-3*direction
    connection_point_2 = link_2_1_position-3*direction
    double_pendulum_sim.connect(
        link_1_1, link_1_2, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyFreeJoint,
        k=1e3*link_1_1.mass[0]*9.81,
        nu=1e2,
        vector_to_point_from_system_one_CoM = link_1_1.director_collection[...,0]@(connection_point_1-link_1_1.position_collection[...,0]), 
        vector_to_point_from_system_two_CoM = link_1_2.director_collection[...,0]@(connection_point_1-link_1_2.position_collection[...,0]),
    )
    double_pendulum_sim.connect(
        link_2_1, link_2_2, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyFreeJoint,
        k=1e3*link_1_1.mass[0]*9.81,
        nu=1e2,
        vector_to_point_from_system_one_CoM = link_2_1.director_collection[...,0]@(connection_point_2-link_2_1.position_collection[...,0]), 
        vector_to_point_from_system_two_CoM = link_2_2.director_collection[...,0]@(connection_point_2-link_2_2.position_collection[...,0]),
    )

    #constrain first links
    top_position_1 = link_1_1_position + 3*direction
    top_position_2 = link_2_1_position + 3*direction
    double_pendulum_sim.add_forcing_to(link_1_1).using(
        RigidBodyPointSpring,
        k=1e3*link_1_1.mass[0]*9.81,
        nu=1e2,
        vector_to_point_from_CoM=link_1_1.director_collection[...,0]@(top_position_1-link_1_1.position_collection[...,0]),
        point_position=top_position_1,
    )
    double_pendulum_sim.add_forcing_to(link_2_1).using(
        RigidBodyPointSpring,
        k=1e3*link_1_1.mass[0]*9.81,
        nu=1e2,
        vector_to_point_from_CoM=link_2_1.director_collection[...,0]@(top_position_2-link_2_1.position_collection[...,0]),
        point_position=top_position_2,
    )

    links = [link_1_1,link_1_2,link_2_1,link_2_2]
    post_processing_dicts = []
    for link in links:
        double_pendulum_sim.add_forcing_to(link).using(
            GravityForces,
            acc_gravity = -9.81*direction
        )

        # Add callback functions for plotting position of the tip position later on
        post_processing_dicts.append(defaultdict(list))  # list which collected data will be append
        double_pendulum_sim.collect_diagnostics(link).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=post_processing_dicts[-1],
        )

    # finalize simulation
    double_pendulum_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, double_pendulum_sim, final_time, total_steps)

    #create plots
    t = np.array(post_processing_dicts[0]["time"]) 

    datafile = PovraySceneDataFile(
        "double_pendulum", times=t
    )
    # add link data
    names = ["link_1_1","link_1_2","link_2_1","link_2_2"]
    for link,post_processing_dict,name in zip(links,post_processing_dicts,names):
        # add link data
        datafile.add_dynamic_mesh(name, link, post_processing_dict)

    # create new scene
    class DoublePendulumAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            if name[:6] == "link_1":
                def color_func(frame):
                    def _color_func(face):
                        return 0,[[1, 0, 0, 0.5]]  # red transparent mesh
                    return _color_func
            else:
                def color_func(frame):
                    def _color_func(face):
                        return 0,[[0, 0, 1, 0.5]]  # blue transparent mesh
                    return _color_func
            

            smooth_triangle = False  # no smooth triangle since cube shape
            return texture_path, normal_path, color_func, smooth_triangle

    scene = PovrayScene(FPS=20, appearence=DoublePendulumAppearence())

    # Add camera
    location = [80, -3, 0]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, -3.0, 0.0],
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
        rendering_name="double_pendulum",
        multiprocessing_flag=True,
    )
