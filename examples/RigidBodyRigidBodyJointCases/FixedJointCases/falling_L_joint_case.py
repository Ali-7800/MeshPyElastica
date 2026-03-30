import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    GeneralRigidBody,
    RigidBodyRigidBodyFixedJoint,
    GeneralRigidBodyPlaneContact,
    DynamicMeshCallBack,
    Geometry,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import matplotlib.pyplot as plt

class LJointCase(BaseSystemCollection, Connections, Forcing, CallBacks, Contact):
    pass

if __name__ == "__main__":
    L_joint_sim = LJointCase()

    final_time = 3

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


    # create links
    width = 1
    length = 6
    density = 1e1
    link_1 = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=density,
        mesh = pv.Box(bounds=(-width/2,width/2,-length/2,length/2,-width/2,width/2)),
    )
    
    link_2 = GeneralRigidBody(
        position=0.5*(length+width)*direction+0.5*(length-width)*binormal,
        director=np.eye(3),
        density=density,
        mesh = pv.Box(bounds=(-width/2,width/2,-width/2,width/2,-length/2,length/2)),
    )
    L_joint_sim.append(link_1)
    L_joint_sim.append(link_2)

    
    # connect links
    connection_point = link_1.position_collection[...,0]+0.5*length*direction
    L_joint_sim.connect(
        link_1, link_2, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyFixedJoint,
        k=1e3*link_1.mass[0],
        nu=1e3,
        kt=1e5*link_1.mass[0],
        nut=1e5,
        vector_to_point_from_system_one_CoM = link_1.director_collection[...,0]@(connection_point-link_1.position_collection[...,0]), 
        vector_to_point_from_system_two_CoM = link_2.director_collection[...,0]@(connection_point-link_2.position_collection[...,0]),
    )

    #ground plane
    ground = Plane(plane_origin=-0.5*length*direction,plane_normal=direction)
    L_joint_sim.append(ground)

    links = [link_1,link_2]
    post_processing_dicts = []
    for link in links:
        L_joint_sim.add_forcing_to(link).using(
            GravityForces,
            acc_gravity = -9.81*direction
        )

        L_joint_sim.detect_contact_between(link,ground).using(
            GeneralRigidBodyPlaneContact,
            k=1e4,
            nu=1e4,
        )


        # Add callback functions for plotting position of the tip position later on
        post_processing_dicts.append(defaultdict(list))  # list which collected data will be append
        L_joint_sim.collect_diagnostics(link).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=post_processing_dicts[-1],
        )

    # finalize simulation
    L_joint_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, L_joint_sim, final_time, total_steps)

    #create plots
    t = np.array(post_processing_dicts[0]["time"]) 

    datafile = PovraySceneDataFile(
        "L_joint", times=t
    )
    # add link data
    names = ["link_1","link_2"]
    for link,post_processing_dict,name in zip(links,post_processing_dicts,names):
        # add link data
        datafile.add_dynamic_mesh(name, link, post_processing_dict)

    datafile.add_static_mesh(name,Geometry(pv.Box((-10,10,-0.1-length/2,-length/2,-10,10))))
    # create new scene
    class LJointAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            if name[:6] == "link_1":
                def color_func(frame):
                    def _color_func(face):
                        return 0,[[1, 0, 0, 0]]  # red mesh
                    return _color_func
            else:
                def color_func(frame):
                    def _color_func(face):
                        return 0,[[0, 0, 1, 0]]  # blue mesh
                    return _color_func
            

            smooth_triangle = False  # no smooth triangle since cube shape
            return texture_path, normal_path, color_func, smooth_triangle

    scene = PovrayScene(FPS=20, appearence=LJointAppearence())

    # Add camera
    location = [30, 0, 0]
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
        rendering_name="L_joint",
        multiprocessing_flag=True,
    )
