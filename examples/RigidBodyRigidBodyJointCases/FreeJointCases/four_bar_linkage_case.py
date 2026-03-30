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

class FourBarLinkageCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping):
    pass

if __name__ == "__main__":
    four_bar_linkage_sim = FourBarLinkageCase()

    final_time = 10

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


    # create links for 4 bar linkage
    crank_length = 2
    rocker_length = 3
    coupler_length = 4
    ground_length = 4

    #crank
    crank_ground_position =-0.5*ground_length*binormal
    crank = GeneralRigidBody(
        position=crank_ground_position+0.5*crank_length*direction,
        director=np.eye(3),
        density=1e1,
        mesh = pv.Box(bounds=(-0.1,0.1,-crank_length/2,crank_length/2,-0.1,0.1)),
    )
    crank_tip_position = crank_ground_position + crank_length*direction
    four_bar_linkage_sim.append(crank)

    #rocker
    theta_rocker = -np.arctan(crank_length/ground_length)+np.arccos((coupler_length**2-ground_length**2-rocker_length**2-crank_length**2)/(2*rocker_length*np.sqrt(ground_length**2+crank_length**2)))
    rocker_director = np.array([
        [1,0,0],
        [0,np.cos(theta_rocker),np.sin(theta_rocker)],
        [0,-np.sin(theta_rocker),np.cos(theta_rocker)],
    ])
    rocker_ground_position = 0.5*ground_length*binormal
    rocker_vector = (rocker_length*np.cos(theta_rocker))*binormal+(rocker_length*np.sin(theta_rocker))*direction
    rocker = GeneralRigidBody(
        position=rocker_ground_position+0.5*rocker_vector,
        director=rocker_director,
        density=1e1,
        mesh = pv.Box(bounds=(-0.1,0.1,-0.1,0.1,-rocker_length/2,rocker_length/2)),
    )
    rocker_tip_position = rocker_ground_position+rocker_vector
    four_bar_linkage_sim.append(rocker)

    #coupler
    coupler_center_position = 0.5*(rocker_tip_position+crank_tip_position)
    coupler_vector = crank_tip_position-rocker_tip_position
    theta_coupler = -np.arccos(np.dot(coupler_vector,binormal)/coupler_length)
    coupler_director = np.array([
        [1,0,0],
        [0,np.cos(theta_coupler),np.sin(theta_coupler)],
        [0,-np.sin(theta_coupler),np.cos(theta_coupler)],
    ])
    coupler = GeneralRigidBody(
        position=coupler_center_position,
        director=coupler_director,
        density=1e1,
        mesh = pv.Box(bounds=(-0.1,0.1,-0.1,0.1,-coupler_length/2,coupler_length/2)),
    )
    four_bar_linkage_sim.append(coupler)
    
    #connect links together
    four_bar_linkage_sim.connect(
        crank, coupler, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyFreeJoint,
        k=1e4*coupler.mass[0],
        nu=1e2,
        vector_to_point_from_system_one_CoM = crank.director_collection[...,0]@(crank_tip_position-crank.position_collection[...,0]), 
        vector_to_point_from_system_two_CoM = coupler.director_collection[...,0]@(crank_tip_position-coupler.position_collection[...,0]),
    )
    four_bar_linkage_sim.connect(
        rocker, coupler, first_connect_idx=0, second_connect_idx=0
    ).using(
        RigidBodyRigidBodyFreeJoint,
        k=1e4*coupler.mass[0],
        nu=1e2,
        vector_to_point_from_system_one_CoM = rocker.director_collection[...,0]@(rocker_tip_position-rocker.position_collection[...,0]), 
        vector_to_point_from_system_two_CoM = coupler.director_collection[...,0]@(rocker_tip_position-coupler.position_collection[...,0]),
    )

    #constrain links connected to ground
    four_bar_linkage_sim.add_forcing_to(crank).using(
        RigidBodyPointSpring,
        k=1e4*coupler.mass[0],
        nu=1e2,
        vector_to_point_from_CoM=crank.director_collection[...,0]@(crank_ground_position-crank.position_collection[...,0]),
        point_position=crank_ground_position,
    )
    four_bar_linkage_sim.add_forcing_to(rocker).using(
        RigidBodyPointSpring,
        k=1e4*coupler.mass[0],
        nu=1e2,
        vector_to_point_from_CoM=rocker.director_collection[...,0]@(rocker_ground_position-rocker.position_collection[...,0]),
        point_position=rocker_ground_position,
    )

    #start moving crank
    class ConstantAngularVelocityTorqueController(NoForces):
        def __init__(self,angular_velocity,k) -> None:
            super(ConstantAngularVelocityTorqueController).__init__()
            self.angular_velocity = angular_velocity
            self.k = k
        
        def apply_torques(self, system, time) -> None:
            system.external_torques[...,0] += self.k*system.director_collection[...,0]@(self.angular_velocity-system.omega_collection[...,0])
    
    n_revolution = 4
    four_bar_linkage_sim.add_forcing_to(crank).using(
        ConstantAngularVelocityTorqueController,
        k=1e3,
        angular_velocity = 4*(2*np.pi/final_time)*normal
    )

    links = [rocker,crank,coupler]
    post_processing_dicts = []
    for link in links:
        # Add callback functions for plotting position of the tip position later on
        post_processing_dicts.append(defaultdict(list))  # list which collected data will be append
        four_bar_linkage_sim.collect_diagnostics(link).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=post_processing_dicts[-1],
        )

    # finalize simulation
    four_bar_linkage_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, four_bar_linkage_sim, final_time, total_steps)

    #create plots
    t = np.array(post_processing_dicts[0]["time"]) 

    datafile = PovraySceneDataFile(
        "four_bar_linkage", times=t
    )
    # add link data
    names = ["rocker","crank","coupler"]
    for link,post_processing_dict,name in zip(links,post_processing_dicts,names):
        # add link data
        datafile.add_dynamic_mesh(name, link, post_processing_dict)

    # create new scene
    class FourBarAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            def color_func(frame):
                def _color_func(face):
                    return 0,[[1, 0, 0, 0.5]]  # red transparent mesh
                return _color_func
            

            smooth_triangle = False  # no smooth triangle since cube shape
            return texture_path, normal_path, color_func, smooth_triangle

    scene = PovrayScene(FPS=20, appearence=FourBarAppearence())

    # Add camera
    location = [20, 2, 0]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, 2, 0.0],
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
        rendering_name="four_bar_linkage",
        multiprocessing_flag=True,
    )
