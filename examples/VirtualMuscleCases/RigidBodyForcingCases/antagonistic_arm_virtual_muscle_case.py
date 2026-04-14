import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    VirtualMuscle,
    RigidBodyVirtualMuscleForcing,
    GeneralRigidBody,
    RigidBodyPointSpring,
    DynamicMeshCallBack
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class AntagonsticCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping,Constraints):
    pass

if __name__ == "__main__":
    antagonstic_sim = AntagonsticCase()
    muscle_type = "super" #"mono" or "super"
    final_time = 5

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))


    # create arm
    arm = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1060,
        mesh = pv.read(r'lower_arm.stl').scale(1e-3*np.array([1,1,-1])),
    )
    antagonstic_sim.append(arm)
    antagonstic_sim.constrain(arm).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([False, False, False]),
        rotational_constraint_selector=np.array([True, False, True]),
    )


    #constrain cuboid position at a point off the center of mass
    direction = np.array([0,0,-1])
    normal = np.array([0,1,0])
    arm_vertices_world = arm.position_collection+arm.director_collection[..., 0].T @ (arm.mesh.points.T-arm.center_of_mass)
    
    pivot_position = np.array([33.3,-5,0])*1e-3
    antagonstic_sim.add_forcing_to(arm).using(
        RigidBodyPointSpring,
        k=1e4*arm.mass[0],
        nu=1e1*arm.mass[0],
        vector_to_point_from_CoM=arm.director_collection[...,0]@(pivot_position-arm.position_collection[...,0]),
        point_position=pivot_position,
    )

    passive_data = np.loadtxt("{0}_passive.txt".format(muscle_type))
    active_data = np.loadtxt("{0}_active.txt".format(muscle_type))
    muscle_coil_radius = 2.43e-3/2
    muscle_fiber_radius = 0.4
    passive_muscle_length = 40e-3
    muscle_area = np.pi*muscle_fiber_radius**2
    from numpy.polynomial import Polynomial
    active_muscle_length = (1+active_data[0,0]/100)*passive_muscle_length
    passive_x = passive_data[:,0]*passive_muscle_length/100
    passive_y = passive_data[:,1]*muscle_area
    active_x = (active_data[:,0]-active_data[0,0])*active_muscle_length/100
    active_y = (active_data[:,1])*muscle_area
    if muscle_type == "mono":
        passive_function = lambda d : passive_x.dot(passive_y)*d / passive_x.dot(passive_x)
    elif muscle_type == "super":
        passive_function = Polynomial.fit(passive_x,passive_y,deg=3) #because super passive curve is nonlinear
    else:
        raise ValueError("muscle_type must be 'mono' or 'super'")
    active_function = lambda d : active_x.dot(active_y)*d / active_x.dot(active_x)

    test_muscle = VirtualMuscle(
        passive_length=passive_muscle_length,
        radius=muscle_coil_radius,
        active_length=active_muscle_length,
        passive_force=passive_function,
        active_force=active_function,
        step_skip=step_skip
    )

    #connect virtual muscles
    bicep_position = np.array([18.3,-5,0])*1e-3
    bicep_hang_point = bicep_position + direction*passive_muscle_length
    ramp_up_time = 4
    bicep = test_muscle.copy()
    antagonstic_sim.add_forcing_to(arm).using(
        RigidBodyVirtualMuscleForcing,
        vector_to_point_from_CoM=arm.director_collection[...,0]@(bicep_position-arm.position_collection[...,0]),
        point_position=bicep_hang_point,
        virtual_muscle=bicep,
        nu=1e2*arm.mass[0],
        activation_function=lambda t:min(t/ramp_up_time,1),
    )

    tricep_position = np.array([48.3,-5,0])*1e-3
    tricep_hang_point = tricep_position + direction*passive_muscle_length
    tricep = test_muscle.copy()
    antagonstic_sim.add_forcing_to(arm).using(
        RigidBodyVirtualMuscleForcing,
        vector_to_point_from_CoM=arm.director_collection[...,0]@(tricep_position-arm.position_collection[...,0]),
        point_position=tricep_hang_point,
        virtual_muscle=tricep,
        nu=1e1*arm.mass[0],
        activation_function=lambda t:0,
    )

    # Add callback functions for plotting position of the cuboid rigid body later on
    arm_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    antagonstic_sim.collect_diagnostics(arm).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=arm_post_processing_dict,
    )

    # finalize simulation
    antagonstic_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, antagonstic_sim, final_time, total_steps)

    #create plots
    t = np.array(arm_post_processing_dict["time"]) 
    
    datafile = PovraySceneDataFile(
        "virtual_muscle_antagonstic", times=t
    )
    # add rod data
    datafile.add_rod_group("muscles", [bicep.callback_dict,tricep.callback_dict])
    final_bicep_position = bicep.callback_dict["position"][-1]
    print("Bicep Muscle Stroke ({0})".format(muscle_type),100-np.linalg.norm(final_bicep_position[:,-1]-final_bicep_position[:,0])*100/passive_muscle_length)

    # add cubiod data
    datafile.add_dynamic_mesh("arm", arm, arm_post_processing_dict)

    # create new scene
    class CuboidAppearence(DefaultAppearence):
        def __init__(self) -> None:
            self.background_color = [0,0,0]

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            def color_func(frame):
                def _color_func(face):
                    return 0,[[0.9, 0.9, 0.9, 0]]  #white mesh
                return _color_func

            smooth_triangle = False  # no smooth triangle since cuboid shape
            return texture_path, normal_path, color_func, smooth_triangle

    scene = PovrayScene(FPS=20, appearence=CuboidAppearence())

    # Add camera
    location = [0, -0.21,0]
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
        rendering_name="virtual_muscle_antagonstic_{0}".format(muscle_type),
        multiprocessing_flag=True,
        WIDTH = 960,
        HEIGHT = 1080,
    )
