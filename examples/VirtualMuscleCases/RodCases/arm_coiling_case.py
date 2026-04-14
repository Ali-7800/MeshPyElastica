import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    VirtualMuscle,
    RodVirtualMuscleParallelConnection
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
from elastica.contact_utils import _node_to_element_position

class CoilingCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping,Constraints,Contact):
    pass

if __name__ == "__main__":
    coiling_sim = CoilingCase()

    final_time = 15
    base_length = 2
    density = 1e3
    n_elem = 30
    E = 1e5

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # Rest of the rod parameters and construct rod
    base_radius = base_length * 0.1

    direction = np.array([0.0, -1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)
    start = np.zeros(3)

    arm = CosseratRod.straight_rod(
        n_elem,
        start,
        direction,
        normal,
        base_length,
        base_radius*np.linspace(1,0.4,n_elem),
        density,
        youngs_modulus=E,
    )
    coiling_sim.append(arm)

    # Add damping
    coiling_sim.dampen(arm).using(
        AnalyticalLinearDamper,
        damping_constant=2e0,
        time_step=dt,
    )

    #add spine
    element_positions = 0.5*(arm.position_collection[:,:-1]+arm.position_collection[:,1:])
    spine_length = VirtualMuscle.compute_length(element_positions.T)
    spine = VirtualMuscle(
        passive_length=spine_length,
        active_length=spine_length,
        radius=0.1*base_radius,
        passive_force=lambda x:1e1*E*x, #stiffer than rod to support it
        active_force=lambda x:0, #spine is completely passive
        step_skip=step_skip,
    )
    coiling_sim.add_forcing_to(
        arm
    ).using(
        RodVirtualMuscleParallelConnection,
        np.zeros((n_elem,1,3)),
        start_element_connection_idx=0,
        end_element_connection_idx=n_elem-1,
        virtual_muscle=spine,
        activation_function=lambda t:0,
    )

    # twisting muscle
    twisting_muscle_callbacks = []
    ramp_up_time = 5
    a = 0.9
    element_length = base_length/n_elem
    k = 10*np.pi/base_length
    N_muscles = 2 #need an even number to get pure twist
    for i in range(N_muscles):
        vectors_to_control_points_from_rod_elements = []
        control_points = []
        phi = i*2*np.pi/N_muscles
        for elem_idx in range(n_elem):
            rotation_vector = a*arm.radius[elem_idx]*(np.cos(k*elem_idx*element_length+phi)*normal + np.sin(k*elem_idx*element_length+phi)*binormal)
            vectors_to_control_points_from_rod_elements.append([arm.director_collection[...,elem_idx]@(rotation_vector)]) #control points at the middle of the element
            control_points.append((element_positions[:,elem_idx]+rotation_vector))

        muscle_length = VirtualMuscle.compute_length(control_points)
        muscle = VirtualMuscle(
            passive_length=muscle_length,
            active_length=0.7*muscle_length,
            radius=0.05*base_radius,
            passive_force=lambda x:1e3*x,
            active_force=lambda x:1e4*x,
            step_skip=step_skip,
        )
    
        twisting_muscle_callbacks.append(muscle.callback_dict)
        coiling_sim.add_forcing_to(
            arm
        ).using(
            RodVirtualMuscleParallelConnection,
            vectors_to_control_points_from_rod_elements,
            start_element_connection_idx=0,
            end_element_connection_idx=n_elem-1,
            virtual_muscle=muscle,
            activation_function=lambda t:min(t/ramp_up_time,1),
        )
    
    #bending muscle
    vectors_to_control_points_from_rod_elements = []
    element_positions = 0.5*(arm.position_collection[:,:-1]+arm.position_collection[:,1:])
    control_points = []
    a = 0.5
    for elem_idx in range(n_elem):
        vectors_to_control_points_from_rod_elements.append([arm.director_collection[...,elem_idx]@(a*arm.radius[elem_idx]*normal)]) #control points at the middle of the element
        control_points.append((element_positions[:,elem_idx]+a*arm.radius[elem_idx]*normal))

    bending_muscle_length = VirtualMuscle.compute_length(control_points)
    bending_muscle = VirtualMuscle(
        passive_length=bending_muscle_length,
        active_length=0.8*bending_muscle_length,
        radius=0.05*base_radius,
        passive_force=lambda x:1e3*x,
        active_force=lambda x:5e3*x,
        step_skip=step_skip
    )

    # ramp_up_time = 0.1
    coiling_sim.add_forcing_to(
        arm
    ).using(
        RodVirtualMuscleParallelConnection,
        vectors_to_control_points_from_rod_elements,
        start_element_connection_idx=0,
        end_element_connection_idx=n_elem-1,
        virtual_muscle=bending_muscle,
        activation_function=lambda t:min(t/ramp_up_time,1),
    )

    
    #constrain arm base
    coiling_sim.constrain(arm).using(
        FixedConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,)
    )
    

    # Add callback functions for plotting position of the rod later on
    class ArmCallBack(CallBackBaseClass):
        """ """

        def __init__(
            self, step_skip: int, callback_params: dict, marker_callback_params: dict
        ):
            CallBackBaseClass.__init__(self)
            self.every = step_skip
            self.callback_params = callback_params
            self.marker_callback_params = marker_callback_params

        def make_callback(self, system, time, current_step: int):
            if current_step % self.every == 0:
                self.callback_params["time"].append(time)
                self.callback_params["step"].append(current_step)
                self.callback_params["position"].append(system.position_collection.copy())
                self.callback_params["radius"].append(system.radius.copy())
                self.marker_callback_params["radius"].append(
                    0.02 * np.ones_like(system.radius.copy())
                )
                self.marker_callback_params["position"].append(
                    _node_to_element_position(system.position_collection.copy())
                    - system.radius.copy() * system.director_collection[0, :, :]
                )
                return

    arm_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    marker_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    # set the diagnostics for rod and collect data
    coiling_sim.collect_diagnostics(arm).using(
        ArmCallBack,
        step_skip=step_skip,
        callback_params=arm_post_processing_dict,
        marker_callback_params=marker_post_processing_dict,
    )

    # finalize simulation
    coiling_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, coiling_sim, final_time, total_steps)

    t = np.array(arm_post_processing_dict["time"]) 

    datafile = PovraySceneDataFile(
        "arm_coiling", times=t
    )
    # add arm data
    datafile.add_rod_group("arm", [arm_post_processing_dict])
    datafile.add_rod_group("spine", [spine.callback_dict])
    datafile.add_rod_group("twisting_muscle", twisting_muscle_callbacks)
    datafile.add_rod_group("bending_muscle", [bending_muscle.callback_dict])
    datafile.add_rod_group("marker", [marker_post_processing_dict])

    # create new scene
    class ArmAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def rod_groups(self,name,frame):
            if name == "arm":
                return 0.45,0.39,1,0.8
            elif name == "spine":
                return 0,0,0,0
            elif name == "marker":
                return 1, 0.5,0,0
            elif name == "twisting_muscle":
                return 0,1,0,0
            else:
                return 1,0,0,0
    scene = PovrayScene(FPS=20, appearence=ArmAppearence())

    # Add camera
    side_location = [0, -base_length/2, 5*base_length]
    side_camera_id = scene.add_camera(
        location=side_location,
        angle=30,
        look_at=[0.0, -base_length/2, 0.0],
        sky=[0, 1, 0],
        name="side",
    )

    # add light
    scene.add_light(
        camera_id=side_camera_id,
        location=side_location,
        color=[1, 1, 1],
    )

    # Add camera
    bottom_location = [0, -5*base_length, 0]
    bottom_camera_id = scene.add_camera(
        location=bottom_location,
        angle=30,
        look_at=[0.0, 0, 0.0],
        sky=[0, 1, 0],
        name="bottom",
    )

    # add light
    scene.add_light(
        camera_id=bottom_camera_id,
        location=bottom_location,
        color=[1, 1, 1],
    )

    # add simulation objects to scene
    scene.add_simulation_data(data=datafile.data_dict())

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="arm_coiling",
        multiprocessing_flag=True,
    )
