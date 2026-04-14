import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    AbsoluteAngularMotionLimits,
    DynamicMeshCallBack,
    GeneralRigidBody,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class RotatingPlateAbsoluteMotionCase(
    BaseSystemCollection, Connections, Forcing, CallBacks, Constraints
):
    pass


if __name__ == "__main__":
    absolute_motion_sim = RotatingPlateAbsoluteMotionCase()
    direction = np.array([0.0, 0.0, 1.0])

    final_time = 10
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create top plate
    half_length = 1
    half_width = 0.1
    plate = GeneralRigidBody(position = np.zeros(3),
                            director=np.eye(3),
                            density=1e1,
                            mesh=pv.Box((-half_length, half_length, -half_length, half_length, -half_width, half_width)))
    absolute_motion_sim.append(plate)


    # constrain absolute motion
    absolute_motion_sim.add_forcing_to(plate).using(
        AbsoluteAngularMotionLimits,
        rest_directors = plate.director_collection.copy(),
        kt=1e3,
        nut=1e2,
        angle_limits = np.array([-np.pi/4,np.pi/4]).reshape((2,1)), #plates can at most be pi/4 offset from each other
        rotation_axes = np.array([0,0,1]).reshape((3,1)),
        constrained_director_idx=(0,),
    )

    speed = np.pi/4
    #rotate plate
    plate.omega_collection[..., 0] = speed*direction

    # Add callback functions for plotting position of the rigid bodies later on
    plate_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    
    absolute_motion_sim.collect_diagnostics(plate).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=plate_post_processing_dict,
    )

    # finalize simulation
    absolute_motion_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, absolute_motion_sim, final_time, total_steps)

    #create plot
    t = np.array(plate_post_processing_dict["time"])

    datafile = PovraySceneDataFile(
        "rotating_plates", times=t
    )
    # add top plate mesh data
    datafile.add_dynamic_mesh("plate", plate, plate_post_processing_dict)

    # create new scene
    class  PlateAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None
            
            if "top" in name:
                def color_func(frame:int):
                    def _color_func(face:int):
                        return 0,[[1, 0, 0, 0]]  #red mesh
                    return _color_func
            else:
                def color_func(frame:int):
                    def _color_func(face:int):
                        return 0,[[0, 0, 1, 0]]  #blue mesh
                    return _color_func

            smooth_triangle = False  # no smooth triangle since cube shape
            return texture_path, normal_path, color_func, smooth_triangle
        

    scene = PovrayScene(FPS=20, appearence=PlateAppearence())

    # Add camera
    location = [0, 0, 10]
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
        rendering_name="rotating_plate",
        multiprocessing_flag=True,
    )
