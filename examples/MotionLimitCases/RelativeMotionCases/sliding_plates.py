import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    RelativeLinearMotionConnection,
    DynamicMeshCallBack,
    GeneralRigidBody,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class SlidingPlatesRelativeMotionCase(
    BaseSystemCollection, Connections, Forcing, CallBacks, Constraints
):
    pass


if __name__ == "__main__":
    relative_motion_sim = SlidingPlatesRelativeMotionCase()
    direction = np.array([0.0, 1.0, 0.0])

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
    top_plate = GeneralRigidBody(position = np.zeros(3),
                            director=np.eye(3),
                            density=1e1,
                            mesh=pv.Box((-half_length, half_length, -half_length, half_length, -half_width, half_width)))
    relative_motion_sim.append(top_plate)

    bottom_plate = GeneralRigidBody(position = np.array([0,0,-2*half_width]),
                            director=np.eye(3),
                            density=1e1,
                            mesh = pv.Box((-half_length, half_length, -half_length, half_length, -half_width, half_width)),
                            )
    relative_motion_sim.append(bottom_plate)

    # constrain relative motion
    relative_motion_sim.connect(top_plate,bottom_plate,(0,),(0,)).using(
        RelativeLinearMotionConnection,
        k=1e4,
        nu=1e3,
        translation_limits = np.array([[-half_length,-half_length,-half_length],[half_length,half_length,half_length]]), #plates can at most be 1 half length away from each other
    )

    speed = 1
    #move plates apart
    top_plate.velocity_collection[..., 0] = speed*direction
    bottom_plate.velocity_collection[..., 0] = -speed*direction

    # Add callback functions for plotting position of the rigid bodies later on
    top_plate_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    relative_motion_sim.collect_diagnostics(top_plate).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=top_plate_post_processing_dict,
    )

    bottom_plate_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    relative_motion_sim.collect_diagnostics(bottom_plate).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=bottom_plate_post_processing_dict,
    )

    # finalize simulation
    relative_motion_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, relative_motion_sim, final_time, total_steps)

    #create plot
    t = np.array(top_plate_post_processing_dict["time"])

    datafile = PovraySceneDataFile(
        "sliding_plates", times=t
    )
    # add top plate mesh data
    datafile.add_dynamic_mesh("top_plate", top_plate, top_plate_post_processing_dict)

    # add bottome plate mesh data
    datafile.add_dynamic_mesh("bottom_plate", bottom_plate, bottom_plate_post_processing_dict)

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
        rendering_name="sliding_plates",
        multiprocessing_flag=True,
    )
