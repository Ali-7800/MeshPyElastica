import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class CubeSquarePlateContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Constraints
):
    pass


if __name__ == "__main__":
    contact_sim = CubeSquarePlateContactCase()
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

    # create cube
    cube = GeneralRigidBody(position = -2 * direction,
                            director=np.eye(3),
                            density=1e1,
                            mesh=pv.Box())
    contact_sim.append(cube)

    half_width = 20
    square_plate = GeneralRigidBody(position = np.array([0,0,-1.1]),
                            director=np.eye(3),
                            density=1e5, #make it very dense to minimize the torque due to the weight of the cube
                            mesh = pv.Box((-half_width, half_width, -half_width, half_width, -0.1, 0.1)), #for rendering
                            SDF=SDF.Box(half_width,half_width,0.1))
    contact_sim.append(square_plate)

    # Detect contact between two rigid bodies with friction
    contact_sim.detect_contact_between(cube, square_plate).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e4,
        nu=1e2,
    )

    #Only allow the square plate to rotate
    contact_sim.constrain(square_plate).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([True, True, True]),
        rotational_constraint_selector=np.array([False, True, True]),
    )

    g = 9.81
    contact_sim.add_forcing_to(cube).using(
        GravityForces,
        acc_gravity = np.array([0,0,-g])
    )

    omega_0 = 0.01
    square_plate.omega_collection[..., 0] = np.array([-omega_0, 0, 0])

    # Add callback functions for plotting position of the rigid bodies later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    square_plate_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(square_plate).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=square_plate_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    #create plot
    t = np.array(cube_post_processing_dict["time"])

    s = -2+ (g/omega_0)*t - (g/omega_0**2)*np.sin(omega_0*t)
    x_analytical = s*np.cos(omega_0*t)
    y_analytical  = -s*np.sin(omega_0*t)
    plt.plot(x_analytical,y_analytical,label="Analytical Path")
    position_simulated = np.array(cube_post_processing_dict["position"])
    plt.plot(position_simulated[:,1,0],position_simulated[:,2,0],"--",label="Simulated Path")
    plt.title("Cube Path Comparison")
    plt.grid()
    plt.legend()
    plt.xlabel("x [m]", fontsize=16)
    plt.ylabel("y [m]", fontsize=16)
    plt.savefig("plot.png", dpi=300)
    plt.show()

    datafile = PovraySceneDataFile(
        "cube_on_tilting_plate", times=t
    )
    # add cube mesh data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    # add square_plate mesh data
    datafile.add_dynamic_mesh("square_plate", square_plate, square_plate_post_processing_dict)

    # create new scene
    class CubeAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None
            
            if "cube" in name:
                def color_func(frame:int):
                    def _color_func(face:int):
                        return 0,[[1, 0, 0, 0.5]]  # red transparent mesh
                    return _color_func
            else:
                def color_func(frame:int):
                    def _color_func(face:int): # grey mesh
                        return 0,[[0.5, 0.5, 0.5, 0]]  
                    return _color_func

            smooth_triangle = False  # no smooth triangle since cube shape
            return texture_path, normal_path, color_func, smooth_triangle
        

    scene = PovrayScene(FPS=20, appearence=CubeAppearence())

    # Add camera
    location = [30, 0, 5]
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
        rendering_name="cube_on_tilting_plate",
        multiprocessing_flag=True,
    )
