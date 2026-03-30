import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    Geometry,
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import matplotlib.pyplot as plt

class PlaneContactCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    contact_sim = PlaneContactCase()

    final_time = 10
    base_length = 2
    density = 1e6
    n_elem = 100
    E = 1e7
    poisson_ratio = 0.5
    shear_modulus = E / 2 * (poisson_ratio + 1.0)

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create cube
    x0 = -10
    cube = GeneralRigidBody(position = np.array([x0,0.0,1.0]),
                                director=np.eye(3),
                                density=1e1,
                                mesh=pv.Box())
    contact_sim.append(cube)

    #create plane below cube
    plane = Plane(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    )

    contact_sim.append(plane)

    # detect contact between cube and plane
    mu = 0.1
    gamma = 1e5
    contact_sim.detect_contact_between(cube, plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e4,
        nu=1e1,
        velocity_damping_coefficient=gamma,
        friction_coefficient=mu,
    )

    v0 = 6
    cube.velocity_collection[..., 0] += np.array(
        [v0, 0, 0]
    )  # start cube with some velocity to show friction effects

    # Add gravity to cube
    g=9.81
    contact_sim.add_forcing_to(cube).using(
        GravityForces, acc_gravity=-g * np.array([0.0, 0.0, 1.0])
    )

    # Add callback functions for plotting position of the cube later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    #plot results
    t = np.array(cube_post_processing_dict["time"])
    position_simulated = np.array(cube_post_processing_dict["position"])
    final_position = x0+mu*cube.mass[0]**2*g/(2*gamma) + v0**2/(2*mu*g) #found by equating work due to frictional force with the initial kinetic energy
    plt.plot(t,position_simulated[:,0,0],"-",label="Position")
    plt.plot(t,final_position+np.zeros_like(t),"--",label="Analytical Final Position")

    plt.title("Cube Position vs Time")
    plt.grid()
    plt.legend()
    plt.xlabel("t [s]", fontsize=16)
    plt.ylabel("x [m]", fontsize=16)
    plt.savefig("plot.png", dpi=300)
    plt.show()

    datafile = PovraySceneDataFile(
        "cube_friction_work",
        times=t,
    )
    # add cube simulation data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    #add ground plane
    datafile.add_static_mesh("ground_plane",Geometry(mesh=pv.Box((-15, 15, -2, 2, -0.1, 0.1))))

    # create new scene
    class CubeAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self,name):
            texture_path = None
            normal_path = None
            if "cube" in name:
                def color_func(frame):
                    def _color_func(face):
                        #transparent red mesh
                        return 0,[[1,0,0,0.5]]
                    return _color_func
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

        def static_mesh(self,name):
            texture_path = None
            normal_path = None
            def color_func(face):
                #static mesh appearence
                return 0,[[0.5,0.5,0.5,0]]
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

    scene = PovrayScene(FPS=20, appearence=CubeAppearence())

    # Add camera
    location = [0, 60, 10]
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
        rendering_name="cube_friction_work",
        multiprocessing_flag=True,
    )
