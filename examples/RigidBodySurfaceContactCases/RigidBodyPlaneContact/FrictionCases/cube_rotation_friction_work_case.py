import numpy as np
import os
from elastica import *
from elastica._linalg import _batch_product_i_ik_to_k
import pyvista as pv
from mesh_pyelastica import (
    Geometry,
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import matplotlib.pyplot as plt

class ContactCallBack(CallBackBaseClass):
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
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["velocity"].append(system.velocity_collection.copy()[:,0])
            self.callback_params["omega"].append(system.omega_collection.copy()[:,0])
            self.callback_params["directors"].append(system.director_collection.copy()[...,0])
            self.callback_params["vertices"].append(system.position_collection+system.director_collection[..., 0].T @ (system.mesh.points.T-system.center_of_mass))


class PlaneContactCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping):
    pass


if __name__ == "__main__":
    contact_sim = PlaneContactCase()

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
    cube = GeneralRigidBody(position = np.array([0.0,0.0,1.0]),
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

    omega0 = 5
    cube.omega_collection[..., 0] += np.array(
        [0, 0, omega0]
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
        ContactCallBack,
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
    omega = np.array(cube_post_processing_dict["omega"])
    theta = np.cumsum(omega[:,2]*(1/rendering_fps))
    final_angle = omega0**2/(6*mu*g) 
    plt.plot(t,theta,"-",label="Angle")
    plt.plot(t,final_angle+np.zeros_like(t),"--",label="Analytical Final Angle")

    plt.title("Cube Angle vs Time")
    plt.grid()
    plt.legend()
    plt.xlabel("time [s]", fontsize=16)
    plt.ylabel("Angle [rad]", fontsize=16)
    plt.savefig("plot_angle.png", dpi=300)
    plt.show()

    datafile = PovraySceneDataFile(
        "cube_rotation_friction_work",
        times=t,
    )
    # add cube simulation data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    #add ground plane
    datafile.add_static_mesh("ground_plane",Geometry(mesh=pv.Box((-15, 15, -15, 15, -0.1, 0.1))))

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
    location = [0, 0, 15]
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
        rendering_name="cube_rotation_friction_work",
        multiprocessing_flag=True,
    )
