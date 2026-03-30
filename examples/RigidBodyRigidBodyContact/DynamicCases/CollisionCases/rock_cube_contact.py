import numpy as np
import os
from elastica import *
from elastica._linalg import _batch_dot,_batch_cross
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class RockCubeContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping
):
    pass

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



if __name__ == "__main__":
    contact_sim = RockCubeContactCase()
    direction = np.array([0.0, 1.0, 0.0])

    final_time = 10
    povray_viz = True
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
                            density=1,
                            mesh=pv.Box(),
                            SDF=SDF.Box(1,1,1))
    contact_sim.append(cube)

    #creat rock
    rock_mesh = pv.read("rock.obj")
    rock_mesh_scale = np.zeros(3)
    axis = 0
    for i in range(0, 5, 2):
        rock_mesh_scale[axis] = rock_mesh.bounds[i + 1] - rock_mesh.bounds[i]
        axis += 1
    rock_mesh.scale(2 * np.array([1, 1, 1]) / np.max(rock_mesh_scale), inplace=True)
    rock_mesh.translate(2 * direction - rock_mesh.center)
    rock = GeneralRigidBody(position = 2 * direction,
                            director=np.eye(3),
                            density=1e1,
                            mesh=rock_mesh,
    )
    contact_sim.append(rock)

    # connect mesh rigid body and rod
    contact_sim.detect_contact_between(rock, cube).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e4,
        nu=0,
    )

    rock.velocity_collection[..., 0] = -1 * direction
    rock.omega_collection[..., 0] = np.array([1, 1, 1])

    # Add callback functions for plotting position of the mesh rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube).using(
        ContactCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    rock_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(rock).using(
        ContactCallBack,
        step_skip=step_skip,
        callback_params=rock_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    #plot results
    t = np.array(cube_post_processing_dict["time"])
    cube_velocity = np.array(cube_post_processing_dict["velocity"]).T
    rock_velocity = np.array(rock_post_processing_dict["velocity"]).T
    cube_omega = np.array(cube_post_processing_dict["omega"]).T
    rock_omega = np.array(rock_post_processing_dict["omega"]).T
    plt.figure()
    cube_kinetic_energy = 0.5*cube.mass[0]*_batch_dot(cube_velocity,cube_velocity) + 0.5*_batch_dot(cube_omega,cube.mass_second_moment_of_inertia[...,0]@cube_omega)
    rock_kinetic_energy = 0.5*rock.mass[0]*_batch_dot(rock_velocity,rock_velocity) + 0.5*_batch_dot(rock_omega,rock.mass_second_moment_of_inertia[...,0]@rock_omega)
    plt.plot(t,cube_kinetic_energy,"-",label="Cube Kinetic Energy")
    plt.plot(t,rock_kinetic_energy,"-",label="Rock Kinetic Energy")
    plt.plot(t,cube_kinetic_energy+rock_kinetic_energy,"--",label="Total Kinetic Energy")

    plt.title("Energy vs Time")
    plt.grid()
    plt.legend()
    plt.xlabel("t [s]", fontsize=16)
    plt.ylabel("E [J]", fontsize=16)
    plt.savefig("plot_energy.png", dpi=300)
    plt.close()

    fig = plt.figure()
    cube_position =  np.array(cube_post_processing_dict["position"])[...,0].T
    rock_position =  np.array(rock_post_processing_dict["position"])[...,0].T
    cube_linear_momentum = cube.mass[0]*cube_velocity
    rock_linear_momentum = rock.mass[0]*rock_velocity
    cube_directors = np.array(cube_post_processing_dict["directors"])
    rock_directors = np.array(rock_post_processing_dict["directors"])
    N = t.shape[0]
    cube_angular_momentum = _batch_cross(cube_position, cube_linear_momentum)
    rock_angular_momentum = _batch_cross(rock_position, rock_linear_momentum)
    for i in range(N):
        cube_angular_momentum[:,i] += cube_directors[i].T@cube.mass_second_moment_of_inertia[...,0]@cube_omega[...,i]
        rock_angular_momentum[:,i] += rock_directors[i].T@rock.mass_second_moment_of_inertia[...,0]@rock_omega[...,i]
    fig, axs = plt.subplots(3, 2, figsize=(10, 8), sharex='col')

    labels = ['x', 'y', 'z']

    for i in range(3):
        # Linear momentum (left column)
        axs[i, 0].plot(t, cube_linear_momentum[i, :], label="Cube")
        axs[i, 0].plot(t, rock_linear_momentum[i, :], label="Rock")
        axs[i, 0].plot(t,
                    cube_linear_momentum[i, :] + rock_linear_momentum[i, :],
                    label="Total",
                    linestyle='--')
        axs[i, 0].set_ylabel(f"P{labels[i]} [Ns]")
        axs[i, 0].grid(True)

        # Angular momentum (right column)
        axs[i, 1].plot(t, cube_angular_momentum[i, :], label="Cube")
        axs[i, 1].plot(t, rock_angular_momentum[i, :], label="Rock")
        axs[i, 1].plot(t,
                    cube_angular_momentum[i, :] + rock_angular_momentum[i, :],
                    label="Total",
                    linestyle='--')
        axs[i, 1].set_ylabel(f"L{labels[i]} [N·m·s]")
        axs[i, 1].grid(True)

    # Column titles
    axs[0, 0].set_title("Linear Momentum")
    axs[0, 1].set_title("Angular Momentum")

    # X labels (only bottom row)
    axs[2, 0].set_xlabel("Time [s]")
    axs[2, 1].set_xlabel("Time [s]")

    # Put legend only once (top-left plot)
    axs[0, 0].legend(loc="best")

    # Overall title
    fig.suptitle("Momentum vs Time", fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("plot_momentum.png", dpi=300)
    plt.close()

    datafile = PovraySceneDataFile(
        "cube_rock_contact", times=np.array(cube_post_processing_dict["time"])
    )
    # add cube mesh data
    datafile.add_dynamic_mesh("cube", cube, cube_post_processing_dict)

    # add rock mesh data
    datafile.add_dynamic_mesh("rock", rock, rock_post_processing_dict)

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
                        #transparent red mesh for cube
                        return 0,[[1,0,0,0.5]]
                    return _color_func
            else:
                def color_func(frame):
                    def _color_func(face):
                        #grey mesh for rock
                        return 0,[[0.5,0.5,0.5,0]]
                    return _color_func
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle

    scene = PovrayScene(FPS=20, appearence=CubeAppearence())

    # Add camera
    location = [30, 0, 0]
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
        rendering_name="cube_rock_contact",
        multiprocessing_flag=True,
    )
