import numpy as np
import os
from elastica import *
from numba import njit
from mesh_pyelastica import (
    GeneralSurface,
    RodGeneralSurfaceContact,
)
from svt import PovraySceneDataFile,PovrayScene,DefaultAppearence
import pyvista as pv

class PipeCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping,Constraints):
    pass



if __name__ == "__main__":
    pipe_sim = PipeCase()
    final_time = 5
    base_length = 40
    density = 1e3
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

    # Rest of the rod parameters and construct rod
    base_radius = 0.25

    direction = np.array([0.0, 1.0, -0.01])
    direction /= np.linalg.norm(direction)
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)
    # import pipe mesh
    pipe_mesh = pv.read(r"pipe.stl")
    pipe_mesh.translate(-np.array(pipe_mesh.center), inplace=True)  # center the mesh at origin
    # create mesh surface
    pipe_surface = GeneralSurface(pipe_mesh)
    pipe_surface.face_normals *= -1 #invert normals
    pipe_sim.append(pipe_surface)

    start = np.array(
        [0.0, -pipe_surface.scale[1] / 2 - 2 * base_length / 3, -1 + pipe_surface.scale[2] / 2]
    )


    rod = CosseratRod.straight_rod(
        n_elem,
        start,
        direction,
        normal,
        base_length,
        base_radius,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )

    pipe_sim.append(rod)

    # Add damping
    pipe_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=0.1,
        rotational_damping_constant=0.1,
        time_step=dt,
    )

    # push rod into pipe
    class ConstantVelocityPush(NoForces):
        def __init__(self,k, velocity, stop_time, ramp_up_time, n_elem):
            """ """
            super(ConstantVelocityPush, self).__init__()
            self.k = k
            self.velocity = velocity
            self.direction = velocity/np.linalg.norm(velocity)
            self.stop_time = stop_time
            self.ramp_up_time = ramp_up_time
            self.n_elem = n_elem

        def apply_forces(self, system, time):
            if time < self.stop_time:
                self.compute_forces(
                    self.k,
                    system.velocity_collection,
                    system.external_forces,
                    self.velocity,
                    self.direction,
                    time,
                    self.ramp_up_time,
                    self.n_elem,
                )

        @staticmethod
        @njit(cache=True)
        def compute_forces(
            k,
            velocity_collection,
            external_forces,
            velocity,
            direction,
            time,
            ramp_up_time,
            n_elem,
        ):
            """ """
            factor = min(time / ramp_up_time, 1)
            for i in range(n_elem + 1):
                external_forces[..., i] += factor*k*(velocity-np.dot(velocity_collection[...,i],direction)*direction)


    pipe_sim.add_forcing_to(rod).using(
        ConstantVelocityPush,
        velocity=0.12*base_length*direction,
        k=1e3,
        stop_time=final_time,
        ramp_up_time=1,
        n_elem=n_elem,
    )

    pipe_sim.constrain(rod).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([True, False, True]),
        rotational_constraint_selector=np.array([True, True, True]),

    )

    pipe_sim.detect_contact_between(rod, pipe_surface).using(
        RodGeneralSurfaceContact,
        k=2e5,
        nu=1e1,
        surface_tol=1e-4,
        method = "grid",
        grid_dimension=3,
        exit_boundary_condition=False,
    )

    # Add callback functions for plotting position of the rod later on
    class RodCallBack(CallBackBaseClass):
        """ """

        def __init__(self, step_skip: int, callback_params: dict):
            CallBackBaseClass.__init__(self)
            self.every = step_skip
            self.callback_params = callback_params

        def make_callback(self, system, time, current_step: int):
            if current_step % self.every == 0:
                self.callback_params["time"].append(time)
                self.callback_params["step"].append(current_step)
                self.callback_params["position"].append(system.position_collection.copy())
                self.callback_params["tangents"].append(system.tangents.copy())
                self.callback_params["radius"].append(system.radius.copy())
                return


    post_processing_dict = defaultdict(list)  # list which collected data will be append
    # set the diagnostics for rod and collect data
    pipe_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=post_processing_dict,
    )

    # finalize simulation
    pipe_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, pipe_sim, final_time, total_steps)
    post_processing_dict_list = [post_processing_dict]


    datafile = PovraySceneDataFile(
        "rod_in_pipe", times=np.array(post_processing_dict_list[0]["time"])
    )
    # add rod data
    datafile.add_rod_group("rod", post_processing_dict_list)

    # add pipe surface data
    datafile.add_static_mesh("pipe", pipe_surface)

    # create new scene
    class RodInPipeAppearence(DefaultAppearence):
        def __init__(self) -> None:
            self.background_color = [0, 0, 0]

        def static_mesh(self, name):
            texture_path = None
            normal_path = None
            def color_func(face):
                return 0,[[1, 0, 0, 0.5]] #transparent red mesh
            smooth_triangle = False
            return texture_path, normal_path, color_func, smooth_triangle


    scene = PovrayScene(FPS=20, appearence=RodInPipeAppearence())

    # add sphere at the end for a better pov visualization
    sphere_position = post_processing_dict["position"][-1][...,-1] +  np.array([0, 3, pipe_surface.scale[0] / 2])
    sphere_dict = {
        "position" : sphere_position,
        "radius" : 2*base_radius
    }
    scene.add_sphere(sphere_dict,lambda x:[1,1,0,0],True)

    # Add side viewpoint
    side_location = [150, 0, 0]
    side_camera_id = scene.add_camera(
        location=side_location,
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="side",
    )

    # add light
    scene.add_light(
        camera_id=side_camera_id,
        location=side_location,
        color=[1, 1, 1],
    )

    # Add pov viewpoint
    camera_location = lambda frame:post_processing_dict["position"][frame][...,-1] + (frame/50)*base_radius*post_processing_dict["tangents"][frame][...,-1]  #last rod node position
    pov_camera_id = scene.add_camera(
        location=camera_location,
        angle=30,
        look_at=sphere_position,#look_at_location,
        sky=[0, 0, 1],
        name="pov",
    )

    # add light where camera is located
    scene.add_light(
        camera_id=pov_camera_id,
        location=camera_location,
        color=[1, 1, 1],
    )


    # add simulation objects
    scene.add_simulation_data(data=datafile.data_dict())

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="rod_in_pipe",
        multiprocessing_flag=True,
    )
