import numpy as np
import os
from elastica import *
from numba import njit
from mesh_pyelastica import (
    MeshSurface,
    MeshFromFile,
    compute_grid_size,
    RodMeshSurfaceContactGridMethod,
)
from svt import (
    plot_video_with_surface,
    PovraySceneDataFile
)


class PipeCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping
):
    pass


pipe_sim = PipeCase()
#import pipe mesh
mesh = MeshFromFile(filepath=r"pipe.stl",invert_normals=True)
mesh.rescale(1e-3*np.array([1,1,1])) #convert to m
mesh.translate(-mesh.center) #center the mesh at origin

final_time = 4
base_length = 40e-3
density = 1e6
n_elem = 100
E = 1e7
poisson_ratio = 0.5
shear_modulus = E / 2*(poisson_ratio + 1.0)

save_data = True
povray_viz = True
current_path = os.getcwd()
save_folder = os.path.join(current_path, "data")
os.makedirs(save_folder, exist_ok=True)


dt = 1e-5
total_steps = int(final_time / dt)
time_step = np.float64(final_time / total_steps)
rendering_fps = 20
step_skip = int(1.0 / (rendering_fps * time_step))

# Rest of the rod parameters and construct rod
base_radius = 0.5e-3
base_area = np.pi * base_radius**2
I = np.pi / 4 * base_radius**4
volume = base_area * base_length
nu = 3e-3

direction = np.array([0.0, 1.0,-0.01])
direction /= np.linalg.norm(direction)
normal = np.array([1.0, 0.0, 0.0])
binormal = np.cross(direction, normal)
start = np.array([0.0, -mesh.scale[1]/2-2*base_length/3, -2e-3+mesh.scale[2]/2])

volume = base_area * base_length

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
    damping_constant=nu,
    time_step=dt,
)

#create mesh surface
grid_size = compute_grid_size(rod)
mesh_surface = MeshSurface(mesh, grid_dimension=3, grid_size=grid_size)
pipe_sim.append(mesh_surface)

#push rod into pipe
class ConstantVelocityPush(NoForces):
    def __init__(self,
                 direction,
                 speed,
                 stop_time,
                 ramp_up_time,
                 n_elem):
        """ """
        super(ConstantVelocityPush, self).__init__()
        self.direction = direction
        self.speed = speed
        self.stop_time = stop_time
        self.ramp_up_time = ramp_up_time
        self.n_elem = n_elem

    def apply_forces(self, system: SystemType, time=0.0):
        if time < self.stop_time:
            self.compute_forces(
                system.velocity_collection,
                self.direction,
                self.speed,
                time,
                self.ramp_up_time,
                self.n_elem,
            )
        else:
            self.compute_forces(
                system.velocity_collection,
                self.direction,
                0.0,
                time,
                self.ramp_up_time,
                self.n_elem,
            )

    @staticmethod
    @njit(cache=True)
    def compute_forces(
        velocity_collection,
        direction,
        speed,
        time,
        ramp_up_time,
        n_elem,
    ):
        """ """
        factor = min(time/ramp_up_time,1)
        for i in range(n_elem+1):
            velocity_collection[..., i] = factor * direction * speed

pipe_sim.add_forcing_to(rod).using(
    ConstantVelocityPush,
    direction = direction,
    speed = 0.2*base_length,
    stop_time=final_time,
    ramp_up_time=1,
    n_elem = int(n_elem/3),)

pipe_sim.add_forcing_to(rod).using(
    GravityForces,
    acc_gravity=np.array([0.0, 0.0, -9.80665]))

pipe_sim.detect_contact_between(rod, mesh_surface).using(
    RodMeshSurfaceContactGridMethod,
    k=1e1,
    nu=1e-1,
    grid_dimension=3,
    exit_boundary_condition=False,
    surface_tol = 1e-4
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

# plotting the videos
filename_video = "rod_in_pipe.mp4"

plot_scale = max(mesh.scale)
plot_video_with_surface(
    rods_history=post_processing_dict_list,
    video_name=filename_video,
    fps=rendering_fps,
    step=1,
    vis3D=True,
    surface_vertices=mesh.vertices,
    x_limits=[-plot_scale, plot_scale],
    y_limits=[-plot_scale, plot_scale],
    z_limits=[-plot_scale, plot_scale],
)


if save_data:
    datafile = PovraySceneDataFile("rod_in_pipe",times=np.array(post_processing_dict_list[0]["time"]))
    #add rod data
    datafile.add_rod_group("rod",post_processing_dict_list)
    
    # add pipe mesh surface data
    datafile.add_static_mesh("pipe",mesh)

    #save data
    datafile.save_to("data")
