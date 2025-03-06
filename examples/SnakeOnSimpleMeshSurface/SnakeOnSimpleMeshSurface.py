import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    MeshSurface,
    Mesh2DFromPoints,
    compute_grid_size,
    RodMeshSurfaceContactGridMethodWithAnisotropicFriction,
    mesh_surface_integrate,
    plot_video_with_surface,
)
class SimpleSurfaceCase(
    BaseSystemCollection, Constraints, Contact, Forcing, CallBacks, Damping
):
    pass

simple_surface_sim = SimpleSurfaceCase()
period = 2
b_coeff = np.array([3.4e-3, 3.3e-3, 4.2e-3, 2.6e-3, 3.6e-3, 3.5e-3, 1])
final_time = (20 + 0.01) * period
base_length = 0.35
density = 1000
n_elem  = 50
E = 1e6
poisson_ratio = 0.5
shear_modulus = E / (poisson_ratio + 1.0)

save_data = True
povray_viz  = True
current_path = os.getcwd()
save_folder =os.path.join(current_path, "data")
os.makedirs(save_folder, exist_ok=True)



dt = 1e-4
total_steps = int(final_time / dt)
time_step = np.float64(final_time / total_steps)
rendering_fps = 20
step_skip = int(1.0 / (rendering_fps * time_step))

# Rest of the rod parameters and construct rod
base_radius =  base_length * 0.011
base_area = np.pi * base_radius ** 2
I = np.pi / 4 * base_radius ** 4
volume = base_area * base_length
nu = 3e-3


direction = np.array([1.0, 0.0, 0.0])
normal = np.array([0.0, 1.0, 0.0])
binormal = np.cross(direction,normal)
start = np.array([0.0,0.0,-0.47])

volume = base_area * base_length

snake_rod = CosseratRod.straight_rod(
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

simple_surface_sim.append(snake_rod)

# Add damping
simple_surface_sim.dampen(snake_rod).using(
    AnalyticalLinearDamper,
    damping_constant=nu,
    time_step=dt,
)

# Add point torque on the rod    
gravitational_acc = -9.80665
simple_surface_sim.add_forcing_to(snake_rod).using(
        GravityForces, acc_gravity=gravitational_acc*binormal)

snake_direction = binormal #+ direction
snake_direction /= np.linalg.norm(snake_direction)

# Add muscle torques
wave_length = b_coeff[-1]
simple_surface_sim.add_forcing_to(snake_rod).using(
    MuscleTorques,
    base_length=base_length,
    b_coeff=b_coeff[:-1],
    period=period,
    wave_number=2.0 * np.pi / (wave_length),
    phase_shift=0.0,
    rest_lengths=snake_rod.rest_lengths,
    ramp_up_time=period,
    direction=snake_direction,
    with_spline=True,
)

# Seed random numbers for reproducibility
rng = np.random.default_rng(seed=0)

# Define a simple Gaussian surface with some noise
n = 40
x = np.linspace(-3, 3, num=n)
y = np.linspace(-3, 3, num=n)
xx, yy = np.meshgrid(x, y)
A,a, b = -0.5, 2,1
zz = A * np.exp(-0.5 * ((xx / a) ** 2.0 + (yy / b) ** 2.0)) - 0.01*np.random.uniform(size=xx.shape)

# Get the points as a 2D NumPy array (N by 3)
points = np.c_[xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]

mesh = Mesh2DFromPoints(points)
mesh.translate(mesh.center-np.max(zz)*binormal) #translate so top point is at z=0
grid_size = compute_grid_size(snake_rod)
mesh_surface = MeshSurface(mesh,grid_dimension=2,grid_size=grid_size)
simple_surface_sim.append(mesh_surface)


slip_velocity_tol = 1e-8
froude = 0.1
mu = base_length / (period * period * np.abs(gravitational_acc) * froude)
kinetic_mu_array = np.array(
    [mu, 1.5 * mu, 20.0 * mu])

static_mu_array = 0.0*np.array([mu, mu, mu])

simple_surface_sim.detect_contact_between(snake_rod,mesh_surface).using(
        RodMeshSurfaceContactGridMethodWithAnisotropicFriction,
        k=5e0,
        nu=1e-1,
        gamma = 0.1,
        grid_dimension = 2,
        exit_boundary_condition = True,
        slip_velocity_tol=slip_velocity_tol,
        static_mu_array=static_mu_array,
        kinetic_mu_array=kinetic_mu_array,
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
            self.callback_params["com"].append(system.compute_position_center_of_mass())
            self.callback_params["com_velocity"].append(
                system.compute_velocity_center_of_mass()
            )

            total_energy = (
                system.compute_translational_energy()
                + system.compute_rotational_energy()
                + system.compute_bending_energy()
                + system.compute_shear_energy()
            )
            self.callback_params["total_energy"].append(total_energy)
            self.callback_params["directors"].append(system.director_collection.copy())
            self.callback_params["internal_force"].append(system.internal_forces.copy())
            self.callback_params["external_force"].append(system.external_forces.copy())


            return


post_processing_dict = defaultdict(list)  # list which collected data will be append
# set the diagnostics for rod and collect data
simple_surface_sim.collect_diagnostics(snake_rod).using(
    RodCallBack,
    step_skip=step_skip,
    callback_params=post_processing_dict,
)

# finalize simulation
simple_surface_sim.finalize()

# Run the simulation
time_stepper = PositionVerlet()
mesh_surface_integrate(time_stepper, simple_surface_sim, final_time, total_steps)
post_processing_dict_list = [post_processing_dict]

# plotting the videos
filename_video = "snake.mp4"

plot_video_with_surface(
    rods_history = post_processing_dict_list,
    video_name=filename_video,
    fps=rendering_fps,
    step=1,
    vis3D=True,
    surface_vertices = mesh.vertices,
    x_limits=[-3, 3],
    y_limits=[-3, 3],
    z_limits=[-5, 1],
)


if save_data:
    import pickle
    # Save data as npz file
    data = {}
    data["time"] = np.array(post_processing_dict_list[0]["time"])
    
    #add snake data
    snake_data = {}
    snake_data["position"] = post_processing_dict_list[0]["position"]
    snake_data["radius"] = post_processing_dict_list[0]["radius"]
    data["snake_data"] = snake_data

    #add mesh surface data
    mesh_surface_data = {}
    mesh_surface_data["vertices"] = np.array(mesh.vertices)
    mesh_surface_data["texture_vertices"] = np.array(mesh.texture_vertices)
    mesh_surface_data["vertex_normals"] = np.array(mesh.vertex_normals)
    mesh_surface_data["face_indices"] = np.array(mesh.face_indices)
    data["mesh_surface_data"] = mesh_surface_data
    
    filename = "data/snake.dat"
    if os.path.exists(filename):
        os.remove(filename)
    file = open(filename, "wb")
    pickle.dump(data, file)
    file.close()

