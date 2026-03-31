import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    GeneralSurface,
    RodGeneralSurfaceContact,
    SDF,
)
from svt import PovraySceneDataFile,PovrayScene,DefaultAppearence
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

class BowlCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping,Constraints):
    pass



if __name__ == "__main__":
    bowl_sim = BowlCase()
    final_time = 5
    base_length = 2
    density = 1e3
    n_elem = 100
    E = 1e6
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
    base_radius = 0.01*base_length

    direction = np.array([1.0, 0.0,0.0])
    direction /= np.linalg.norm(direction)
    normal = np.array([0.0, 1.0, 0.0])
    binormal = np.cross(direction, normal)
    # create bowl surface
    outer_radius = 1
    inner_radius = 0.8
    bowl_surface = GeneralSurface(SDF=SDF.CutHollowSphere(outer_radius,inner_radius,-base_radius))
    bowl_surface.generate_mesh_from_SDF(((-1.1,1.1),(-1.1,1.1),(-1.1,0)),(250,250,10)) #for rendering
    bowl_sim.append(bowl_surface)

    rod = CosseratRod.straight_rod(
        n_elem,
        -0.5*base_length*direction,
        direction,
        normal,
        base_length,
        base_radius,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )

    bowl_sim.append(rod)

    # Add damping
    bowl_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=1e-2,
        rotational_damping_constant=1e-2,
        time_step=dt,
    )

    
    bowl_sim.add_forcing_to(rod).using(
        GravityForces,
        acc_gravity = np.array([0,0,-9.81])
    )

    bowl_sim.detect_contact_between(rod, bowl_surface).using(
        RodGeneralSurfaceContact,
        k=1e4,
        nu=1e2,
        surface_tol=1e-4,
        method = "SDF",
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
    bowl_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=post_processing_dict,
    )

    # finalize simulation
    bowl_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, bowl_sim, final_time, total_steps)

    #plot results
    rod_final_position = post_processing_dict["position"][-1]

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- Bowl (single object: filled annulus) ---
    theta = np.linspace(np.pi, 2*np.pi, 300)

    x_outer = outer_radius * np.cos(theta)
    z_outer = outer_radius * np.sin(theta)

    x_inner = inner_radius * np.cos(theta)
    z_inner = inner_radius * np.sin(theta)

    # Fill between inner and outer radii
    # Combine outer + reversed inner to make a closed shape
    x = np.concatenate([x_outer, x_inner[::-1]])
    z = np.concatenate([z_outer, z_inner[::-1]])

    bowl_patch = Polygon(np.c_[x, z], color="red", alpha=0.3, label="Bowl")
    ax.add_patch(bowl_patch)

    # Optional: draw boundary lines subtly
    ax.plot(x_outer, z_outer, color="red", linewidth=1)
    ax.plot(x_inner, z_inner, color="red", linewidth=1)

    # Get axis limits
    xlim = ax.get_xlim()
    zlim = ax.get_ylim()

    # Axis ranges in data units
    x_range = xlim[1] - xlim[0]
    z_range = zlim[1] - zlim[0]

    # Average pixels per data unit
    fig.canvas.draw()  # ensures renderer exists
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    width_inch = bbox.width
    height_inch = bbox.height

    # Width/height in points
    width_points = width_inch * 72
    height_points = height_inch * 72

    # Points per unit
    points_per_xunit = width_points / x_range
    points_per_zunit = height_points / z_range

    # Use average scaling for roughly circular appearance
    points_per_unit = (points_per_xunit + points_per_zunit) / 2

    # Convert rod radius to linewidth
    lw = 2 * base_radius * points_per_unit

     # --- Rod position (x–z plane) ---
    ax.plot(
        rod_final_position[0, :],
        rod_final_position[2, :],
        linewidth=lw,
        color="C0",
        label="Rod"
    )

    # Labels and title
    ax.set_xlabel("X [m]", fontsize=13)
    ax.set_ylabel("Z [m]", fontsize=13)
    ax.set_title("Final Rod Position in Bowl", fontsize=15)

    # Equal aspect ratio
    ax.set_aspect("equal", adjustable="box")

    # Grid
    ax.grid(True, linestyle="--", alpha=0.6)

    # Legend
    ax.legend(loc="best")

    # Layout and save
    plt.tight_layout()
    plt.savefig("plot_position.png", dpi=300, bbox_inches="tight")
    plt.close()

    datafile = PovraySceneDataFile(
        "rod_in_bowl", times=np.array(post_processing_dict["time"])
    )
    # add rod data
    datafile.add_rod_group("rod", [post_processing_dict])

    # add bowl surface data
    datafile.add_static_mesh("bowl", bowl_surface)

    # create new scene
    class RodInBowlAppearence(DefaultAppearence):
        def __init__(self) -> None:
            self.background_color = [1, 1, 1]

        def static_mesh(self, name):
            texture_path = None
            normal_path = None
            def color_func(face):
                return 0,[[1, 0, 0, 0.5]] #transparent red mesh
            smooth_triangle = False
            return texture_path, normal_path, color_func, smooth_triangle


    scene = PovrayScene(FPS=20, appearence=RodInBowlAppearence())

    # Add side viewpoint
    side_location = [0, 10, 10]
    side_camera_id = scene.add_camera(
        location=side_location,
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="side",
    )

    # add light where camera is located
    scene.add_light(
        camera_id=side_camera_id,
        location=side_location,
        color=[1, 1, 1],
    )


    # add simulation objects
    scene.add_simulation_data(data=datafile.data_dict())

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="rod_in_bowl",
        multiprocessing_flag=True,
    )
