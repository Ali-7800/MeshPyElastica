import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    RodGeneralSurfaceContactWithAnisotropicFriction,
    grid_integrate,
    Grid,
    Searcher,
    SceneStaticMesh,
    SceneRod,
)
from surface_generation import generate_surface
from collections import defaultdict
from svt import Scene
from svt import Cylinder as SceneCylinder


class SnakeSurfaceCase(BaseSystemCollection, Contact, Forcing, CallBacks, Damping):
    pass


"""
This example shows different methods of doing contact on a meshed surface:
    1) "grid_load": uses the "grid" method with a precomputed grid
    2) "grid_compute": uses the "grid" method but computes grid 
        while initalizing the RodGeneralSurfaceContactWithAnisotropicFriction class
    3) "element-wise-search": uses the "element-wise-search" method
    4) "center-radius-search": uses the "center-radius-search" method
Please choose one of these methods and run this example.
"""
method = "center-radius-search"
assert method in [
    "grid-load",
    "grid-compute",
    "element-wise-search",
    "center-radius-search",
], "Please choose on of the methods described above"


if __name__ == "__main__":
    snake_sim = SnakeSurfaceCase()
    period = 2
    b_coeff = np.array([3.4e-3, 3.3e-3, 4.2e-3, 2.6e-3, 3.6e-3, 3.5e-3, 1])
    final_time = 10
    base_length = 0.35
    density = 1000
    n_elem = 50
    E = 1e6
    shear_modulus = 2 * E / 3

    save_data = True
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # Rest of the rod parameters and construct rod
    base_radius = base_length * 0.011
    nu = 3e-3
    direction = np.array([1.0, 0.0, 0.0])
    normal = np.array([0.0, 1.0, 0.0])
    binormal = np.cross(direction, normal)
    start = np.array([0.0, 0.0, 2 * base_radius])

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

    snake_sim.append(snake_rod)

    # Add damping
    snake_sim.dampen(snake_rod).using(
        AnalyticalLinearDamper,
        damping_constant=nu,
        time_step=dt,
    )

    # Add point torque on the rod
    gravitational_acc = -9.80665
    snake_sim.add_forcing_to(snake_rod).using(
        GravityForces, acc_gravity=gravitational_acc * binormal
    )

    snake_direction = binormal  # + direction
    snake_direction /= np.linalg.norm(snake_direction)

    # Add muscle torques
    wave_length = b_coeff[-1]
    snake_sim.add_forcing_to(snake_rod).using(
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

    general_surface = (
        generate_surface()
    )  # using function defined before in surface_generation.py
    snake_sim.append(general_surface)

    slip_velocity_tol = 1e-8
    froude = 0.1
    mu = base_length / (period * period * np.abs(gravitational_acc) * froude)
    kinetic_mu_array = np.array([mu, 1.5 * mu, 20.0 * mu])

    static_mu_array = 0.0 * np.array([mu, mu, mu])

    if method == "grid-load":
        # this method is recommended if multiple simulations on the same surface are expected
        # since the grid computation takes some time and it will be unnecessary.
        loaded_grid = Grid.load("snake_surface_grid.dat")
        snake_sim.detect_contact_between(snake_rod, general_surface).using(
            RodGeneralSurfaceContactWithAnisotropicFriction,
            k=5e2,
            nu=1e-1,
            gamma=0.1,
            method="grid",
            grid=loaded_grid,
            slip_velocity_tol=slip_velocity_tol,
            static_mu_array=static_mu_array,
            kinetic_mu_array=kinetic_mu_array,
        )
    elif method == "grid-compute":
        # grid methods works for any surface, and it scales better with the number of mesh faces
        # but it might be slower than the search methods for smaller meshes or variable rod radius.
        snake_sim.detect_contact_between(snake_rod, general_surface).using(
            RodGeneralSurfaceContactWithAnisotropicFriction,
            k=5e2,
            nu=1e-1,
            gamma=0.1,
            method="grid",
            grid_dimension=2,
            exit_boundary_condition=False,
            slip_velocity_tol=slip_velocity_tol,
            static_mu_array=static_mu_array,
            kinetic_mu_array=kinetic_mu_array,
        )
    elif method == "element-wise-search":
        # since the search is element-wise we give a search radius array for each element
        search_radius = 10 * np.sqrt(
            (2 * snake_rod.radius) ** 2 + (snake_rod.lengths) ** 2
        )
        n_iterations_per_search = 1
        snake_sim.detect_contact_between(snake_rod, general_surface).using(
            RodGeneralSurfaceContactWithAnisotropicFriction,
            k=5e2,
            nu=1e-1,
            gamma=0.1,
            method="element-wise-search",
            search_radius=search_radius,
            n_iterations_per_search=1,
            slip_velocity_tol=slip_velocity_tol,
            static_mu_array=static_mu_array,
            kinetic_mu_array=kinetic_mu_array,
        )
    else:
        # since the search is center-radius we set the search radius to be larger than the
        # snake length and search every 100 timesteps (100dt=1e-2)
        search_radius = 0.7 * base_length
        n_iterations_per_search = 100
        snake_sim.detect_contact_between(snake_rod, general_surface).using(
            RodGeneralSurfaceContactWithAnisotropicFriction,
            k=5e2,
            nu=1e-1,
            gamma=0.1,
            method="center-radius-search",
            search_radius=search_radius,
            n_iterations_per_search=n_iterations_per_search,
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
                self.callback_params["position"].append(
                    system.position_collection.copy()
                )
                self.callback_params["radius"].append(system.radius.copy())
                return

    post_processing_dict = defaultdict(list)  # list which collected data will be append
    # set the diagnostics for rod and collect data
    snake_sim.collect_diagnostics(snake_rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=post_processing_dict,
    )

    # finalize simulation
    snake_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    grid_integrate(time_stepper, snake_sim, final_time, total_steps)

    # Rendering
    t = np.array(post_processing_dict["time"])
    scene = Scene()
    scene.background.color = [1, 1, 1, 0]

    # add snake data
    scene_rod = SceneRod("Snake", post_processing_dict)
    scene_rod.precision = 5
    scene.append(scene_rod)

    # add surface mesh data
    scene_surface = SceneStaticMesh("Simple General Surface", general_surface)
    # will highlight contact relevant faces
    scene_surface.face_color.list = np.array(
        [[0.96, 0.86, 0.74, 0.1], [1, 0.71, 0.76, 0.1]]
    ).T
    scene_surface.finish.ambient = 0.20
    scene_surface.finish.diffuse = 0.75
    scene_surface.finish.specular = 0.20
    scene_surface.finish.roughness = 0.35
    scene_surface.finish.phong = 0
    scene_surface.finish.reflection = 0
    scene_surface.finish.crand = 0.08  # grainy sparkle — push higher (0.1-0.15) for
    #   coarser/more visible grain, lower for fine dust
    scene.append(scene_surface)

    from scipy import interpolate

    snake_position = interpolate.interp1d(
        t, np.array(post_processing_dict["position"]), axis=0
    )

    if "grid" in method:
        loaded_grid = Grid.load("snake_surface_grid.dat")

        # highlight faces in grid with red
        def highlight_indices(t):
            _, face_idx_array, _ = loaded_grid.find_faces(
                position_collection=snake_position(t)
            )
            indices = np.zeros(general_surface.n_faces, dtype=np.int64)
            indices[np.unique(face_idx_array)] = (
                1  # if face is in face_idx_array then it will be highlighted
            )
            return indices

        scene_surface.face_color.indices = highlight_indices
    elif "search" in method:
        searcher = Searcher(method.replace("-search", ""), search_radius)
        from elastica.contact_utils import (
            _node_to_element_position,
        )

        # highlight faces within search radius
        def highlight_indices(t):
            _, face_idx_array = searcher.search(
                element_position=_node_to_element_position(snake_position(t)),
                face_centers=general_surface.face_centers,
            )
            indices = np.zeros(general_surface.n_faces, dtype=np.int64)
            indices[np.unique(face_idx_array)] = (
                1  # if face is in face_idx_array then it will be highlighted
            )
            return indices

        scene_surface.face_color.indices = highlight_indices

    if "grid" in method:
        # render grid
        n_grid = np.int64(np.ceil(loaded_grid.surface_scale / loaded_grid.size))
        # add x grid lines
        for i in range(n_grid[0]):
            current_x = loaded_grid.min_point[0] + i * loaded_grid.size
            grid_line = SceneCylinder(
                "grid_line",
                [current_x, loaded_grid.min_point[1], loaded_grid.min_point[2]],
                [
                    current_x,
                    loaded_grid.min_point[1] + loaded_grid.surface_scale[1],
                    loaded_grid.min_point[2],
                ],
                radius=1e-3,
            )
            grid_line.color = [0, 0, 0]
            scene.append(grid_line)
        # add y grid lines
        for i in range(n_grid[1]):
            current_y = loaded_grid.min_point[1] + i * loaded_grid.size
            grid_line = SceneCylinder(
                "grid_line",
                [loaded_grid.min_point[0], current_y, loaded_grid.min_point[2]],
                [
                    loaded_grid.min_point[0] + loaded_grid.surface_scale[0],
                    current_y,
                    loaded_grid.min_point[2],
                ],
                radius=1e-3,
            )
            grid_line.color = [0, 0, 0]
            scene.append(grid_line)

    # Add top viewpoint
    top_camera_id = scene.add_camera(
        location=lambda t: (
            np.mean(snake_position(t), axis=1) + np.array([0, 0, 5])
        ),  # moves with snake center
        angle=30,
        look_at=lambda t: np.mean(snake_position(t), axis=1),
        sky=[0, 0, -1],
        name="top",
    )

    # add sunlight
    scene.add_light(
        camera_id=top_camera_id,
        location=np.array([5, 5, 10]),
        color=[0.8, 0.8, 0.8],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="snake_on_simple_general_surface_{0}_method".format(method),
        multiprocessing_flag=True,
        final_time=final_time,
        frames_per_second=rendering_fps,
    )
