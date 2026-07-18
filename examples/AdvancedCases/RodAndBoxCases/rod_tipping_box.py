import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    GeneralRigidBodyPlaneContact,
    DynamicMeshCallBack,
    RodGeneralRigidBodyContact,
    GeneralRigidBodyRigidBodyContact,
    SceneRod,
    SceneDynamicMesh,
    Geometry,
)
from functools import partial
import svt
from collections import defaultdict
from rod_classes import *
from rigid_body_classes import BoxCallBack
from signed_distance_functions import *


class RodThroughSquareHoleContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Damping, Constraints, Connections
):
    pass


if __name__ == "__main__":
    # ------------------------------#
    # Simulation Settings
    # ------------------------------#

    contact_sim = RodThroughSquareHoleContactCase()
    final_time = 20
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)
    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # ------------------------------#
    # Ground
    # ------------------------------#

    distance = -1
    ground_normal = np.array([1.0, 0.0, 0.0])
    ground_plane = Plane(distance * ground_normal, ground_normal)
    contact_sim.append(ground_plane)

    # ------------------------------#
    # Box with square hole
    # ------------------------------#

    b_outer = np.array([2, 2, 2]).reshape((3, 1))
    thickness = 0.5

    h = np.array([0.51, 0.51])  # square hole half-widths in y,z
    depth = 1  # hole depth into the wall
    offset = (-0.99, 0)
    box_director = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    box = GeneralRigidBody(
        position=np.array([1, 1.5, 0]),
        director=box_director,
        density=1e-1,
        SDF=HollowBoxWithSquareHoleSDF(b_outer, thickness, h, depth, offset),
        bounds=((-2, 2), (-2, 2), (-2, 2)),
        number_of_points=(100, 100, 100),
    )
    box_mesh_for_rendering = box.mesh
    box.mesh = pv.Box((-2, 2, -2, 2, -2, 2))  # for faster contact computation
    box._mesh_init(centering=True)
    contact_sim.append(box)

    # add gravity to box
    contact_sim.add_forcing_to(box).using(
        GravityForces, acc_gravity=-9.81 * ground_normal
    )

    # contact between cube and ground once it leaves the box
    contact_sim.detect_contact_between(box, ground_plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e5,
        nu=1e3,
        velocity_damping_coefficient=1e5,
        friction_coefficient=0.3,
    )

    # for rendering the box later
    box_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(box).using(
        BoxCallBack,
        step_skip=step_skip,
        callback_params=box_post_processing_dict,
        box_rendering_mesh=box_mesh_for_rendering,
    )

    # ------------------------------#
    # Cube inside box
    # ------------------------------#

    # create cube and place it in box
    cube_half_length = 0.49
    cube = GeneralRigidBody(
        position=np.array([0.0, 1.0, 0.0]),
        director=np.eye(3),
        density=1e1,
        SDF=SDF.Box(cube_half_length, cube_half_length, cube_half_length),
        mesh=pv.Box(
            (
                -cube_half_length,
                cube_half_length,
                -cube_half_length,
                cube_half_length,
                -cube_half_length,
                cube_half_length,
            ),
            level=10,
        ),
    )
    contact_sim.append(cube)

    # add gravity to cube
    contact_sim.add_forcing_to(cube).using(
        GravityForces, acc_gravity=-9.81 * ground_normal
    )

    # contact between cube and box
    contact_sim.detect_contact_between(cube, box).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e5,
        nu=1e3,
    )

    # contact between cube and ground once it leaves the box
    contact_sim.detect_contact_between(cube, ground_plane).using(
        GeneralRigidBodyPlaneContact,
        k=1e5,
        nu=1e3,
        velocity_damping_coefficient=1e5,
        friction_coefficient=0.3,
    )

    # Add callback functions for plotting position of the mesh rigid body later on
    cube_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cube).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=cube_post_processing_dict,
    )

    # ------------------------------#
    # Rod
    # ------------------------------#

    base_length = 3.5
    density = 1e3
    n_elem = 30
    E = 1e5
    poisson_ratio = 0.5
    shear_modulus = E / 2 * (poisson_ratio + 1.0)
    direction = np.array([1.0, 0.0, 0])
    normal = np.array([0.0, 1.0, 0])
    rod = CosseratRod.straight_rod(
        n_elem,
        np.array([-1, -1.5, 1.5]),
        direction,
        normal,
        base_length,
        0.04 * base_length,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )
    contact_sim.append(rod)

    # contact between rod and box
    contact_sim.detect_contact_between(rod, box).using(
        RodGeneralRigidBodyContact,
        k=1e4,
        nu=1e1,
    )

    # contact between rod and cube
    contact_sim.detect_contact_between(rod, cube).using(
        RodGeneralRigidBodyContact,
        k=1e4,
        nu=1e1,
    )

    # rod base constraint
    contact_sim.constrain(rod).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([True, True, True]),
        rotational_constraint_selector=np.array([True, True, True]),
    )

    # rod damping
    contact_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=1e-1,
        rotational_damping_constant=1e-1,
        time_step=dt,
    )
    contact_sim.dampen(rod).using(LaplaceDissipationFilter, filter_order=3)

    # rod forcing
    # define target positions
    target_set = [
        0.5
        * (
            rod.position_collection[..., -1] + rod.position_collection[..., -2]
        ),  # rod last element
        np.array([2, -0.5, 0.0]),  # position on box
        np.array([1, -2.25, 0.0]),  # position to pull box to
    ]

    # define target orientations
    tangent_set = [
        direction,
        np.array([0.0, 1.0, 0]),
        target_set[1] - target_set[2],
    ]
    normal_set = [
        np.array([0.0, 0.0, 1]),
        np.array([0.0, 0.0, 1]),
        np.array([0.0, 0.0, 1]),
    ]

    # define motion speed between targets
    speed = np.array(
        [
            1,
            0.2,
            0.2,
        ]
    )

    # on_flag activation values
    activation = np.array(
        [
            False,
            True,  # box is reached
            False,  # box is pulled
        ]
    )

    on_flag = np.array([False])

    # control rod move between targets
    p = 4e4
    pt = 1e2
    contact_sim.add_forcing_to(rod).using(
        TargetPoseProportionalControl,
        elem_index=n_elem - 1,
        p_linear_value=p,
        p_angular_value=pt,
        target=partial(
            linear_path_between_targets,
            target_set=target_set,
            normal_set=normal_set,
            tangent_set=tangent_set,
            speed=speed,
            activation=activation,
            on_flag=on_flag,
        ),
        ramp_up_time=1e-6,
    )

    # Activatable joint between rod and box which tip the box
    contact_sim.connect(rod, box, n_elem - 1, 0).using(
        RodRigidBodyActivatableJoint,
        k=1e4,
        nu=1e1,
        kt=1e3,
        nut=1e1,
        on_flag=on_flag,
    )

    # rod post processing
    rod_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    marker_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(rod).using(
        ArmCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
        marker_callback_params=marker_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    # ------------------------------#
    # Rendering
    # ------------------------------#

    scene = svt.Scene()
    scene.background.color = [1, 1, 1, 0]
    # add ground data
    scene_ground = svt.Plane("ground", ground_normal, distance)
    scene_ground.color = [0.5, 0.5, 0.5]
    scene_ground.finish.ambient = 0.15
    scene_ground.finish.diffuse = 0.65
    scene_ground.finish.specular = 0.55
    scene_ground.finish.roughness = 0.03
    scene_ground.finish.phong = 0.4
    scene_ground.finish.phong_size = 60
    scene_ground.finish.reflection = 0.01
    scene.append(scene_ground)

    # add cube data
    scene.append(SceneDynamicMesh("cube", cube, cube_post_processing_dict))

    # add box data
    scene_box = SceneDynamicMesh(
        "box", Geometry(box_mesh_for_rendering), box_post_processing_dict
    )
    scene_box.color = [0.2, 0.2, 0.2]
    scene_box.precision = 5
    scene_box.transmit = lambda t: 0.85  # *min(1, max(0,t-10) / 20)
    scene.append(scene_box)

    # add rod data
    scene_rod = SceneRod("rod", rod_post_processing_dict)
    scene_rod.precision = 5
    scene.append(scene_rod)
    marker = SceneRod("marker", marker_post_processing_dict)
    marker.color = [1, 0.5, 0]
    marker.precision = 5
    scene.append(marker)

    # Add camera
    iso_camera_id = scene.add_camera(
        location=[10, -15, -15],
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[1, 0, 0],
        name="isometric",
    )
    # add light
    scene.add_light(
        camera_id=iso_camera_id,
        location=[15, -20, -15],
        color=[1, 1, 0.9],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="rod_tipping_box",
        multiprocessing_flag=True,
        final_time=final_time,
        frames_per_second=rendering_fps,
    )
