import numpy as np
import os
from elastica import *
import pyvista as pv
from mesh_pyelastica import (
    GeneralRigidBody,
    RigidBodyRigidBodyFixedJoint,
    DynamicMeshCallBack,
    Interactions,
    VirtualMuscle,
    MultiRigidBodyVirtualMuscleInteraction,
    RelativeAngularMotionLimits,
    SceneRod,
    SceneDynamicMesh,
)
from svt import Scene
from collections import defaultdict


class VirtualMuscleCase(
    BaseSystemCollection,
    Connections,
    Constraints,
    CallBacks,
    Interactions,
    Damping,
    Forcing,
):
    pass


if __name__ == "__main__":
    virtual_muscle_sim = VirtualMuscleCase()

    final_time = 20

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    direction = np.array([0.0, 1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)

    # create segments
    segment_mesh = pv.Cylinder(
        center=[0, 0, 0], direction=[1, 0, 0], radius=1, height=0.5, resolution=8
    )
    segments = {}
    n_segments = 13
    scale_ratio = 0.9
    vectors_to_point_from_system_CoM = np.zeros((3, n_segments + 1))
    segment_position = np.zeros(3)
    for i in range(n_segments):
        segment = GeneralRigidBody(
            position=segment_position.copy(),
            director=np.eye(3),
            density=1e1,
            mesh=segment_mesh.scale([1, scale_ratio ** (i), scale_ratio ** (i)]),
        )
        segments["segment_{0}".format(i)] = segment
        virtual_muscle_sim.append(segment)
        vectors_to_point_from_system_CoM[:, i + 1] = (
            scale_ratio ** (i)
            * segments["segment_{0}".format(i)].director_collection[..., 0]
            @ binormal
        )
        segment_position += (scale_ratio ** (i) + scale_ratio ** (i + 1)) * direction
        if i > 0:
            virtual_muscle_sim.connect(
                segments["segment_{0}".format(i)],
                segments["segment_{0}".format(i - 1)],
                0,
                0,
            ).using(
                RigidBodyRigidBodyFixedJoint,
                k=1e4,
                nu=1e1,
                kt=1e0,
                nut=1,
                vector_to_point_from_system_one_CoM=-(scale_ratio ** (i))
                * segments["segment_{0}".format(i)].director_collection[..., 0]
                @ direction,
                vector_to_point_from_system_two_CoM=scale_ratio ** (i - 1)
                * segments["segment_{0}".format(i)].director_collection[..., 0]
                @ direction,
            )
            virtual_muscle_sim.connect(
                segments["segment_{0}".format(i)],
                segments["segment_{0}".format(i - 1)],
                (0,),
                (0,),
            ).using(
                RelativeAngularMotionLimits,
                kt=1e4,
                nut=1e1,
                rotation_axis=normal,
                angle_limits=np.array([-np.pi / 4, np.pi / 4]),
            )
            virtual_muscle_sim.constrain(segments["segment_{0}".format(i)]).using(
                GeneralConstraint,
                constrained_position_idx=(0,),
                constrained_director_idx=(0,),
                translational_constraint_selector=np.array([True, False, False]),
                rotational_constraint_selector=np.array([False, True, True]),
            )

    # connect virtual muscle between segments
    muscle_vector = (
        segments["segment_{0}".format(n_segments - 1)].position_collection[..., 0]
        + segments["segment_{0}".format(n_segments - 1)].director_collection[..., 0]
        @ vectors_to_point_from_system_CoM[:, -1]
    ) - (
        segments["segment_{0}".format(0)].position_collection[..., 0]
        + segments["segment_{0}".format(0)].director_collection[..., 0]
        @ vectors_to_point_from_system_CoM[:, 0]
    )
    muscle_length = np.linalg.norm(muscle_vector)
    muscle = VirtualMuscle(
        passive_length=muscle_length,
        active_length=0.5 * muscle_length,
        radius=0.05,
        passive_force=lambda x: 1e1 * x,
        active_force=lambda x: 1e1 * x,
        step_skip=step_skip,
    )
    pulling_point = Sphere(binormal, 0.01, density=1e5)
    virtual_muscle_sim.append(pulling_point)
    virtual_muscle_sim.define_interaction_between(
        pulling_point=pulling_point, **segments
    ).using(
        MultiRigidBodyVirtualMuscleInteraction,
        virtual_muscle=muscle,
        vectors_to_point_from_system_CoM=vectors_to_point_from_system_CoM,
        activation_function=lambda t: 0,
        nu=segments["segment_0"].mass[0],
    )
    virtual_muscle_sim.constrain(segments["segment_0"]).using(
        FixedConstraint, constrained_position_idx=(0,), constrained_director_idx=(0,)
    )

    class RigidBodyTargetPositionForcing(NoForces):
        def __init__(self, k, target_position) -> None:
            self.k = k
            self.target_position = target_position

        def apply_forces(self, system, time) -> None:
            system.external_forces[:, 0] += self.k * (
                self.target_position(time) - system.position_collection[:, 0]
            )

    virtual_muscle_sim.add_forcing_to(pulling_point).using(
        RigidBodyTargetPositionForcing,
        k=1e3,
        target_position=lambda t: -min(2 * t, 4) * direction + binormal,
    )

    post_processing_dicts = []
    for segment in segments.values():
        # Add callback functions for plotting position of the tip position later on
        post_processing_dicts.append(
            defaultdict(list)
        )  # list which collected data will be append
        virtual_muscle_sim.collect_diagnostics(segment).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=post_processing_dicts[-1],
        )

    # finalize simulation
    virtual_muscle_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, virtual_muscle_sim, final_time, total_steps)

    # create plots

    scene = Scene()
    scene.background.transparent = True
    # add segment data
    for segment, post_processing_dict, i in zip(
        segments.values(), post_processing_dicts, range(n_segments)
    ):
        scene_segment = SceneDynamicMesh(
            "segment_{0}".format(i), segment, post_processing_dict
        )
        scene_segment.transmit = 0.5
        scene_segment.precision = 5
        scene.append(scene_segment)

    # add muscle
    scene_muscle = SceneRod("muscle", muscle.callback_dict)
    scene_muscle.precision = 5
    scene.append(scene_muscle)

    # Add camera
    location = [80, muscle_length / 2, 0]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, muscle_length / 2, 0.0],
        sky=[0, 1, 0],
        name="",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=[80, muscle_length / 2, 20],
        color=[1, 1, 1],
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="segmented_arm",
        multiprocessing_flag=True,
        final_time=final_time,
        frames_per_second=rendering_fps,
    )
