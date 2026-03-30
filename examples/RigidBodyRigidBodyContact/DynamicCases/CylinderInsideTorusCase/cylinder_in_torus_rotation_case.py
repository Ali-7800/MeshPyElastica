import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
    DynamicMeshCallBack,
)
import pyvista as pv
from svt import PovraySceneDataFile, PovrayScene,DefaultAppearence


class CylinderTorusContactCase(
    BaseSystemCollection, Contact, Constraints, CallBacks, Damping
):
    pass


if __name__ == "__main__":
    contact_sim = CylinderTorusContactCase()
    direction = np.array([0.0, 0.0, 1.0])

    final_time = 10
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # create cylinder rigid body
    cylinder_radius = 0.5
    cylinder = GeneralRigidBody(position = np.array([0,0,0]),
                            director=np.eye(3),
                            density=1e2, 
                            mesh = pv.Cylinder(center=(0,0,0),direction=(0,0,1),radius=cylinder_radius,height=3),
                            SDF=SDF.Cylinder(cylinder_radius,3))
    contact_sim.append(cylinder)


    # create torus rigid body
    torus = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=1e1,
        mesh=pv.ParametricTorus(1.0,0.5).triangulate(),
    )
    contact_sim.append(torus)

    #Detect contact between torus and cylinder
    contact_sim.detect_contact_between(torus,cylinder).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e5,
        nu=1e4,
    )

    cylinder.omega_collection[..., 0] = np.array([2.0, 0.0, 0.0])

    # Add callback functions for plotting position of the torus later on
    torus_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(torus).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=torus_post_processing_dict,
    )

    cylinder_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(cylinder).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=cylinder_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    datafile = PovraySceneDataFile(
        "cylinder_torus_hole_rotation_contact",
        times=np.array(torus_post_processing_dict["time"]),
    )
    # add torus mesh data
    datafile.add_dynamic_mesh("torus", torus, torus_post_processing_dict)
    # add cylinder mesh data
    datafile.add_dynamic_mesh("cylinder", cylinder, cylinder_post_processing_dict)

    # create new scene
    class CylinderInTorusAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            if name == "torus":
                def color_func(frame:int):
                    def _color_func(face:int): # transparent red mesh
                        return 0,[[1, 0, 0, 0.5]]  
                    return _color_func
            else:
                def color_func(frame:int):
                    def _color_func(face:int): # grey mesh
                        return 0,[[0.5, 0.5, 0.5, 0]]  
                    return _color_func
                            

            smooth_triangle = False  # no smooth triangle since cylinder shape
            return texture_path, normal_path, color_func, smooth_triangle
    scene = PovrayScene(FPS=20, appearence=CylinderInTorusAppearence())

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
        rendering_name="cylinder_torus_hole_rotation_contact",
        multiprocessing_flag=True,
    )
