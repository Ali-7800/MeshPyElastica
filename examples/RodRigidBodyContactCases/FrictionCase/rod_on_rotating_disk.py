import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    GeneralRigidBody,
    RodGeneralRigidBodyContact,
    DynamicMeshCallBack,
)
import pyvista as pv
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence

class RodCallBack(CallBackBaseClass):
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

class RodCubeContactCase(
    BaseSystemCollection,Contact,Constraints, CallBacks, Damping,Forcing
):
    pass


if __name__ == "__main__":
    contact_sim = RodCubeContactCase()
    direction = np.array([1.0, 0.0, 0.0])
    normal = np.array([0.0, 1.0, 0.0])

    final_time = 10
    base_length = 4
    density = 1e3
    E = 1e4
    n_elem = 100
    poisson_ratio = 0.5
    shear_modulus = E / 2 * (poisson_ratio + 1.0)

    povray_viz = True
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))
    rod_radius = 0.01 * base_length
    rod = CosseratRod.straight_rod(
        n_elem,
        -0.5*base_length*direction,
        direction,
        normal,
        base_length,
        rod_radius,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )
    contact_sim.append(rod)

    contact_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        translational_damping_constant=1e-1,
        rotational_damping_constant=1e-1,
        time_step=dt,
    )

    #Create cube rigid body
    disk_radius = 100
    height = 1
    top = pv.Disc(center=(0,0,height/2), inner=0, outer=disk_radius, normal=(0,0,1),c_res=100)
    bottom = pv.Disc(center=(0,0,-height/2), inner=0, outer=disk_radius, normal=(0,0,-1),c_res=100)
    sides = pv.Cylinder(center=(0,0,0),direction=(0,0,1),radius=disk_radius,height=1,capping=False)
    cylinder_mesh = sides.merge(top).merge(bottom) #done this way to get a nice mesh for rendering
    disk = GeneralRigidBody(position = np.array([0,0,-rod_radius-0.5]),
                            director=np.eye(3),
                            density=1e8, #to minimize effects of friction on disk rotation
                            mesh = cylinder_mesh,
                            SDF=SDF.Cylinder(disk_radius,1))
    contact_sim.append(disk)
    
    contact_sim.add_forcing_to(rod).using(
        GravityForces,
        acc_gravity = np.array([0,0,-9.81])
    )

    #Detect contact between cube and rod
    mu = 0.1
    contact_sim.detect_contact_between(rod, disk).using(
        RodGeneralRigidBodyContact,
        k=1e4,
        nu=1e1,
        velocity_damping_coefficient = 1e5,
        friction_coefficient = mu,
    )

    #Only allow disk to rotate in z axis
    contact_sim.constrain(disk).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([True, True, True]),
        rotational_constraint_selector=np.array([True, True, False]),
    )
    omega_0 = 2*np.pi/final_time #rotation speed = 1 revolution during simulation
    disk.omega_collection[..., 0] = np.array([0, 0, omega_0])

    # Add callback functions for plotting position of the mesh rigid body later on
    disk_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(disk).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=disk_post_processing_dict,
    )

    rod_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    datafile = PovraySceneDataFile(
        "rod_on_rotating_disk",
        times=np.array(disk_post_processing_dict["time"]),
    )
    # add rod data
    datafile.add_rod_group("rod", [rod_post_processing_dict])
    
    # add disk mesh data
    datafile.add_dynamic_mesh("disk", disk, disk_post_processing_dict)

    # create new scene
    class RodOnDiskAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            def color_func(frame:int):
                def _color_func(face:int): # grey and black mesh
                    return int(face%100<1),[[0.5, 0.5, 0.5, 0],[0, 0, 0, 0]]  
                return _color_func
                            

            smooth_triangle = False  # no smooth triangle since cylinder shape
            return texture_path, normal_path, color_func, smooth_triangle
        
    scene = PovrayScene(FPS=20, appearence=RodOnDiskAppearence())

    # Add camera
    location = [0, 0, 30]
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
        rendering_name="rod_on_rotating_disk",
        multiprocessing_flag=True,
    )
