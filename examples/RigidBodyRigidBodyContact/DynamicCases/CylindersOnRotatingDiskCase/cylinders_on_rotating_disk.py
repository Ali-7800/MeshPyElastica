import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    Geometry,
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
import pyvista as pv
import matplotlib.pyplot as plt

class cylinderSquarePlateContactCase(
    BaseSystemCollection, Contact, Forcing, CallBacks, Constraints
):
    pass


class CylinderCallBack(CallBackBaseClass):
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
            self.callback_params["directors"].append(system.director_collection.copy())
            self.callback_params["vertices"].append(system.position_collection+system.director_collection[..., 0] @ (system.mesh.points.T-system.center_of_mass))
            self.callback_params["angular_acceleration"].append(system.alpha_collection)


if __name__ == "__main__":
    contact_sim = cylinderSquarePlateContactCase()
    direction = np.array([0.0, 1.0, 0.0])

    final_time = 10
    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    mu = 0.3 #kinetic friction coefficient
    g=9.81 #gravity
    omega_0 = 2*np.pi/final_time #rotation speed = 1 revolution during simulation
    boundary_radius = mu*g/omega_0**2 #slip-stick boundary mu*m*g = m*R*omega_0^2

    inside_cylinder = GeneralRigidBody(position = (boundary_radius-1.5)*direction,
                            director=np.eye(3),
                            density=1e1,
                            mesh=pv.Cylinder(direction=(0,0,1),radius=1,height=2))
    contact_sim.append(inside_cylinder)
    outside_cylinder = GeneralRigidBody(position = (boundary_radius+1.5)*direction,
                            director=np.eye(3),
                            density=1e1,
                            mesh=pv.Cylinder(direction=(0,0,1),radius=1,height=2))
    contact_sim.append(outside_cylinder)

    disk_radius = 100
    height = 1
    top = pv.Disc(center=(0,0,height/2), inner=0, outer=disk_radius, normal=(0,0,1),c_res=100)
    bottom = pv.Disc(center=(0,0,-height/2), inner=0, outer=disk_radius, normal=(0,0,-1),c_res=100)
    sides = pv.Cylinder(center=(0,0,0),direction=(0,0,1),radius=disk_radius,height=1,capping=False)
    cylinder_mesh = sides.merge(top).merge(bottom) #done this way to get a nice mesh for rendering
    disk = GeneralRigidBody(position = np.array([0,0,-1.5]),
                            director=np.eye(3),
                            density=1e8, #to minimize effects of friction on disk rotation
                            mesh = cylinder_mesh,
                            SDF=SDF.Cylinder(disk_radius,1))
    contact_sim.append(disk)

    # Detect contact between two rigid bodies with friction
    contact_sim.detect_contact_between(inside_cylinder, disk).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e4,
        nu=1e3,
        velocity_damping_coefficient = 1e5,
        friction_coefficient = mu,
    )
    contact_sim.detect_contact_between(outside_cylinder, disk).using(
        GeneralRigidBodyRigidBodyContact,
        k=1e4,
        nu=1e3,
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
    disk.omega_collection[..., 0] = np.array([0, 0, omega_0])
    #add velocity to cylinders so they start with the same speed as disk
    inside_cylinder.velocity_collection[...,0] = -(boundary_radius-1.5)*omega_0*np.array([1.0, 0.0, 0.0]) 
    outside_cylinder.velocity_collection[...,0] = -(boundary_radius+1.5)*omega_0*np.array([1.0, 0.0, 0.0]) 

    #add gravity to cylinder
    contact_sim.add_forcing_to(inside_cylinder).using(
        GravityForces,
        acc_gravity = np.array([0,0,-g])
    )
    contact_sim.add_forcing_to(outside_cylinder).using(
        GravityForces,
        acc_gravity = np.array([0,0,-g])
    )



    # Add callback functions for plotting position of the rigid bodies later on
    inside_cylinder_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(inside_cylinder).using(
        CylinderCallBack,
        step_skip=step_skip,
        callback_params=inside_cylinder_post_processing_dict,
    )
    outside_cylinder_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(outside_cylinder).using(
        CylinderCallBack,
        step_skip=step_skip,
        callback_params=outside_cylinder_post_processing_dict,
    )

    disk_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    contact_sim.collect_diagnostics(disk).using(
        DynamicMeshCallBack,
        step_skip=step_skip,
        callback_params=disk_post_processing_dict,
    )

    # finalize simulation
    contact_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, contact_sim, final_time, total_steps)

    #create plots
    plt.figure()
    t = np.array(inside_cylinder_post_processing_dict["time"])
    theta = np.linspace(0,2*np.pi)
    plt.plot(boundary_radius*np.cos(theta),boundary_radius*np.sin(theta),label="Slip/Co-rotate Boundary")
    inside_cylinder_position = np.array(inside_cylinder_post_processing_dict["position"])
    plt.plot(inside_cylinder_position [:,0,0],inside_cylinder_position[:,1,0],"--",label="Inside cylinder")
    outside_cylinder_position = np.array(outside_cylinder_post_processing_dict["position"])
    plt.plot(outside_cylinder_position [:,0,0],outside_cylinder_position[:,1,0],"--",label="Outside cylinder")
    plt.title("Cylinder Paths")
    plt.grid()
    plt.legend()
    plt.xlabel("x [m]", fontsize=16)
    plt.ylabel("y [m]", fontsize=16)
    plt.axis("equal")
    plt.savefig("plot_path.png", dpi=300)
    plt.close()

    datafile = PovraySceneDataFile(
        "Cylinders_on_rotating_disk", times=t
    )
    # add cylinder mesh data
    datafile.add_dynamic_mesh("inside_cylinder", inside_cylinder, inside_cylinder_post_processing_dict)
    datafile.add_dynamic_mesh("outside_cylinder", outside_cylinder, outside_cylinder_post_processing_dict)

    # add disk mesh data
    datafile.add_dynamic_mesh("disk", disk, disk_post_processing_dict)

    #add disk to show co-rotate/slip outward boundary
    datafile.add_static_mesh("boundary_ring",Geometry(mesh=pv.ParametricTorus(boundary_radius,0.1)))

    # create new scene
    class CylinderOnDiskAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)
        
        #for visualizing the boundary
        def static_mesh(self,name):
            texture_path = None
            normal_path = None
            def color_func(face):
                return 0,[[1,0.87,0,0.5]]
            smooth_triangle = False
            return texture_path,normal_path,color_func,smooth_triangle
    

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None
            
            if "cylinder" in name:
                def color_func(frame:int):
                    def _color_func(face:int):
                        return 0,[[1, 0, 0, 0.5]]  # red transparent mesh
                    return _color_func
            else:
                def color_func(frame:int):
                    def _color_func(face:int): # grey and black mesh
                        return int(face%100<1),[[0.5, 0.5, 0.5, 0],[0, 0, 0, 0]]  
                    return _color_func
                            

            smooth_triangle = False  # no smooth triangle since cylinder shape
            return texture_path, normal_path, color_func, smooth_triangle
        

    scene = PovrayScene(FPS=20, appearence=CylinderOnDiskAppearence())


    # Add camera
    location = [0, 0, 200]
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
        rendering_name="Cylinders_on_rotating_disk",
        multiprocessing_flag=True,
    )
