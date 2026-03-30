import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    SDF,
    DynamicMeshCallBack,
    GeneralRigidBody,
    GeneralRigidBodyRigidBodyContact,
    AnalyticalLinearRigidBodyDamper
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence
from post_processing import plot_catenary

class ChainCatenaryCase(
    BaseSystemCollection,Contact,Constraints,CallBacks,Forcing,Damping
):
    pass


if __name__ == "__main__":
    catenary_sim = ChainCatenaryCase()
    direction = np.array([0.0, 1.0, 0.0])

    final_time = 20

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-3
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))


    # create links
    chain = []
    chain_post_processing_dict_list = []
    n_links = 11
    D = 3.2/10
    L = 20/10
    M = 12/10
    for i in range(n_links):
        chain.append(GeneralRigidBody(
            position=np.array([0.0,(i-(n_links-1)/2)*(L-D),0.0]),
            director=np.eye(3),
            density=1e2,
            SDF=SDF.Link(L/2, M/2, D/2).rotate(direction,i*np.pi/2),
            bounds=((-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5)),
            number_of_points=(100, 100, 100),
        )
        )
        catenary_sim.append(chain[i])

        # Add damping to each link to achieve faster convergence to static equilibrium
        catenary_sim.dampen(chain[i]).using(
            AnalyticalLinearRigidBodyDamper,
            translational_damping_constant=1,
            rotational_damping_constant=1,
            time_step=dt,
        )

        if i > 0:
            #Detect contact between links
            catenary_sim.detect_contact_between(chain[i],chain[i-1]).using(
                GeneralRigidBodyRigidBodyContact,
                k=1e7,
                nu=1e1,
            )
        

        # Add callback functions for plotting position of the torus later on
        chain_post_processing_dict_list.append(defaultdict(
            list
        ))  # list which collected data will be append
        catenary_sim.collect_diagnostics(chain[i]).using(
            DynamicMeshCallBack,
            step_skip=step_skip,
            callback_params=chain_post_processing_dict_list[i],
        )
        catenary_sim.add_forcing_to(chain[i]).using(
            GravityForces,
            acc_gravity=-9.81*np.array([0.0, 0.0, 1.0]),
        )

    #constrain the first and last link to fix the ends of the chain in space
    for i in [0,-1]:
        catenary_sim.constrain(chain[i]).using(
            GeneralConstraint,
            constrained_position_idx=(0,),
            constrained_director_idx=(0,),
            translational_constraint_selector=np.array([True, True, True]),
            rotational_constraint_selector=np.array([False, False, False]),
        )

    # finalize simulation
    catenary_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, catenary_sim, final_time, total_steps)

    datafile = PovraySceneDataFile(
        "chain_contact",
        times=np.array(chain_post_processing_dict_list[0]["time"]),
    )
    # add chain mesh data
    for i in range(n_links):
        datafile.add_dynamic_mesh("link_{0}".format(i), chain[i], chain_post_processing_dict_list[i])

    # create new scene
    class ChainAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def dynamic_mesh(self, name):
            texture_path = None
            normal_path = None

            def color_func(frame):
                def _color_func(face):
                    return 0,[[0.5, 0.5, 0.5, 0.5]]  # grey transparent mesh
                return _color_func

            smooth_triangle = False 
            return texture_path, normal_path, color_func, smooth_triangle

    scene = PovrayScene(FPS=20, appearence=ChainAppearence())

    # Add camera
    location = [30*L, 0, 0]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, 0.0, 0.0],
        sky=[0, 0, 1],
        name="front",
    )

    # add light
    scene.add_light(
        camera_id=camera_id,
        location=location,
        color=[1, 1, 1],
    )

    # add simulation objects to scene
    scene.add_simulation_data(data=datafile.data_dict())

    link_positions = np.zeros((3, n_links))
    for i in range(n_links):
        link_positions[:, i] = chain_post_processing_dict_list[i]["position"][-1][:, 0]
    
    #plot catenary analytical solution and simulation results
    plot_catenary(
        link_positions,
        xlim=(-5*(L-D), 5*(L-D)),
        ylim=(-4*(L-D), 0.0),
    )

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="chain_catenary",
        multiprocessing_flag=True,
    )

    