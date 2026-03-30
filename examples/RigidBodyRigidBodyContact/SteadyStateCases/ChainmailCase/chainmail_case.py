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
import pyvista as pv
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence

class ChainmailCase(
    BaseSystemCollection, Contact, Constraints, CallBacks,Forcing,Damping
):
    pass


if __name__ == "__main__":
    chainmail_sim = ChainmailCase()
    direction = np.array([0.0, 1.0, 0.0])

    final_time = 10

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-3
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))


    # create links
    chainmail = {}
    chainmail_post_processing_dict = {}
    nx = 4
    ny= 10
    R=1
    r=0.2
    dx = 2.5* R
    dy = R-r
    tilt = np.pi/6   # ~30 degrees
    x_range = range(-(nx//2), nx//2 + nx%2)
    y_range = range(-(ny//2), ny//2 + ny%2)
    x_keys = list(x_range)
    y_keys = list(y_range)
    for j in y_keys:
        row_shift = (j % 2) * dx/2
        for i in x_keys:
            x = i*dx + row_shift
            y = j*dy
            z = 0.22
            if j % 2 == 0:
                current_SDF = SDF.Torus(R,r).rotate((1,0,0), tilt)
                current_mesh = pv.ParametricTorus(R,r).rotate_vector((1,0,0), np.rad2deg(tilt))
            else:
                current_SDF = SDF.Torus(R,r).rotate((1,0,0), -tilt)
                current_mesh = pv.ParametricTorus(R,r).rotate_vector((1,0,0), -np.rad2deg(tilt))
    
            chainmail[(i,j)] = GeneralRigidBody(
                position=np.array([x,y,z]),
                director=np.eye(3),
                density=1e2,
                mesh=current_mesh.triangulate(),
                SDF=current_SDF,
                )
            chainmail_sim.append(chainmail[(i,j)])

            # Add damping to each link to achieve faster convergence to static equilibrium
            chainmail_sim.dampen(chainmail[(i,j)]).using(
                AnalyticalLinearRigidBodyDamper,
                translational_damping_constant=1,
                rotational_damping_constant=1,
                time_step=dt,
            )
            

            # Add callback functions for plotting position of the torus later on
            chainmail_post_processing_dict[(i,j)] = defaultdict(list)  # list which collected data will be append
            chainmail_sim.collect_diagnostics(chainmail[(i,j)]).using(
                DynamicMeshCallBack,
                step_skip=step_skip,
                callback_params=chainmail_post_processing_dict[(i,j)],
            )
            chainmail_sim.add_forcing_to(chainmail[(i,j)]).using(
                GravityForces,
                acc_gravity=-9.81*np.array([0.0, 0.0, 1.0]),
            )

    

    for j_idx, j in enumerate(y_keys):
        for i_idx, i in enumerate(x_keys):

            # Staggered neighbor offsets
            if j % 2 == 0:
                neighbor_offsets = [(0, 1), (-1, 1),(1,0)]
            else:
                neighbor_offsets = [(0, 1), (1, 1),(1,0)]

            for di, dj in neighbor_offsets:
                ni_idx = i_idx + di
                nj_idx = j_idx + dj

                # Boundary check
                if 0 <= ni_idx < nx and 0 <= nj_idx < ny:
                    ni = x_keys[ni_idx]
                    nj = y_keys[nj_idx]

                    chainmail_sim.detect_contact_between(
                        chainmail[(i, j)],
                        chainmail[(ni, nj)]
                    ).using(
                        GeneralRigidBodyRigidBodyContact,
                        k=2e3,
                        nu=1e1,
                    )
    #constrain the the sides
    for i in [x_range[0],x_range[-1]]:
        for j in y_range:
            chainmail_sim.constrain(chainmail[(i,j)]).using(
                GeneralConstraint,
                constrained_position_idx=(0,),
                constrained_director_idx=(0,),
                translational_constraint_selector=np.array([True, True, True]),
                rotational_constraint_selector=np.array([False, False, False]),
            )
    for j in [y_range[0],y_range[-1]]:
        for i in x_range:
            chainmail_sim.constrain(chainmail[(i,j)]).using(
                GeneralConstraint,
                constrained_position_idx=(0,),
                constrained_director_idx=(0,),
                translational_constraint_selector=np.array([True, True, True]),
                rotational_constraint_selector=np.array([False, False, False]),
            )

    # finalize simulation
    chainmail_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, chainmail_sim, final_time, total_steps)

    datafile = PovraySceneDataFile(
        "chain_contact",
        times=np.array(chainmail_post_processing_dict[(0,0)]["time"]),
    )
    # add chain mesh data
    for jj,j in zip(range(ny),y_range):
        for ii,i in zip(range(nx),x_range):
            datafile.add_dynamic_mesh("link_{0}_{1}".format(ii,jj), chainmail[(i,j)], chainmail_post_processing_dict[(i,j)])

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
    location = [15, 15, 15]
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

    # render scene
    scene.render_video(
        output_images_directory="data",
        rendering_name="chainmail",
        multiprocessing_flag=True,
    )

    