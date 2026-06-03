import numpy as np
import os
from elastica import *
from mesh_pyelastica import (
    RelativeAngularMotionLimits
)
from svt import PovraySceneDataFile, PovrayScene, DefaultAppearence

class RelativeRotationCase(BaseSystemCollection, Connections, Forcing, CallBacks, Damping,Constraints,Contact):
    pass

def plot_rod_with_angles(
    points,
    angle_radius=0.1,
    save_path="rod_angles.png",
    dpi=300,
):
    """
    Parameters
    ----------
    points : (N,2) array
        XY coordinates of rod points
    angle_radius : float
        Radius of angle arcs
    save_path : str
        Output image filename
    dpi : int
        Image resolution
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc
    points = np.asarray(points, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 6))

    # ----------------------------------------------------------------
    # Draw rod
    # ----------------------------------------------------------------
    ax.plot(
        points[:, 0],
        points[:, 1],
        '-o',
        lw=4,
        color='dodgerblue',
        markersize=6,
        zorder=3,
    )

    # ----------------------------------------------------------------
    # Draw deflection angle arcs + labels at every interior joint
    # ----------------------------------------------------------------
    for i in range(1, len(points) - 1):

        p_prev = points[i - 1]
        p_curr = points[i]
        p_next = points[i + 1]

        # Direction of incoming segment (normalised)
        v_in = p_curr - p_prev
        v_in_norm = v_in / np.linalg.norm(v_in)

        # Extension of incoming segment past the joint (the "straight ahead" direction)
        ang_ext = np.degrees(np.arctan2(v_in_norm[1], v_in_norm[0]))

        # Direction of outgoing segment
        v_out = p_next - p_curr
        ang_out = np.degrees(np.arctan2(v_out[1], v_out[0]))

        # Signed deflection: positive = CCW (left bend), negative = CW (right bend)
        deflection = (ang_out - ang_ext + 180) % 360 - 180  # in (-180, 180]

        # Smallest magnitude angle (always positive for the arc/label)
        abs_defl = abs(deflection)

        # ---- Draw a dashed extension line of the incoming segment ----
        ext_end = p_curr + angle_radius * 1.8 * v_in_norm
        ax.plot(
            [p_curr[0], ext_end[0]],
            [p_curr[1], ext_end[1]],
            '--',
            color='gray',
            lw=1.2,
            zorder=2,
        )

        # ---- Arc: from the extension direction to the outgoing segment ----
        # Arc always sweeps from the extension arm to the outgoing arm
        # using the signed deflection to pick CW or CCW correctly.
        if deflection >= 0:
            # CCW bend: arc from ext to out
            arc_theta1 = ang_ext
            arc_theta2 = ang_out
        else:
            # CW bend: Arc() always sweeps CCW, so swap to get the short CW arc
            arc_theta1 = ang_out
            arc_theta2 = ang_ext

        arc = Arc(
            p_curr,
            2 * angle_radius,
            2 * angle_radius,
            angle=0,
            theta1=arc_theta1 % 360,
            theta2=arc_theta2 % 360,
            lw=1.5,
            color='crimson',
            zorder=4,
        )
        ax.add_patch(arc)

        # ---- Label at the midpoint of the arc ----
        # Bisector angle of the arc (always on the short-arc side)
        if deflection >= 0:
            mid_angle = np.radians(ang_ext + abs_defl / 2)
        else:
            mid_angle = np.radians(ang_ext - abs_defl / 2)

        label_pos = p_curr + 1.6 * angle_radius * np.array([
            np.cos(mid_angle),
            np.sin(mid_angle),
        ])

        sign_str = "+" if deflection > 0 else ""
        ax.text(
            label_pos[0],
            label_pos[1],
            rf'$\theta_{i}={sign_str}{deflection:.1f}°$',
            fontsize=10,
            ha='center',
            va='center',
            color='crimson',
        )

    # ----------------------------------------------------------------
    # Label the absolute angle of the first segment from +x axis
    # ----------------------------------------------------------------
    if len(points) >= 2:
        d = points[1] - points[0]
        theta_deg = np.degrees(np.arctan2(d[1], d[0]))

        arc0 = Arc(
            points[0],
            2 * angle_radius,
            2 * angle_radius,
            angle=0,
            theta1=0,
            theta2=theta_deg % 360,
            lw=1.5,
            color='black',
            zorder=4,
        )
        ax.add_patch(arc0)

        mid0 = np.radians(theta_deg / 2)
        lp = points[0] + 1.5 * angle_radius * np.array([np.cos(mid0), np.sin(mid0)])
        ax.text(lp[0], lp[1], rf'$\theta_0={theta_deg:.1f}°$', fontsize=10, color='black')

    # ----------------------------------------------------------------
    # Axes
    # ----------------------------------------------------------------
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_aspect('equal')
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', transparent=False)
    print(f"Saved image to: {save_path}")


class TipCurlingForce(NoForces):
    def __init__(self,force_in_local_frame):
        self.force_in_local_frame = force_in_local_frame
    
    def apply_forces(self, system, time) -> None:
        force_global_frame = system.director_collection[...,-1].T@self.force_in_local_frame
        #add force to element
        system.external_forces[:,-1] += 0.5*force_global_frame
        system.external_forces[:,-2] += 0.5*force_global_frame

if __name__ == "__main__":
    relative_rotation_sim = RelativeRotationCase()

    final_time = 10
    base_length = 2
    density = 1e3
    n_elem = 4
    E = 1e4

    current_path = os.getcwd()
    save_folder = os.path.join(current_path, "data")
    os.makedirs(save_folder, exist_ok=True)

    dt = 1e-4
    total_steps = int(final_time / dt)
    time_step = np.float64(final_time / total_steps)
    rendering_fps = 20
    step_skip = int(1.0 / (rendering_fps * time_step))

    # Rest of the rod parameters and construct rod
    base_radius = base_length * 0.05

    direction = np.array([0.0, -1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    binormal = np.cross(direction, normal)
    start = np.zeros(3)

    rod = CosseratRod.straight_rod(
        n_elem,
        start,
        direction,
        normal,
        base_length,
        base_radius,
        density,
        youngs_modulus=E,
        shear_modulus = 1e2*E, #unshearable so directors match tangents
    )
    relative_rotation_sim.append(rod)

    # Add damping
    relative_rotation_sim.dampen(rod).using(
        AnalyticalLinearDamper,
        damping_constant=5e-1,
        time_step=dt,
    )

    relative_rotation_sim.connect(rod,rod,np.arange(0,n_elem-1),np.arange(1,n_elem)).using(
        RelativeAngularMotionLimits,
        kt=1e5,
        nut=1e2,
        rotation_axis = np.array([0,0,1]),
        angle_limits=np.array([-np.pi/4,np.pi/4]),
    )

    relative_rotation_sim.add_forcing_to(rod).using(
        TipCurlingForce,
        force_in_local_frame = rod.director_collection[...,-1]@(1e1*normal),
    )

    #constrain rod base
    relative_rotation_sim.constrain(rod).using(
        FixedConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,)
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

    rod_post_processing_dict = defaultdict(
        list
    )  # list which collected data will be append
    # set the diagnostics for rod and collect data
    relative_rotation_sim.collect_diagnostics(rod).using(
        RodCallBack,
        step_skip=step_skip,
        callback_params=rod_post_processing_dict,
    )

    # finalize simulation
    relative_rotation_sim.finalize()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, relative_rotation_sim, final_time, total_steps)

    t = np.array(rod_post_processing_dict["time"]) 

    plot_rod_with_angles(
    np.array(rod_post_processing_dict["position"][-1])[:2].T,
    angle_radius=0.15,
    save_path="rod_angles.png",
    dpi=300,
    )

    datafile = PovraySceneDataFile(
        "rod_relative_rotation", times=t
    )
    # add rod data
    datafile.add_rod_group("rod", [rod_post_processing_dict])

    # create new scene
    class rodAppearence(DefaultAppearence):
        def __init__(self) -> None:
            DefaultAppearence.__init__(self)

        def rod_groups(self,name,frame):
            if name == "rod":
                return 0.45,0.39,1,0

    scene = PovrayScene(FPS=20, appearence=rodAppearence())

    # Add camera
    location = [0, -base_length/2, -5*base_length]
    camera_id = scene.add_camera(
        location=location,
        angle=30,
        look_at=[0.0, -base_length/2, 0.0],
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
        rendering_name="rod_relative_rotation",
        multiprocessing_flag=True,
    )
