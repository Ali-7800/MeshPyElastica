from elastica.callback_functions import CallBackBaseClass
from elastica._linalg import _batch_dot
import matplotlib.pyplot as plt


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
            total_energy = (
                system.compute_translational_energy()
                + system.compute_rotational_energy()
                + system.compute_bending_energy()
                + system.compute_shear_energy()
            )
            self.callback_params["total_energy"].append(total_energy)

            return


class RigidBodyCallBack(CallBackBaseClass):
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
            self.callback_params["velocity"].append(
                system.velocity_collection.copy()[:, 0]
            )
            self.callback_params["omega"].append(system.omega_collection.copy()[:, 0])
            self.callback_params["directors"].append(
                system.director_collection.copy()[..., 0]
            )
            self.callback_params["vertices"].append(
                system.position_collection
                + system.director_collection[..., 0].T
                @ (system.mesh.points.T - system.center_of_mass)
            )


def compute_rigid_body_kinetic_energy(rigid_body, velocity, omega):
    return 0.5 * rigid_body.mass[0] * _batch_dot(velocity, velocity) + 0.5 * _batch_dot(
        omega, rigid_body.mass_second_moment_of_inertia[..., 0] @ omega
    )


def plot_energy(t, rb_energy, rod_energy):
    plt.plot(t, rb_energy, "-", label="Rigid Body Kinetic Energy")
    plt.plot(t, rod_energy, "-", label="Rod Total Energy")
    plt.plot(t, rb_energy + rod_energy, "--", label="Total Energy")

    plt.title("Energy vs Time")
    plt.grid()
    plt.legend()
    plt.xlabel("t [s]", fontsize=16)
    plt.ylabel("E [J]", fontsize=16)
    plt.savefig("plot_energy.png", dpi=300)
    plt.close()
