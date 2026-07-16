from elastica.dissipation import DamperBase
import numpy as np


class AnalyticalLinearRigidBodyDamper(DamperBase):
    """
    Analytical linear damper class for rigid bodies. This class corresponds to the analytical version of
    a linear damper, and uses the following equations to damp translational and
    rotational velocities:

    .. math::

        \\mathbf{v}^{n+1} = \\mathbf{v}^n \\exp \\left( -  \\nu~dt  \\right)

        \\pmb{\\omega}^{n+1} = \\pmb{\\omega}^n \\exp \\left( - \\frac{{\\nu}~m~dt } { \\mathbf{J}} \\right)

    Examples
    --------
    How to set analytical linear damper for rigid body:

    >>> simulator.dampen(rigid_body).using(
    ...     AnalyticalLinearRigidBodyDamper,
    ...     translational_damping_constant=0.1,
    ...     rotational_damping_constant=0.1,
    ...     time_step = 1E-4,   # Simulation time-step
    ... )

    Notes
    -----
    Since this class analytically treats the damping term, it is unconditionally stable
    from a timestep perspective, i.e. the presence of damping does not impose any additional
    restriction on the simulation timestep size. This implies that when using
    AnalyticalLinearRigidBodyDamper, one can set `damping_constant` as high as possible, without worrying
    about the simulation becoming unstable. This now leads to a streamlined procedure
    for tuning the `damping_constant`:

    1. Set a high value for `damping_constant` to first acheive a stable simulation.
    2. If you feel the simulation is overdamped, reduce `damping_constant` until you
    feel the simulation is underdamped, and expected dynamics are recovered.

    Attributes
    ----------
    translational_damping_coefficient: float
        Damping coefficient acting on translational velocity.
    rotational_damping_coefficient : float
        Damping coefficient acting on rotational velocity.
    """

    def __init__(
        self,
        translational_damping_constant: float,
        rotational_damping_constant: float,
        time_step: float,
        **kwargs,
    ):
        """
        Analytical linear damper initializer

        Parameters
        ----------
        translational_damping_coefficient: float
        Damping coefficient acting on translational velocity.
        rotational_damping_coefficient : float
        Damping coefficient acting on rotational velocity.
        time_step : float
            Time-step of simulation
        """
        super().__init__(**kwargs)
        # Compute the damping coefficient for translational velocity
        assert (
            translational_damping_constant >= 0
        ), "translational_damping_constant should be non-negative"
        assert (
            rotational_damping_constant >= 0
        ), "rotational_damping_constant should be non-negative"
        assert time_step > 0, "time_step should be positive"
        nodal_mass = self._system.mass
        self.translational_damping_coefficient = np.exp(
            -translational_damping_constant * time_step
        )

        # Compute the damping coefficient for exponential velocity
        self.rotational_damping_coefficient = np.exp(
            -rotational_damping_constant
            * time_step
            * nodal_mass
            * np.diagonal(self._system.inv_mass_second_moment_of_inertia).T
        )

    def dampen_rates(self, system, time: float):
        system.velocity_collection[:] = (
            system.velocity_collection * self.translational_damping_coefficient
        )

        system.omega_collection[:] = (
            system.omega_collection * self.rotational_damping_coefficient
        )
