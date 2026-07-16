import numpy as np
from matplotlib import pyplot as plt
import scipy as sci
from elastica._linalg import _batch_norm


def plot_catenary(
    position: np.ndarray,
    xlim: tuple[float, float] = (0, 1),
    ylim: tuple[float, float] = (-0.5, 0.5),
) -> None:
    """
    Catenary analytical solution from Routh, Edward John (1891). "Chapter X: On Strings". A Treatise on Analytical Statics. University Press.
    """
    lowest_point = np.min(
        position[2, :]
    )  # find the lowest point of the chain in the z-direction
    horizontal_span = abs(position[1, -1] - position[1, 0])
    chain_length = _batch_norm(position[:, :-1] - position[:, 1:]).sum()
    x_catenary = np.linspace(-horizontal_span / 2, horizontal_span / 2, 100)

    def f_catenary(x: float) -> float:
        return np.sinh(horizontal_span / (2 * x)) - chain_length / (2 * x)

    a = sci.optimize.fsolve(f_catenary, x0=horizontal_span / 2)  # solve for a
    y_catenary = a * np.cosh(x_catenary / a) + lowest_point - a
    plt.plot(
        position[1, :],
        position[2, :],
        label="Simulation",
        linewidth=3,
        marker="o",
        markersize=5,
    )
    plt.plot(
        x_catenary,
        y_catenary,
        label="Catenary (Analytical Solution)",
        linewidth=3,
        linestyle="dashed",
    )
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title("Catenary Final Shape")
    plt.grid()
    plt.legend()
    plt.xlabel("x [m]", fontsize=16)
    plt.ylabel("y [m]", fontsize=16)
    plt.savefig("plot.png", dpi=300)
    plt.show()
