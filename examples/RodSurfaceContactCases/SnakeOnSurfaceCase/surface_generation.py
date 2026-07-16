import numpy as np
import pyvista as pv
from elastica import CosseratRod
from mesh_pyelastica import (
    GeneralSurface,
    Grid,
)

"""
Surface Grid Generation Example

This is an example of how to precompute and save
the surface and the grid for the grid method of RodGeneralSurfaceContact.

"""


def generate_surface():
    # Seed random numbers for reproducibility
    rng = np.random.default_rng(seed=0)

    # Define a simple Gaussian surface with some noise
    n = 101
    x = np.linspace(-2, 2, num=n)
    y = np.linspace(-2, 2, num=n)
    xx, yy = np.meshgrid(x, y)
    A, a, b = -1, 2, 1
    zz = 0
    for i in range(100):
        zz += (
            0.2
            * rng.random()
            * np.exp(
                -10
                * rng.random()
                * (
                    ((xx - (4 * rng.random() - 2))) ** 2.0
                    + ((yy - (4 * rng.random() - 2))) ** 2.0
                )
            )
        )
    zz += 0.01 * rng.uniform(size=zz.shape)  # sprinkle some noise
    zz -= zz[50, 50]  # translate so center point is at z=0

    # Get the points as a 2D NumPy array (N by 3)
    points = np.c_[xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]
    general_surface = GeneralSurface(mesh=pv.PolyData(points).delaunay_2d())
    general_surface.face_normals *= -1
    return general_surface


if __name__ == "__main__":
    # precompute grid
    base_length = 0.35
    density = 1000
    n_elem = 50
    E = 1e6
    shear_modulus = 2 * E / 3
    base_radius = base_length * 0.011
    base_area = np.pi * base_radius**2
    I = np.pi / 4 * base_radius**4
    volume = base_area * base_length
    nu = 3e-3
    direction = np.array([1.0, 0.0, 0.0])
    normal = np.array([0.0, 1.0, 0.0])
    binormal = np.cross(direction, normal)
    start = np.array([0.0, 0.0, -0.47])
    volume = base_area * base_length

    snake_rod = CosseratRod.straight_rod(
        n_elem,
        start,
        direction,
        normal,
        base_length,
        base_radius,
        density,
        youngs_modulus=E,
        shear_modulus=shear_modulus,
    )
    surface = generate_surface()
    surface.visualize()
    surface_grid = Grid(
        rod=snake_rod, surface=surface, grid_dimension=2, grid_axes=[0, 1]
    )
    surface_grid.save_to("snake_surface_grid")
