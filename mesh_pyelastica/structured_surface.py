__doc__ = """ surface classes and implementation details """

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from mesh_pyelastica.general_surface import GeneralSurface

class TubeSystem(GeneralSurface):
    def __init__(
        self,
        vertices: NDArray[np.float64],
        radii: NDArray[np.float64],
        adjacency: NDArray[np.int_],
        open_ends: NDArray[np.int_],
        # open_ends: bool = True,
    ) -> None:
        """
        Tube surface initializer.

        Parameters
        ----------
        vertices: np.ndarray
            Vertex coordinates in 3D
            Expect (3,N)-shaped array.
        radii: np.ndarray
            radius associated with each vertex.
            Expect (N,)-shaped array.
        adjacency: np.ndarray
            Connectivity matrix A with entries in {0,1}.
            Expect (N,N)-shaped array.
        u: np.ndarray
            Binary vertex flag with entries in {0,1}, shape (N,).
        open_ends: bool
            If True: tube ends are open.
            If False: terminal nodes are closed.

        """
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.radii = np.asarray(radii, dtype=np.float64)
        self.adjacency = np.asarray(adjacency, dtype=np.int_)
        self.open_ends = np.asarray(open_ends, dtype=np.int_)
        if self.vertices.ndim != 2 or self.vertices.shape[0] != 3:
            raise ValueError("vertices needs to have shape (3,N)")
            # checking shape of vertices matrix
        N = self.vertices.shape[1]
        if self.radii.ndim != 1 or self.radii.shape[0] != N:
            raise ValueError("radii needs to have shape (N,) (to match vertices)")
            # checking shape of radii to make sure it matches vertices
        if self.adjacency.shape != (N, N):
            raise ValueError("adjacency needs to have shape (N,N)")
        # checking shape of adjacency matrix
        if self.open_ends.ndim != 1 or self.open_ends.shape[0] != N:
            raise ValueError("open_ends needs to have shape (N,) (to match vertices)")
        if not np.all((self.open_ends == 0) | (self.open_ends == 1)):
            raise ValueError("open_ends can contain only 0 or 1")
        if not np.all((self.adjacency == 0) | (self.adjacency == 1)):
            raise ValueError("adjacency can contain only 0 or 1")
        if np.any(self.radii < 0):
            raise ValueError("radii can only have non-negative values")
        connectivity_list = []
        for i in range(N):
            for j in range(i + 1, N):
                if self.adjacency[i, j] == 1:
                    connectivity_list.append([i, j])
        connectivity = np.array(connectivity_list, dtype=np.int_).reshape(-1, 2)
        pv_mesh = self.generate_mesh(self.vertices, self.radii, connectivity)
        super(TubeSystem).__init__(mesh = pv_mesh)


    @staticmethod
    def generate_mesh(
        vertices: NDArray[np.float64],
        radii: NDArray[np.float64],
        connectivity: NDArray[np.int_],
        n_sides: int = 20,  # this is the default I think
    ) -> pv.PolyData:

        vertices = np.asarray(vertices, dtype=np.float64)
        radii = np.asarray(radii, dtype=np.float64)
        connectivity = np.asarray(connectivity, dtype=np.int_)
        if vertices.shape[0] != 3:
            raise ValueError("vertices need to have shape (3, N)")
        N2 = vertices.shape[1]
        if radii.shape != (N2,):
            raise ValueError("radii need to have shape (N,)")
        if connectivity.ndim != 2 or connectivity.shape[1] != 2:
            raise ValueError("connectivity must have shape (E, 2)")
        if connectivity.size > 0:
            if connectivity.min() < 0 or connectivity.max() >= N2:
                raise ValueError("connectivity indices out of bounds")
        points = vertices.T  # PyVista expects (N,3)
        poly = pv.PolyData()
        poly.points = points
        num_edges = connectivity.shape[0]
        cells = np.full((num_edges, 3), 2, dtype=np.int_)
        if num_edges > 0:
            cells[:, 1] = connectivity[:, 0]
            cells[:, 2] = connectivity[:, 1]
        poly.lines = cells
        poly[
            "scalars"
        ] = radii  # this does the coloring, change if you want 1 color, for now removing it causes an error
        min_radius = float(np.min(radii))
        max_radius = float(np.max(radii))
        if min_radius <= 0.0:
            min_radius = 1e-10

        tube = poly.strip().tube(
            radius=min_radius,
            scalars="scalars",
            radius_factor=max_radius / min_radius,
            n_sides=n_sides,
        )
        tube = tube.triangulate()

        return tube.clean()
