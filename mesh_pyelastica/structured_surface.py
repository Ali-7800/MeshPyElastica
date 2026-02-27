__doc__ = """ surface classes and implementation details """

import numpy as np
from elastica.surface.surface_base import SurfaceBase
from elastica.surface.plane import Plane
from mesh_pyelastica.mesh_initializer import Mesh2DFromPoints
from elastica._rotations import _inv_rotate
from elastica.utils import Tolerance
import pyvista as pv


class HalfPlane(Plane):
    def __init__(self, plane_origin, plane_normal, interior_direction):
        """
        Half plane initializer.
        Parameters
        ----------
        plane_origin: np.ndarray
            Origin of the plane.
            Expect (3,1)-shaped array.
        plane_normal: np.ndarray
            The normal vector of the plane, must be normalized.
            Expect (3,1)-shaped array.
        interior_direction: np.ndarray
            The vector defining the half plane interior direction, must be normalized
        """
        super().__init__(plane_origin, plane_normal)
        assert np.allclose(
            np.linalg.norm(interior_direction),
            1,
            atol=float(Tolerance.atol()),
        ), "interior direction is not a unit vector"
        assert np.allclose(
            np.dot(interior_direction, plane_normal),
            0,
            atol=float(Tolerance.atol()),
        ), "interior direction and normal must be orthogonal"
        self.interior_direction = interior_direction
        self.line_direction = np.cross(self.interior_direction, self.normal)


class FunctionBasedSurface(SurfaceBase):
    def __init__(self, defining_function, origin, x_axis, y_axis):
        """
        Function based surface initializer.
        Parameters
        ----------
        defining_function: callable
            Function that defines the surface and normal vectors.
            Expect takes an x position and y position and returns surface height value and surface normal vector components.
        origin: np.ndarray
            Origin of the plane the surface is defined on.
            Expect (3,1)-shaped array.
        x_axis: np.ndarray
            x_axis for the function, must be normalized.
            Expect (3,1)-shaped array.
        y_axis: np.ndarray
            y_axis for the function, must be normalized.
            Expect (3,1)-shaped array.
        """
        self.defining_function = defining_function
        self.origin = origin.reshape((3, 1))
        assert np.allclose(
            np.linalg.norm(x_axis),
            1,
            atol=float(Tolerance.atol()),
        ), "x_axis is not a unit vector"
        assert np.allclose(
            np.linalg.norm(y_axis),
            1,
            atol=float(Tolerance.atol()),
        ), "y_axis is not a unit vector"
        assert np.allclose(
            np.dot(x_axis, y_axis),
            0,
            atol=float(Tolerance.atol()),
        ), "x_axis and y_axis must be orthogonal"
        self.x_axis = x_axis
        self.y_axis = y_axis
        self.z_axis = np.cross(self.x_axis, self.y_axis)

    def sample_mesh(self, x_positions, y_positions):
        """
        returns a mesh of the surface based on the provided x_positions and y_positions.
        Parameters
        ----------
        x_positions: np.ndarray
            x positions where the surface will be sampled.
            Expect (3,N)-shaped array.
        y_positions: np.ndarray
            y positions where the surface will be sampled.
            Expect (3,M)-shaped array.
        """
        xx, yy = np.meshgrid(x_positions, y_positions)
        zz, _, _, _ = self.defining_function(xx, yy)
        points = np.c_[xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]
        mesh = Mesh2DFromPoints(points)
        rotation_matrix = np.dstack(
            (np.eye(3), np.vstack((self.x_axis, self.y_axis, self.z_axis)))
        )
        rotation_vector = _inv_rotate(rotation_matrix)[:, 0]
        rotation_angle = np.linalg.norm(rotation_vector)
        mesh.rotate(rotation_vector / rotation_angle, np.rad2deg(rotation_angle))
        mesh.translate(self.origin)
        return mesh


class TubeSystem(SurfaceBase):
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
        super().__init__()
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
        self.mesh = Mesh(pv_mesh)
        # self.open_ends = bool(open_ends)

        # self.origin = self.vertices.mean(axis=0).reshape(3, 1)

    # self.normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # only need normal and origin so surface class will work (?)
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
