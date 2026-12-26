__doc__ = """ Geometry Initializer """

import pyvista as pv
import numpy as np
from elastica._linalg import (
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_norm,
)
from numba import njit
from tqdm import tqdm
from mesh_pyelastica.SDF import SDF


class Geometry:
    """
    This is the base class for initalizing simulation object geometry.

    Attributes:
    -----------

    mesh:
        - Stores the mesh geometry of the object as a pyvista PolyData object.
        - The mesh can be initialized directly by providing a pyvista PolyData object

    SDF:
        - Stores the signed distance function (SDF) geometry of the object as a class derived from the SignedDistanceFunction class in SDF.py file.
        - The SDF can be initialized directly by providing a class derived from the SignedDistanceFunction class in SDF.py file.


    Methods:
    --------
    Geometry.visualize():
    Parameters: None
        - This method visualizes the mesh and SDF.

    Geometry.generate_mesh_from_SDF(bounds, number_of_points):
    Parameters:
        - bounds: A tuple of three tuples, each containing the min and max values for x, y, and z axes respectively. Example: ((xmin,xmax), (ymin,ymax), (zmin,zmax))
        - number_of_points: A tuple of three integers representing the number of points along each axis for mesh generation. Example: (n_x, n_y, n_z))
        - This method generates a mesh from the SDF using the provided bounds and number of points for mesh generation. The generated mesh is stored in the mesh attribute of the class.

    """

    def __init__(
        self, mesh: pv.PolyData = None, SDF: SDF = None, centering=True
    ) -> None:
        if mesh is None and SDF is None:
            raise ValueError(
                "Either a mesh or a signed distance function (SDF) must be provided for initialization."
            )
        if mesh is not None and SDF is not None:
            Warning(
                "Both a mesh and a signed distance function (SDF) are provided. For best results ensure that they are consistent with each other using the visualize method and consider providing only one of them for initialization."
            )
        self.mesh = mesh
        if self.mesh is not None:
            self._mesh_init(centering)
        self.SDF = SDF

    def _mesh_init(self, centering=True):
        self.mesh = self.mesh.triangulate()
        if centering:
            self.mesh.translate(
                -np.array(self.mesh.center), inplace=True
            )  # translate mesh to origin for consistency with SDF
        self.vertex_area_calculation()
        self.vertices = self.mesh.points.T
        self.face_indices_calculation(
            self.mesh.faces,
            len(self.mesh.regular_faces),
        )
        try:
            self.vertex_normals = self.mesh.active_normals.T
        except AttributeError:
            self.vertex_normals = None
        try:
            self.texture_vertices = self.mesh.active_texture_coordinates.T
        except AttributeError:
            self.texture_vertices = None

    def vertex_area_calculation(self):
        points = self.mesh.points
        faces = self.mesh.faces.reshape(-1, 4)[:, 1:]  # drop the leading 3

        n_vertices = points.shape[0]
        vertex_area = np.zeros(n_vertices)

        for tri in faces:
            i, j, k = tri

            p0 = points[i]
            p1 = points[j]
            p2 = points[k]

            # triangle area
            area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))

            share = area / 3.0

            vertex_area[i] += share
            vertex_area[j] += share
            vertex_area[k] += share

        self.vertex_area = vertex_area

    def face_indices_calculation(self, pvfaces: np.ndarray, n_pv_faces: int):
        face_indices = []
        vertex_no = 0
        face_count = 0
        for i in range(n_pv_faces):
            if pvfaces[vertex_no] == 3:
                # face is a triangle
                face_indices.append(
                    pvfaces[[vertex_no + 1, vertex_no + 2, vertex_no + 3]]
                )
                vertex_no += 4
                face_count += 1
            else:
                # face has 4 vertices
                face_indices.append(
                    pvfaces[[vertex_no + 1, vertex_no + 2, vertex_no + 3]]
                )
                face_indices.append(
                    pvfaces[[vertex_no + 1, vertex_no + 3, vertex_no + 4]]
                )
                vertex_no += 5
                face_count += 2
        self.n_faces = face_count
        self.face_indices = np.array(face_indices).T

    def visualize(
        self,
        bounds: tuple = None,
        number_of_points: tuple = None,
        with_normals: bool = False,
    ) -> None:
        """
        This function visualizes the SDF and mesh using pyvista.
        """
        Warning("The SDF visualized is only an approximation of the actual SDF.")
        pyvista_plotter = pv.Plotter()
        if self.SDF is not None:
            if bounds is None or number_of_points is None:
                raise ValueError(
                    "Bounds and number of points must be provided for SDF visualization."
                )
            polydata = self._generate_mesh_from_SDF(self.SDF, bounds, number_of_points)
            pyvista_plotter.add_mesh(polydata, color="blue", opacity=0.5, label="SDF")

        if self.mesh is not None:
            pyvista_plotter.add_mesh(
                self.mesh,
                color="red",
                opacity=0.5,
                show_edges=True,
                label="Mesh",
                edge_color="black",
            )
            if with_normals:
                pyvista_plotter.plot_normals(mag=0.1, show_edges=True)
        pyvista_plotter.add_legend(bcolor="w", face=None)
        pyvista_plotter.show()

    # def generate_radially_symmetric_cylindrical_SDF_from_mesh(
    #     self, z_axis, z_start, z_end, n_z, eps, z_distribution=None
    # ):
    #     z = _batch_product_i_ik_to_k(z_axis, self.mesh.points.T)
    #     r = _batch_norm(self.mesh.points.T - _batch_product_i_k_to_ik(z_axis, z))
    #     L = z_end - z_start
    #     if z_distribution == None:
    #         z_ = np.linspace(-L / 2, L / 2, n_z)
    #         dz = z_[1] - z_[0]
    #         r_ = np.zeros_like(z_)
    #         for i, zi in enumerate(z_[1:-1]):
    #             segment = abs(z - z_start - L / 2 - zi) < eps
    #             count = 0
    #             while np.sum(segment) < 1:
    #                 count += 1
    #                 segment = abs(z - z_start - L / 2 - zi) < eps * 2**count
    #             r_[i + 1] = r[segment].mean()
    #         r_ = np.array(r_)

    #         @njit(cache=True)
    #         def interpolated_function(z_val, theta):
    #             z_normalized = (z_val + L / 2) / dz
    #             z_down = np.maximum(np.minimum(np.floor(z_normalized), n_z - 1), 0)
    #             z_up = np.minimum(z_down + 1, n_z - 1)
    #             t = z_normalized - z_down
    #             r_val = (1 - t) * r_[z_down.astype(np.int64)] + (t) * r_[
    #                 z_up.astype(np.int64)
    #             ]
    #             x_val = r_val * np.cos(theta)
    #             y_val = r_val * np.sin(theta)
    #             z_val = np.zeros_like(theta) + dz
    #             mag = np.sqrt(x_val**2 + y_val**2 + z_val**2)
    #             return r_val, x_val / mag, y_val / mag, z_val / mag

    #     else:
    #         z_ = -L / 2 + L * z_distribution
    #         r_ = np.zeros_like(z_)
    #         for i, zi in enumerate(z_[1:-1]):
    #             segment = abs(z - z_start - L / 2 - zi) < eps
    #             count = 0
    #             while np.sum(segment) < 1:
    #                 count += 1
    #                 segment = abs(z - z_start - L / 2 - zi) < eps * 2**count
    #             r_[i + 1] = r[segment].mean()
    #         r_ = np.array(r_)

    #         @njit(cache=True)
    #         def interpolated_function(z_val, theta):
    #             z_normalized = np.maximum(np.minimum(z_val + L / 2, L), 0)
    #             z_up = np.minimum(z_down + 1, n_z - 1)
    #             t = z_normalized - z_down
    #             r_val = (1 - t) * r_[z_down.astype(np.int64)] + (t) * r_[
    #                 z_up.astype(np.int64)
    #             ]
    #             x_val = r_val * np.cos(theta)
    #             y_val = r_val * np.sin(theta)
    #             z_val = np.zeros_like(theta) + dz
    #             mag = np.sqrt(x_val**2 + y_val**2 + z_val**2)
    #             return r_val, x_val / mag, y_val / mag, z_val / mag

    #     return interpolated_function

    # def generate_cylindrical_SDF_from_mesh(
    #     self, z_axis, x_axis, z_start, z_end, n_z, n_theta, eps
    # ):
    #     assert np.dot(x_axis, z_axis) < 1e-6  # needs to be orthogonal
    #     y_axis = np.cross(z_axis, x_axis)
    #     z = _batch_product_i_ik_to_k(z_axis, self.mesh.points.T)
    #     radial_vector = self.mesh.points.T - _batch_product_i_k_to_ik(z_axis, z)
    #     r = _batch_norm(radial_vector)
    #     theta = np.arctan2(
    #         _batch_product_i_ik_to_k(y_axis, radial_vector),
    #         _batch_product_i_ik_to_k(x_axis, radial_vector),
    #     )
    #     L = z_end - z_start
    #     z_ = np.linspace(-L / 2, L / 2, n_z)
    #     theta_ = np.linspace(-np.pi, np.pi, n_theta)
    #     dtheta = theta_[1] - theta_[0]
    #     dz = z_[1] - z_[0]
    #     r_ = np.zeros((n_z, n_theta))
    #     print("Generating interpolation function:")
    #     for i, zi in tqdm(enumerate(z_[1:-1])):
    #         for j, thetaj in enumerate(theta_):
    #             segment = (abs(z - z_start - L / 2 - zi) < eps) * (
    #                 abs(theta - thetaj) < eps
    #             )
    #             count = 0
    #             while np.sum(segment) < 1:
    #                 count += 1
    #                 segment = (abs(z - z_start - L / 2 - zi) < eps * 2**count) * (
    #                     abs(theta - thetaj) < eps * 2**count
    #                 )
    #             r_[i + 1, j] += r[segment].mean()

    #     @njit(cache=True)
    #     def interpolated_function(z_val, theta):
    #         z_normalized = (z_val + L / 2) / dz
    #         z_down = np.maximum(np.minimum(np.floor(z_normalized), n_z - 1), 0).astype(
    #             np.int64
    #         )
    #         z_up = np.minimum(z_down + 1, n_z - 1).astype(np.int64)
    #         theta_normalized = theta / dtheta
    #         theta_down = np.maximum(
    #             np.minimum(np.floor(theta_normalized), n_theta - 1), 0
    #         ).astype(np.int64)
    #         theta_up = np.minimum(theta_down + 1, n_theta - 1).astype(np.int64)
    #         w11 = (z_up - z_normalized) * (theta_up - theta_normalized)
    #         w12 = (z_up - z_normalized) * (theta_normalized - theta_down)
    #         w21 = (z_normalized - z_down) * (theta_up - theta_normalized)
    #         w22 = (z_normalized - z_down) * (theta_normalized - theta_down)
    #         # bilinear interpolation
    #         r_val = np.zeros_like(z_val)
    #         x_val = np.zeros_like(z_val)
    #         y_val = np.zeros_like(z_val)
    #         z_val = np.zeros_like(z_val)
    #         b_3 = dz
    #         for i in range(len(z_val)):
    #             r_val[i] = (
    #                 w11[i] * r_[z_down[i], theta_down[i]]
    #                 + w12[i] * r_[z_down[i], theta_up[i]]
    #                 + w21[i] * r_[z_up[i], theta_down[i]]
    #                 + w22[i] * r_[z_up[i], theta_up[i]]
    #             )
    #             a_1 = r_[z_down[i], theta_up[i]] * np.cos(theta_up[i] * dtheta) - r_[
    #                 z_down[i], theta_down[i]
    #             ] * np.cos(theta_down[i] * dtheta)
    #             a_2 = r_[z_down[i], theta_up[i]] * np.sin(theta_up[i] * dtheta) - r_[
    #                 z_down[i], theta_down[i]
    #             ] * np.sin(theta_down[i] * dtheta)
    #             b_1 = (
    #                 r_[z_up[i], theta_down[i]] - r_[z_down[i], theta_down[i]]
    #             ) * np.cos(theta_down[i] * dtheta)
    #             b_2 = (
    #                 r_[z_up[i], theta_down[i]] - r_[z_down[i], theta_down[i]]
    #             ) * np.sin(theta_down[i] * dtheta)
    #             x_val[i] = a_2 * b_3
    #             y_val[i] = -a_1 * b_3
    #             z_val[i] = a_1 * b_2 - a_2 * b_1
    #         mag = np.sqrt(x_val**2 + y_val**2 + z_val**2)
    #         return r_val, x_val / mag, y_val / mag, z_val / mag

    #     return interpolated_function

    def generate_mesh_from_SDF(self, bounds, number_of_points):
        if self.SDF is None:
            raise ValueError("SDF must be provided to generate mesh from SDF.")
        polydata = self._generate_mesh_from_SDF(self.SDF, bounds, number_of_points)
        self.mesh = polydata
        self._mesh_init(centering=False)

    @staticmethod
    def _generate_mesh_from_SDF(SDF, bounds, number_of_points) -> None:
        """
        This method generates a mesh from the given signed distance function (SDF).
        The SDF must be a class derived from the SignedDistanceFunction class in SDF.py file.
        """

        # generate mesh from defining function
        xmin, xmax = bounds[0]
        ymin, ymax = bounds[1]
        zmin, zmax = bounds[2]
        nx, ny, nz = number_of_points

        x = np.linspace(xmin, xmax, nx)
        y = np.linspace(ymin, ymax, ny)
        z = np.linspace(zmin, zmax, nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        if SDF.coordinate_system == "cartesian":
            F, _ = SDF.defining_function(X.flatten(), Y.flatten(), Z.flatten())

        elif SDF.coordinate_system == "cylindrical":
            R, Theta, Zc = SDF.cartesian_to_cylindrical(
                X.flatten(), Y.flatten(), Z.flatten()
            )
            F, _ = SDF.defining_function(R, Theta, Zc)

        elif SDF.coordinate_system == "spherical":
            R, Theta, Phi = SDF.cartesian_to_spherical(
                X.flatten(), Y.flatten(), Z.flatten()
            )
            F, _ = SDF.defining_function(R, Theta, Phi)

        # reshape back to grid
        F = F.reshape((nx, ny, nz))

        grid = pv.ImageData()
        grid.dimensions = (nx, ny, nz)

        grid.origin = (xmin, ymin, zmin)

        grid.spacing = (
            (xmax - xmin) / (nx - 1),
            (ymax - ymin) / (ny - 1),
            (zmax - zmin) / (nz - 1),
        )

        grid.point_data["F"] = F.flatten(order="F")

        polydata = grid.contour(isosurfaces=[0.0], scalars="F")
        polydata = polydata.triangulate()
        polydata = polydata.clean(tolerance=0.0)
        polydata.compute_normals(inplace=True)
        return polydata

    @staticmethod
    def cartesian_to_cylindrical(X, Y, Z):
        R = np.sqrt(X**2 + Y**2)
        Theta = np.arctan2(Y, X)
        return R, Theta, Z

    @staticmethod
    def cartesian_to_spherical(X, Y, Z):
        R = np.sqrt(X**2 + Y**2 + Z**2)
        Theta = np.arctan2(Y, X)  # azimuth
        Phi = np.arccos(Z / (R + 1e-12))  # polar
        return R, Theta, Phi
