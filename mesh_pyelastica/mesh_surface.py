__doc__ = """ surface classes and implementation details """


import numpy as np
from elastica.surface.surface_base import SurfaceBase
from numpy.testing import assert_allclose
from elastica.utils import Tolerance
from numba import njit


class MeshSurface(SurfaceBase):
    """
    Mesh surface initializer.
        Attributes
        ----------
        mesh: mesh class object of a surface 3D model
        grid_dimension: int
        grid_size: float
    """

    def __init__(
        self,
        mesh,
        grid_dimension,
        grid_size,
    ):
        self.n_faces = mesh.face_normals.shape[-1]
        for face in range(self.n_faces):
            try:
                assert_allclose(
                    np.linalg.norm(mesh.face_normals[:, face]),
                    1.0,
                    atol=Tolerance.atol(),
                    err_msg="face " + str(face) + "'s normal is not a unit vector",
                )
            except AssertionError:
                mesh.face_normals[:, face] = mesh.face_normals[:, face - 1]
        self.face_normals = np.float64(mesh.face_normals)
        self.face_centers = mesh.face_centers
        self.faces = mesh.faces
        self.grid_size = grid_size
        self.grid_dimension = grid_dimension
        self.x_min = np.min(self.faces[0, :, :])  # grid x zero position
        self.y_min = np.min(self.faces[1, :, :])  # grid y zero position
        self.z_min = np.min(self.faces[2, :, :])  # grid z zero position
        self.side_vectors = np.zeros((3, 3, self.n_faces))  # coords,sides,faces
        self.side_vectors[:, 0, :] = self.faces[:, 1, :] - self.faces[:, 0, :]  # AB
        self.side_vectors[:, 1, :] = self.faces[:, 2, :] - self.faces[:, 0, :]  # AC
        self.side_vectors[:, 2, :] = self.faces[:, 2, :] - self.faces[:, 1, :]  # BC

        print("Creating a grid for the mesh surface, this may take a while")
        if self.grid_dimension == 2:
            face_x_left = np.min(self.faces[0, :, :], axis=0)
            face_x_right = np.max(self.faces[0, :, :], axis=0)
            face_y_down = np.min(self.faces[1, :, :], axis=0)
            face_y_up = np.max(self.faces[1, :, :], axis=0)
            self.surface_grid = dict(
                self.create_surface_grid_2D(
                    self.faces,
                    self.grid_size,
                    self.x_min,
                    self.y_min,
                    face_x_left,
                    face_x_right,
                    face_y_down,
                    face_y_up,
                )
            )
        elif self.grid_dimension == 3:
            face_x_left = np.min(self.faces[0, :, :], axis=0)
            face_x_right = np.max(self.faces[0, :, :], axis=0)
            face_y_down = np.min(self.faces[1, :, :], axis=0)
            face_y_up = np.max(self.faces[1, :, :], axis=0)
            face_z_back = np.min(self.faces[2, :, :], axis=0)
            face_z_front = np.max(self.faces[2, :, :], axis=0)
            self.surface_grid = dict(
                self.create_surface_grid_3D(
                    self.faces,
                    self.grid_size,
                    self.x_min,
                    self.y_min,
                    self.z_min,
                    face_x_left,
                    face_x_right,
                    face_y_down,
                    face_y_up,
                    face_z_back,
                    face_z_front,
                )
            )
        else:
            raise (
                "Please select a valid grid dimension. Either 2 for 2D grids or 3 for 3D grids"
            )

    @staticmethod
    @njit(cache=True)
    def create_surface_grid_2D(
        faces,
        grid_size,
        x_min,
        y_min,
        face_x_left,
        face_x_right,
        face_y_down,
        face_y_up,
    ):
        n_x_positions = int(
            np.ceil((np.max(faces[0, :, :]) - x_min) / grid_size)
        )  # number of grid sizes that fit in x direction
        n_y_positions = int(
            np.ceil((np.max(faces[1, :, :]) - y_min) / grid_size)
        )  # number of grid sizes that fit in y direction
        faces_grid = dict()
        for i in range(n_x_positions):
            x_left = x_min + (
                max(0, i - 1) * grid_size
            )  # current grid square left x coordinate
            x_right = x_min + (
                min(n_x_positions - 1, i + 1) * grid_size
            )  # current grid square right x coordinate
            for j in range(n_y_positions):
                y_down = y_min + (
                    max(0, j - 1) * grid_size
                )  # current grid square down y coordinate
                y_up = y_min + (
                    min(n_y_positions - 1, j + 1) * grid_size
                )  # current grid square up y coordinate
                if (
                    len(
                        np.where(
                            (
                                (
                                    face_y_down > y_up
                                )  # if face_y_down coordinate is greater than grid square up position then face is above grid square
                                + (
                                    face_y_up < y_down
                                )  # if face_y_up coordinate is lower than grid square down position then face is below grid square
                                + (
                                    face_x_right < x_left
                                )  # if face_x_right coordinate is lower than grid square left position then face is to the left of the grid square
                                + (
                                    face_x_left > x_right
                                )  # if face_x_left coordinate is greater than grid square right position then face is to the right of the grid square
                            )
                            == 0  # if the face is not below, above, to the right of or, to the left of the grid then they must intersect
                        )[0]
                    )
                    > 0
                ):
                    faces_grid[(i, j)] = np.where(
                        (
                            (face_y_down > y_up)
                            + (face_y_up < y_down)
                            + (face_x_right < x_left)
                            + (face_x_left > x_right)
                        )
                        == 0
                    )[0]
        return faces_grid

    @staticmethod
    @njit(cache=True)
    def create_surface_grid_3D(
        faces,
        grid_size,
        x_min,
        y_min,
        z_min,
        face_x_left,
        face_x_right,
        face_y_down,
        face_y_up,
        face_z_back,
        face_z_front,
    ):
        n_x_positions = int(
            np.ceil((np.max(faces[0, :, :]) - x_min) / grid_size)
        )  # number of grid sizes that fit in x direction
        n_y_positions = int(
            np.ceil((np.max(faces[1, :, :]) - y_min) / grid_size)
        )  # number of grid sizes that fit in y direction
        n_z_positions = int(
            np.ceil((np.max(faces[2, :, :]) - z_min) / grid_size)
        )  # number of grid sizes that fit in z direction
        faces_grid = dict()
        for i in range(n_x_positions):
            x_left = x_min + (
                max(0, i - 1) * grid_size
            )  # current grid cube left x coordinate
            x_right = x_min + (
                min(n_x_positions - 1, i + 1) * grid_size
            )  # current grid cube right x coordinate
            for j in range(n_y_positions):
                y_down = y_min + (
                    max(0, j - 1) * grid_size
                )  # current grid cube down y coordinate
                y_up = y_min + (
                    min(n_y_positions - 1, j + 1) * grid_size
                )  # current grid cube up y coordinate
                for k in range(n_z_positions):
                    z_back = z_min + (
                        max(0, k - 1) * grid_size
                    )  # current grid cube back z coordinate
                    z_front = z_min + (
                        min(n_z_positions - 1, k + 1) * grid_size
                    )  # current grid cube front z coordinate
                    if (
                        len(
                            np.where(
                                (
                                    (
                                        face_y_down > y_up
                                    )  # if face_y_down coordinate is greater than grid cube up position then face is above grid cube
                                    + (
                                        face_y_up < y_down
                                    )  # if face_y_up coordinate is lower than grid cube down position then face is below grid cube
                                    + (
                                        face_x_right < x_left
                                    )  # if face_x_right coordinate is lower than grid cube left position then face is to the left of the grid cube
                                    + (
                                        face_x_left > x_right
                                    )  # if face_x_left coordinate is greater than grid cube right position then face is to the right of the grid cube
                                    + (
                                        face_z_front < z_back
                                    )  # if face_z_front coordinate is lower than grid cube back position then face is behind the grid cube
                                    + (
                                        face_z_back > z_front
                                    )  # if face_z_back coordinate is greater than grid cube front position then face is in front of the grid cube
                                )
                                == 0  # if the face is not below, above, behind, in front of, to the right of, or to the left of the grid cube then they must intersect
                            )[0]
                        )
                        > 0
                    ):
                        faces_grid[(i, j, k)] = np.where(
                            (
                                (face_y_down > y_up)
                                + (face_y_up < y_down)
                                + (face_x_right < x_left)
                                + (face_x_left > x_right)
                                + (face_z_front < z_back)
                                + (face_z_back > z_front)
                            )
                            == 0
                        )[0]
        return faces_grid
