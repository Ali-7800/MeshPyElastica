__doc__ = """ Test Geometry initialization with attributes in MeshElastica """

from mesh_pyelastica import Geometry
import numpy as np
from numpy.testing import assert_allclose
import pyvista as pv


class TestMesh:
    def cube_geometry_init(self, centering=False):
        """
        This function initializes Geometry using a pyvista mesh.
        """
        mock_geometry = Geometry(
            mesh=pv.Cube(x_length=2, y_length=2, z_length=2), centering=centering
        )
        return mock_geometry

    def test_vertices(self):
        """
        This functions tests the positions of the vertices generated.
        """

        """
        Testing cube mesh using pyvista mesh.
        """
        mock_geometry = self.cube_geometry_init()
        calculated_vertices = np.array(
            [
                [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
                [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
            ]
        )
        assert_allclose(calculated_vertices, mock_geometry.vertices)

    def test_mesh_face_indices(self):
        """
        This functions tests the indices of the vertices that comprise each face.
        """
        """
        Testing cube mesh using pyvista mesh.
        """
        mock_geometry = self.cube_geometry_init()
        calculated_face_indices = np.array(
            [
                [0, 2, 4, 6, 0, 7, 3, 6, 0, 5, 1, 6],
                [1, 3, 5, 7, 4, 1, 2, 5, 3, 4, 7, 2],
                [3, 1, 7, 5, 1, 4, 5, 2, 4, 3, 2, 7],
            ]
        )
        assert_allclose(
            self.from_smallest_index(mock_geometry.face_indices),
            self.from_smallest_index(calculated_face_indices),
        )

    @staticmethod
    def from_smallest_index(face_indices):
        """
        This function starts each triangle at its smallest index and keeps its orientation,
        because the vertex a triangle starts from depends on the version of VTK.
        """
        return np.array([np.roll(face, -np.argmin(face)) for face in face_indices.T]).T
