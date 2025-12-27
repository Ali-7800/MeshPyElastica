__doc__ = """ Test mesh initialization with attributes in Elastica """

from mesh_pyelastica import (
    Mesh,
    Mesh2DFromPoints,
    MeshFromFile,
)
import numpy as np
from numpy.testing import assert_allclose
from sys import platform
import pyvista as pv


class TestMesh:
    def cube_mesh_init(self, invert_normals=False):
        """
        This function initialized initialization using a pyvista mesh.
        """
        mock_mesh = Mesh(pv.Cube(x_length=2, y_length=2, z_length=2), invert_normals)
        return mock_mesh

    def test_mesh_invert_normals(self):
        """
        This function tests the mesh invert normals attribute.
        """
        mock_mesh_false = self.cube_mesh_init()
        assert mock_mesh_false.invert_normals == False

        mock_mesh_true = self.cube_mesh_init(invert_normals=True)
        assert mock_mesh_true.invert_normals == True

    def test_vertices(self):
        """
        This functions tests the positions of the vertices generated.
        """

        """
        Testing cube mesh using pyvista mesh.
        """
        mock_mesh = self.cube_mesh_init()
        calculated_vertices = np.array(
            [
                [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
                [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
            ]
        )
        assert_allclose(calculated_vertices, mock_mesh.vertices)

    def test_mesh_faces(self):
        """
        This functions tests the geometry of faces generated.
        """

        """
        Testing cube mesh using pyvista mesh.
        """
        mock_mesh = self.cube_mesh_init()
        calculated_faces = np.array(
            [
                [
                    [
                        -1,
                        -1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                    ],
                    [
                        -1,
                        -1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                    ],
                    [
                        -1,
                        -1,
                        1,
                        1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                    ],
                ],
                [
                    [
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        -1,
                    ],
                    [
                        -1,
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                        1,
                    ],
                    [
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        1,
                        1,
                        1,
                        -1,
                        1,
                        1,
                    ],
                ],
                [
                    [
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        1,
                        1,
                    ],
                    [
                        1,
                        1,
                        -1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        1,
                        1,
                    ],
                    [
                        1,
                        -1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        1,
                        1,
                    ],
                ],
            ],
        )
        assert_allclose(mock_mesh.faces, calculated_faces)

    def test_mesh_face_indices(self):
        """
        This functions tests the indices of the vertices that comprise each face.
        """
        """
        Testing cube mesh using pyvista mesh.
        """
        mock_mesh = self.cube_mesh_init()
        calculated_face_indices = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 5, 6],
                [4, 6, 7],
                [0, 4, 7],
                [0, 7, 1],
                [3, 2, 6],
                [3, 6, 5],
                [0, 3, 5],
                [0, 5, 4],
                [1, 7, 6],
                [1, 6, 2],
            ]
        )
        assert_allclose(mock_mesh.face_indices, calculated_face_indices)

    def test_face_normals(self):
        """
        This functions tests the face normals of the cube mesh.
        """

        """
        Testing cube mesh using pyvista mesh.
        """
        mock_mesh = self.cube_mesh_init()
        calculated_face_normals = np.array(
            [
                [
                    -1,
                    -1,
                    1,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                [
                    0,
                    0,
                    0,
                    0,
                    -1,
                    -1,
                    1,
                    1,
                    0,
                    0,
                    0,
                    0,
                ],
                [
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    -1,
                    -1,
                    1,
                    1,
                ],
            ]
        )
        assert_allclose(mock_mesh.face_normals, calculated_face_normals)
        mock_mesh = self.cube_mesh_init(invert_normals=True)
        assert_allclose(mock_mesh.face_normals, -calculated_face_normals)

    def test_face_centers(self):
        """
        This functions tests the face centers of the cube mesh.
        """

        """
        Testing cube mesh using pyvista mesh.
        """
        mock_mesh = self.cube_mesh_init()
        calculated_face_centers = np.array(
            [
                [
                    -1.0,
                    -1.0,
                    1.0,
                    1.0,
                    0.33333333,
                    -0.33333333,
                    -0.33333333,
                    0.33333333,
                    -0.33333333,
                    0.33333333,
                    0.33333333,
                    -0.33333333,
                ],
                [
                    -0.33333333,
                    0.33333333,
                    0.33333333,
                    -0.33333333,
                    -1.0,
                    -1.0,
                    1.0,
                    1.0,
                    0.33333333,
                    -0.33333333,
                    -0.33333333,
                    0.33333333,
                ],
                [
                    0.33333333,
                    -0.33333333,
                    -0.33333333,
                    0.33333333,
                    -0.33333333,
                    0.33333333,
                    0.33333333,
                    -0.33333333,
                    -1.0,
                    -1.0,
                    1.0,
                    1.0,
                ],
            ]
        )
        assert_allclose(mock_mesh.face_centers, calculated_face_centers, atol=1e-6)

    def test_mesh_scale(self):
        """
        This functions tests the scaling of the cube mesh.
        """
        mock_mesh = self.cube_mesh_init()
        """
        The scale of the cube mesh is 2 in all directions because
        its a uniform cube with side 2 situated at origin.
        """
        calculated_mesh_scale = np.array([2, 2, 2])
        assert_allclose(mock_mesh.scale, calculated_mesh_scale)

    def test_mesh_center(self):
        """
        This functions tests the center of the cube mesh.
        """
        mock_mesh = self.cube_mesh_init()
        """
        The cube is situated at the origin.
        """
        calculated_mesh_center = np.array([0, 0, 0])
        assert_allclose(mock_mesh.center, calculated_mesh_center)

    def test_mesh_orientation(self):
        """
        This functions tests the orientation of the cube mesh.
        """
        mock_mesh = self.cube_mesh_init()
        """
        The cube is situated at the origin and the initial orientation is upright
        in the general 3-D cartesian plane.
        """
        calculated_mesh_orientation = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert_allclose(mock_mesh.orientation, calculated_mesh_orientation)


class TestMesh2DFromPoints:
    def flat_mesh_init(self, invert_normals=False):
        """
        This function initializes a new flat 2 by 2 vertex flat square mesh.
        """
        # Define a simple flat mesh
        n = 2
        x = np.linspace(-1, 1, num=n)
        y = np.linspace(-1, 1, num=n)
        xx, yy = np.meshgrid(x, y)
        zz = np.zeros_like(xx)
        # Get the points as a 2D NumPy array (N by 3)
        points = np.c_[xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]
        mock_mesh = Mesh2DFromPoints(points, invert_normals)

        return mock_mesh

    def test_vertices(self):
        """
        This functions tests the positions of the vertices generated.
        """

        mock_mesh = self.flat_mesh_init()
        calculated_vertices = np.array(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
        ).T
        assert_allclose(calculated_vertices, mock_mesh.vertices)

    def test_mesh_faces(self):
        """
        This functions tests the geometry of faces generated.
        """

        mock_mesh = self.flat_mesh_init()
        calculated_faces = np.array(
            [
                [[1.0, -1.0], [-1.0, -1.0], [1.0, 1.0]],
                [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]],
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            ]
        )
        assert_allclose(mock_mesh.faces, calculated_faces)

    def test_mesh_face_indices(self):
        """
        This functions tests the indices of the vertices that comprise each face.
        """
        mock_mesh = self.flat_mesh_init()
        calculated_face_indices = np.array([[3.0, 2.0, 1.0], [2.0, 0.0, 1.0]])
        assert_allclose(mock_mesh.face_indices, calculated_face_indices)

    def test_face_normals(self):
        """
        This functions tests the face normals of the flat mesh.
        """
        mock_mesh = self.flat_mesh_init()
        calculated_face_normals = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        assert_allclose(mock_mesh.face_normals, calculated_face_normals)

        """
        Testing invert normals
        """
        mock_mesh_inverted = self.flat_mesh_init(invert_normals=True)
        assert_allclose(mock_mesh_inverted.face_normals, -calculated_face_normals)

    def test_face_centers(self):
        """
        This functions tests the face centers of the cube mesh.
        """

        """
        Testing cube mesh in stl file format.
        """
        mock_mesh = self.flat_mesh_init()
        calculated_face_centers = np.array(
            [[0.333333, -0.333333], [0.333333, -0.333333], [0.0, 0.0]]
        )

        assert_allclose(mock_mesh.face_centers, calculated_face_centers, atol=1e-6)

    def test_mesh_scale(self):
        """
        This functions tests the scaling of the flat mesh.
        """
        mock_mesh = self.flat_mesh_init()
        """
        It is a 2x2 flat square so it should be 2x2x0
        """
        calculated_mesh_scale = np.array([2, 2, 0])
        assert_allclose(mock_mesh.scale, calculated_mesh_scale)

    def test_mesh_center(self):
        """
        This functions tests the center of the flat mesh.
        """
        mock_mesh = self.flat_mesh_init()
        """
        The square is centered at the origin.
        """
        calculated_mesh_center = np.array([0, 0, 0])
        assert_allclose(mock_mesh.center, calculated_mesh_center)

    def test_mesh_orientation(self):
        """
        This functions tests the orientation of the cube mesh.
        """
        mock_mesh = self.flat_mesh_init()
        calculated_mesh_orientation = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert_allclose(mock_mesh.orientation, calculated_mesh_orientation)


class TestMeshFromFile:
    """
    A dummy cube mesh stl file is used for testing at tests/cube.stl
    This dummy file was created using the open source code for creating meshes using 'numpy-stl'
    in numpy-stl documentation (https://numpy-stl.readthedocs.io/en/latest/usage.html#initial-usage)
    """

    def cube_mesh_stl_init(self, invert_normals=False):
        """
        This function initializes a new cube mesh in stl file format.
        """
        if platform == "win32":
            path = r"tests\cube.stl"
        else:
            path = r"tests/cube.stl"

        mock_mesh = MeshFromFile(path, invert_normals)
        return mock_mesh

    """
    A dummy cube mesh obj file is used for testing at tests/cube.obj
    This dummy file was created manually by guidelines at https://all3dp.com/1/obj-file-format-3d-printing-cad/
    """

    def cube_mesh_obj_init(self, invert_normals=False):
        """
        This function initializes a new cube mesh in obj file format.
        """
        if platform == "win32":
            path = r"tests\cube.obj"
        else:
            path = r"tests/cube.obj"

        mock_mesh = MeshFromFile(path, invert_normals)
        return mock_mesh

    def test_vertices(self):
        """
        This functions tests the positions of the vertices generated.
        """

        """
        Testing cube mesh in stl file format.
        """
        mock_mesh = self.cube_mesh_stl_init()
        calculated_vertices = np.array(
            [
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
            ]
        ).T
        assert_allclose(calculated_vertices, mock_mesh.vertices)

        """
        Testing cube mesh in obj file format.
        """
        mock_mesh = self.cube_mesh_obj_init()
        calculated_vertices = np.array(
            [
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
            ]
        ).T
        assert_allclose(calculated_vertices, mock_mesh.vertices)

    def test_mesh_faces(self):
        """
        This functions tests the geometry of faces generated.
        """

        """
        Testing cube mesh in stl file format.
        """
        mock_mesh = self.cube_mesh_stl_init()
        calculated_faces = np.array(
            [
                [
                    [-1, 1, -1, -1, -1, -1, 1, 1, 1, -1, -1, -1],
                    [-1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1],
                    [1, 1, -1, -1, 1, -1, 1, 1, 1, 1, 1, -1],
                ],
                [
                    [-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, -1, -1],
                    [1, 1, -1, 1, -1, 1, -1, 1, 1, 1, -1, -1],
                    [-1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1],
                ],
                [
                    [-1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1],
                    [-1, -1, 1, 1, 1, 1, -1, -1, -1, 1, -1, 1],
                    [-1, -1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1],
                ],
            ]
        )

        assert_allclose(mock_mesh.faces, calculated_faces)

        """
        Testing cube mesh in obj file format.
        """
        calculated_faces = np.array(
            [
                [
                    [
                        1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        1,
                        1,
                    ],
                    [
                        1,
                        -1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        1,
                        -1,
                    ],
                    [
                        -1,
                        -1,
                        -1,
                        -1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                    ],
                ],
                [
                    [
                        -1,
                        -1,
                        1,
                        1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                    ],
                    [
                        -1,
                        -1,
                        1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                    ],
                    [
                        -1,
                        -1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                        1,
                        1,
                        1,
                        -1,
                    ],
                ],
                [
                    [
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        -1,
                        1,
                        1,
                    ],
                    [
                        1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        -1,
                        -1,
                        1,
                        1,
                        1,
                        1,
                    ],
                    [
                        1,
                        -1,
                        1,
                        -1,
                        1,
                        -1,
                        -1,
                        -1,
                        1,
                        -1,
                        1,
                        1,
                    ],
                ],
            ]
        )
        # This is the same as above just rearranged due to the faces being different
        mock_mesh = self.cube_mesh_obj_init()
        print(mock_mesh.faces)
        assert_allclose(mock_mesh.faces, calculated_faces)

    def test_mesh_face_indices(self):
        """
        This functions tests the indices of the vertices that comprise each face.
        """
        """
        Testing cube mesh in stl file format.
        """
        mock_mesh = self.cube_mesh_stl_init()
        calculated_face_indices = np.array(
            [
                [0.0, 1.0, 2.0],
                [2.0, 1.0, 3.0],
                [0.0, 4.0, 5.0],
                [0.0, 5.0, 1.0],
                [4.0, 6.0, 7.0],
                [4.0, 7.0, 5.0],
                [6.0, 2.0, 3.0],
                [6.0, 3.0, 7.0],
                [3.0, 1.0, 7.0],
                [1.0, 5.0, 7.0],
                [0.0, 2.0, 6.0],
                [0.0, 6.0, 4.0],
            ]
        )
        assert_allclose(mock_mesh.face_indices, calculated_face_indices)

        """
        Testing cube mesh in obj file format.
        """
        calculated_face_indices = np.array(
            [
                [0.0, 1.0, 2.0],
                [0.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [4.0, 6.0, 7.0],
                [0.0, 1.0, 5.0],
                [0.0, 5.0, 4.0],
                [0.0, 4.0, 7.0],
                [0.0, 7.0, 3.0],
                [3.0, 2.0, 6.0],
                [3.0, 6.0, 7.0],
                [1.0, 5.0, 6.0],
                [1.0, 6.0, 2.0],
            ]
        )
        mock_mesh = self.cube_mesh_obj_init()
        assert_allclose(mock_mesh.face_indices, calculated_face_indices)

    def test_face_normals(self):
        """
        This functions tests the face normals of the cube mesh.
        """

        """
        Testing cube mesh in stl file format.
        """
        mock_mesh = self.cube_mesh_stl_init()
        calculated_face_normals = np.array(
            [
                [0, 0, -1, -1, 0, 0, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1],
                [-1, -1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
            ]
        )
        assert_allclose(mock_mesh.face_normals, calculated_face_normals)
        mock_mesh = self.cube_mesh_stl_init(invert_normals=True)
        assert_allclose(mock_mesh.face_normals, -calculated_face_normals)

        """
        Testing cube mesh in obj file format.
        """
        mock_mesh = self.cube_mesh_obj_init()
        calculated_face_normals = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0],
                [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0],
            ]
        )
        # This is the same as above just rearranged due to the faces being different
        assert_allclose(mock_mesh.face_normals, calculated_face_normals)
        mock_mesh = self.cube_mesh_obj_init(invert_normals=True)
        assert_allclose(mock_mesh.face_normals, -calculated_face_normals)

    def test_face_centers(self):
        """
        This functions tests the face centers of the cube mesh.
        """

        """
        Testing cube mesh in stl file format.
        """
        mock_mesh = self.cube_mesh_stl_init()
        calculated_face_centers = np.array(
            [
                [
                    -0.333333,
                    0.333333,
                    -1,
                    -1,
                    0.333333,
                    -0.333333,
                    1,
                    1,
                    0.333333,
                    -0.333333,
                    0.333333,
                    -0.333333,
                ],
                [
                    -0.333333,
                    0.333333,
                    -0.333333,
                    0.333333,
                    -0.333333,
                    0.333333,
                    -0.333333,
                    0.333333,
                    1,
                    1,
                    -1,
                    -1,
                ],
                [
                    -1,
                    -1,
                    0.333333,
                    -0.333333,
                    1,
                    1,
                    -0.333333,
                    0.333333,
                    -0.333333,
                    0.333333,
                    -0.333333,
                    0.333333,
                ],
            ]
        )
        assert_allclose(mock_mesh.face_centers, calculated_face_centers, atol=1e-6)

        """
        Testing cube mesh in obj file format.
        """
        mock_mesh = self.cube_mesh_obj_init()
        calculated_face_centers = np.array(
            [
                [
                    0.33333333,
                    -0.33333333,
                    0.33333333,
                    -0.33333333,
                    1.0,
                    1.0,
                    0.33333333,
                    -0.33333333,
                    -1.0,
                    -1.0,
                    0.33333333,
                    -0.33333333,
                ],
                [
                    -1.0,
                    -1.0,
                    1.0,
                    1.0,
                    -0.33333333,
                    0.33333333,
                    0.33333333,
                    -0.33333333,
                    -0.33333333,
                    0.33333333,
                    0.33333333,
                    -0.33333333,
                ],
                [
                    0.33333333,
                    -0.33333333,
                    0.33333333,
                    -0.33333333,
                    0.33333333,
                    -0.33333333,
                    -1.0,
                    -1.0,
                    0.33333333,
                    -0.33333333,
                    1.0,
                    1.0,
                ],
            ]
        )
        assert_allclose(mock_mesh.face_centers, calculated_face_centers, atol=1e-6)

    def test_mesh_scale(self):
        """
        This functions tests the scaling of the cube mesh.
        """
        mock_mesh_stl = self.cube_mesh_stl_init()
        mock_mesh_obj = self.cube_mesh_obj_init()
        """
        The scale of both the cubes mesh(stl & obj) is 2 in all directions because
        its a uniform cube with side 2 situated at origin.
        """
        calculated_mesh_scale = np.array([2, 2, 2])
        assert_allclose(mock_mesh_stl.scale, calculated_mesh_scale)
        assert_allclose(mock_mesh_obj.scale, calculated_mesh_scale)

    def test_mesh_center(self):
        """
        This functions tests the center of the cube mesh.
        """
        mock_mesh_stl = self.cube_mesh_stl_init()
        mock_mesh_obj = self.cube_mesh_obj_init()
        """
        Both the cubes(stl & obj) are situated at origin.
        """
        calculated_mesh_center = np.array([0, 0, 0])
        assert_allclose(mock_mesh_stl.center, calculated_mesh_center)
        assert_allclose(mock_mesh_obj.center, calculated_mesh_center)

    def test_mesh_orientation(self):
        """
        This functions tests the orientation of the cube mesh.
        """
        mock_mesh_stl = self.cube_mesh_stl_init()
        mock_mesh_obj = self.cube_mesh_obj_init()
        """
        Both the cubes(stl & obj) are situated at origin and the initial orientation is upright
        in the general 3-D cartesian plane.
        """
        calculated_mesh_orientation = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert_allclose(mock_mesh_stl.orientation, calculated_mesh_orientation)
        assert_allclose(mock_mesh_obj.orientation, calculated_mesh_orientation)
