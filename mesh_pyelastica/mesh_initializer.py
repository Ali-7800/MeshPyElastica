__doc__ = """ Mesh Initializer using Pyvista """

import pyvista as pv
import numpy as np


class Mesh:
    """
    This is the base class for mesh initializers.

    Notes
    -----
    Every new mesh initializer class must be derived from the Mesh class.

    Attributes:
    -----------

    mesh.faces:
        - Stores the coordinates of the 3 vertices of each of the n faces of the imported mesh.
        - Dimension: (3 spatial coordinates, 3 vertices, n faces)

    mesh.face_normals:
        - Stores the coordinates of the unit normal vector of each of the n faces.
        - Dimension: (3 spatial coordinates, n faces)

    mesh.face_centers:
        - Stores the coordinates of the position vector of each of the n face centers.
        - Dimension: (3 spatial coordinates, n faces)

    mesh.face_indices:
        - Stores the indices of the vertices the comprise each face
        - Dimnesion: (n faces, 3 indices in mesh.vertices)

    mesh.scale:
        - Stores the 3 dimensions of the smallest box that could fit the mesh.
        - Dimension: (3 spatial lengths)

    mesh.center:
        - Stores the coordinates of the position vector of the center of the smallest box that could fit the mesh.
        - Dimension: (3 spatial coordinates)

    mesh.orientation:
        - store the 3 orthonormal basis vectors that define the mesh orientation.
        - Dimension: (3 spatial coordinates, 3 orthonormal basis vectors)
        - Initial value: [[1,0,0],[0,1,0],[0,0,1]]

    Methods:
    --------

    mesh.mesh_update():
    Parameters: None
        - This method updates/refreshes the mesh attributes in pyelastica geometry.
        - By default this method is called at initialization and after every method that might change the mesh attributes.

    mesh.visualize():
    Parameters: None
        - This method visualizes the mesh using pyvista.

    mesh.translate():
    Parameters: {numpy.ndarray-(3 spatial coordinates)}
    ex : mesh.translate(np.array([1,1,1]))
        - This method translates the mesh by a given vector.
        - By default, the mesh's center is at the origin;
          by calling this method, the mesh's center is translated to the given vector.

    mesh.rescale():
    Parameters: {numpy.ndarray-(3 spatial constants)}
    ex : mesh.rescale(np.array([1,1,1]))
        - This method rescales the mesh by a given factor in respective axes.

    mesh.rotate():
    Parameters: {rotation_axis: unit vector[numpy.ndarray-(3 spatial coordinates)], angle: in degrees[float]}
    ex : mesh.rotate(np.array([1,0,0]), 90)
        - This method rotates the mesh by a given angle about a given axis.
    """

    def __init__(self, invert_normals=False) -> None:
        self.mesh = None  # empty mesh
        self.invert_normals = invert_normals
        self.orientation_cube = pv.Cube()

    def update(self) -> None:
        """
        This method updates/refreshes the mesh attributes in pyelastica geometry.
        This needs to be performed at the first initialization as well as
        after every method that might change the mesh attributes.
        """
        self.center = np.array(self.mesh.center)
        self.faces, self.n_faces = self.face_calculation(
            self.mesh.faces, self.mesh.points, self.mesh.n_faces
        )
        if self.invert_normals:
            self.face_normals = -self.face_normal_calculation(
                self.mesh.faces,
                self.mesh.face_normals,
                self.n_faces,
                self.mesh.n_faces,
            )
        else:
            self.face_normals = self.face_normal_calculation(
                self.mesh.faces,
                self.mesh.face_normals,
                self.n_faces,
                self.mesh.n_faces,
            )
        self.n_vertices = self.mesh.points.shape[0]
        self.vertices = self.mesh.points.T
        try:
            self.vertex_normals = self.mesh.active_normals.T
        except AttributeError:
            self.vertex_normals = self.mesh.active_normals
        self.texture_vertices = self.mesh.active_t_coords
        self.face_indices = self.face_indices_calculation(
            self.mesh.faces, self.n_faces, self.mesh.n_faces
        )
        self.face_centers = self.face_center_calculation(self.faces, self.n_faces)
        self.scale = self.scale_calculation(self.mesh.bounds)
        self.orientation = self.orientation_calculation(
            self.orientation_cube.face_normals
        )

    def face_calculation(
        self, pvfaces: np.ndarray, meshpoints: np.ndarray, n_pv_faces: int
    ) -> np.ndarray:
        """
        This function converts the faces from pyvista to pyelastica geometry

        What the function does?:
        ------------------------

        # The pyvista's 'faces' attribute returns the connectivity array of the faces of the mesh.
            ex: [3, 0, 1, 2, 4, 0, 1, 3, 4]
            The faces array is organized as:
                [n0, p0_0, p0_1, ..., p0_n, n1, p1_0, p1_1, ..., p1_n, ...]
                    ,where n0 is the number of points in face 0, and pX_Y is the Y'th point in face X.
            For more info, refer to the api reference here - https://docs.pyvista.org/version/stable/api/core/_autosummary/pyvista.PolyData.faces.html

        # The pyvista's 'points' attribute returns the individual vertices of the mesh with no connection information.
            ex: [-1.  1. -1.]
                [ 1. -1. -1.]
                [ 1.  1. -1.]

        # This function takes the 'mesh.points' and numbers them as 0, 1, 2 ..., n_faces - 1;
          then establishes connection between verticies of same cell/face through the 'mesh.faces' array
          and returns an array with dimension (3 spatial coordinates, 3 vertices, n faces), where n_faces is the number of faces in the mesh.

        Notes:
        ------

        - This function works only if each face of the mesh has equal no. of vertices i.e
          all the faces of the mesh has similar geometry.
        """
        vertex_no = 0
        n_faces = 0
        faces_temp = []
        for i in range(n_pv_faces):
            if pvfaces[vertex_no] == 3:
                vertex_no += 1
                # this current face is a triangle
                n_faces += 1
                face = []
                for j in range(3):
                    face.append(meshpoints[pvfaces[vertex_no + j]])
                vertex_no += 3
                faces_temp.append(face)
            else:
                vertex_no += 1
                # this current face has 4 vertices so we subdivide into two triangles
                n_faces += 2
                face_1 = []
                face_2 = []
                # first triangle
                face_1.append(meshpoints[pvfaces[vertex_no]])
                face_1.append(meshpoints[pvfaces[vertex_no + 1]])
                face_1.append(meshpoints[pvfaces[vertex_no + 2]])

                # second triangle
                face_2.append(meshpoints[pvfaces[vertex_no]])
                face_2.append(meshpoints[pvfaces[vertex_no + 2]])
                face_2.append(meshpoints[pvfaces[vertex_no + 3]])

                faces_temp.append(face_1)
                faces_temp.append(face_2)
                vertex_no += 4

        faces = np.zeros((3, 3, n_faces))
        for i in range(n_faces):
            for j in range(3):
                faces[..., j, i] = faces_temp[i][j]

        return faces, n_faces

    def face_indices_calculation(
        self, pvfaces: np.ndarray, n_faces: int, n_pv_faces: int
    ):
        face_indices = np.zeros((n_faces, 3), dtype=int)
        vertex_no = 0
        face_count = 0
        for i in range(n_pv_faces):
            if pvfaces[vertex_no] == 3:
                # face is a triangle
                face_indices[face_count, :] = pvfaces[
                    [vertex_no + 1, vertex_no + 2, vertex_no + 3]
                ]
                vertex_no += 4
                face_count += 1
            else:
                # face has 4 vertices
                face_indices[face_count, :] = pvfaces[
                    [vertex_no + 1, vertex_no + 2, vertex_no + 3]
                ]
                face_indices[face_count + 1, :] = pvfaces[
                    [vertex_no + 1, vertex_no + 3, vertex_no + 4]
                ]
                vertex_no += 5
                face_count += 2
        return face_indices

    def face_normal_calculation(
        self,
        pvfaces: np.ndarray,
        pyvista_face_normals: np.ndarray,
        n_faces: int,
        n_pv_faces: int,
    ) -> np.ndarray:
        """
        This function converts the face normals from pyvista to pyelastica geometry,
        in pyelastica the face are stored in the format of (n_pv_faces, 3 spatial coordinates),
        this is converted into (3 spatial coordinates, n_faces).
        """
        vertex_no = 0
        face_count = 0
        face_normals = np.zeros((3, n_faces))
        for i in range(n_pv_faces):
            if pvfaces[vertex_no] == 3:
                # face is a triangle
                vertex_no += 4
                face_normals[:, face_count] = pyvista_face_normals[i, :]
                face_count += 1
            else:
                # face has 4 vertices, both triangles share same normal
                vertex_no += 5
                face_normals[:, face_count] = pyvista_face_normals[i, :]
                face_normals[:, face_count + 1] = pyvista_face_normals[i, :]
                face_count += 2

        return face_normals

    def face_center_calculation(self, faces: np.ndarray, n_faces: int) -> np.ndarray:
        """
        This function calculates the position vector of each face of the mesh
        simply by averaging all the vertices of every face/cell.
        """
        face_centers = np.zeros((3, n_faces))

        for i in range(n_faces):
            for j in range(3):
                temp_sum = faces[j][..., i].sum()
                face_centers[j][i] = temp_sum / 3

        return face_centers

    def scale_calculation(self, bounds: np.ndarray) -> np.ndarray:
        """
        This function calculates scale of the mesh,
        for that it calculates the maximum distance between mesh's farthest verticies in each axis.
        """
        scale = np.zeros(3)
        axis = 0
        for i in range(0, 5, 2):
            scale[axis] = bounds[i + 1] - bounds[i]
            axis += 1

        return scale

    def orientation_calculation(self, cube_face_normals: np.ndarray) -> np.ndarray:
        """
        This function calculates the orientation of the mesh
        by using a dummy cube utility from pyvista.
        This dummy cube has minimal values for lengths to minimize the calculation time.

        How the orientation is calculated?:
        ------------------------------------
        The dummy cube's orthogonal face normals are extracted to keep record of the orientation of cube;
        the cube is rotated with the mesh everytime the mesh.rotate() is called, so the orientation
        of the cube is same as the mesh.
        Lastly we find the orientation of the mesh by extracting unit face normal vector for each axis.
        """
        orientation = np.zeros((3, 3))
        axis = 0
        for i in range(1, 6, 2):
            orientation[axis] = cube_face_normals[i]
            axis += 1

        return orientation

    def visualize(self) -> None:
        """
        This function visualizes the mesh using pyvista.
        """
        pyvista_plotter = pv.Plotter()
        pyvista_plotter.add_mesh(self.mesh)
        pyvista_plotter.show()

    def translate(self, vector: np.ndarray) -> None:
        """
        Parameters: {numpy.ndarray-(3 spatial coordinates)}
        ex : mesh.translate(np.array([1,1,1]))

        This method moves the mesh by a vector given by the user.
        """
        self.mesh = self.mesh.translate(vector)
        self.update()

    def rescale(self, factor: np.ndarray) -> None:
        """
        Parameters: {numpy.ndarray-(3 spatial constants)}
        ex : mesh.rescale(np.array([1,1,1]))

        This method rescales the mesh by the given factor.
        """
        self.mesh = self.mesh.scale(factor)
        self.update()

    def rotate(self, axis: np.ndarray, angle: float) -> None:
        """
        Parameters: {rotation_axis: unit vector[numpy.ndarray-(3 spatial coordinates)], angle: in degrees[float]}
        ex : mesh.rotate(np.array([1,0,0]), 90)

        This method rotates the mesh by the given angle
        on the give rotation axis.
        """
        self.mesh = self.mesh.rotate_vector(axis, angle)
        self.orientation_cube = self.orientation_cube.rotate_vector(axis, angle)
        self.update()

    def __getitem__(self, key):
        """
        Parameters: {key: index or list of indices}
        ex : mesh[[0,1]]

        This method returns a subset of the mesh that includes the given faces.
        """
        new_mesh = Mesh(self.invert_normals)
        new_mesh.mesh = self.mesh
        new_mesh.orientation_cube = self.orientation_cube
        new_mesh.update()
        new_mesh.face_indices = self.face_indices[key]
        return new_mesh


class MeshFromFile(Mesh):
    """
    This mesh initializer class uses pyvista to import mesh files in the
    STL or OBJ file formats and initializes the necessary mesh information.

    How to initialize a mesh from file?
    -------------------------

    mesh = MeshFromFile(r"<filepath>")

    Notes:
    ------

    - Please be sure to add .stl / .obj at the end of the filepath, if already present, ignore.
    """

    def __init__(self, filepath: str, invert_normals=False) -> None:
        self.mesh = pv.read(filepath)
        self.invert_normals = invert_normals
        self.orientation_cube = pv.Cube()
        self.update()


class Mesh2DFromPoints(Mesh):
    """
    This mesh initializer class uses as set of points to initialize a 2D mesh.

    How to initialize a mesh from a set of points?
    -------------------------

    mesh = MeshFromPoints(points)

    Notes:
    ------

    - points
    """

    def __init__(self, points: np.ndarray, invert_normals=False) -> None:
        cloud = pv.PolyData(points)
        self.mesh = cloud.delaunay_2d()
        self.invert_normals = invert_normals
        self.orientation_cube = pv.Cube()
        self.update()
