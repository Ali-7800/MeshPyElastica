__doc__ = """ Scene object wrappers class for rendering simuations """

import numpy as np
from svt import SphereSweep, Sphere, Cylinder, Mesh
from scipy import interpolate
from mesh_pyelastica.geometry import Geometry


class SceneRod(SphereSweep):
    """
    Wrapper class for rendering a time-varying Cosserat rod.

    This class converts rod post-processing data into time-interpolated
    position and radius callables that can be rendered as a sphere sweep.

    Parameters
    ----------
    name : str
        Name assigned to the rendered object.
    post_processing_dict : dict
        Dictionary containing the recorded rod data. The following keys
        are required:

        - ``"time"`` : array_like, shape (T,)
            Simulation time values.
        - ``"position"`` : array_like, shape (T, 3, N+1)
            Rod node positions.
        - ``"radius"`` : array_like, shape (T, N)
            Element radii.

    Notes
    -----
    The input radii are defined per rod element, while the sphere sweep
    requires node radii. Interior node radii are computed as the average
    of the neighboring element radii, with the end nodes inheriting the
    end element radii.
    """

    def __init__(self, name: str, post_processing_dict: dict):
        if not isinstance(post_processing_dict, dict):
            raise TypeError("post_processing_dict must be a dictionary")
        if "time" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'time'")
        if "position" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'position'")
        if "radius" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'radius'")

        times = np.array(post_processing_dict["time"])  # shape: (T,)
        rod_position = np.array(post_processing_dict["position"])  # shape: (T, 3, N+1)
        rod_radius = np.array(post_processing_dict["radius"])  # shape: (T, N)

        T, N = rod_radius.shape

        rod_radius_nodes = np.empty((T, N + 1), dtype=rod_radius.dtype)
        rod_radius_nodes[:, 0] = rod_radius[:, 0]
        rod_radius_nodes[:, -1] = rod_radius[:, -1]
        rod_radius_nodes[:, 1:-1] = 0.5 * (rod_radius[:, :-1] + rod_radius[:, 1:])

        rod_position_callable = interpolate.interp1d(times, rod_position, axis=0)
        rod_radius_callable = interpolate.interp1d(times, rod_radius_nodes, axis=0)

        super().__init__(name, rod_position_callable, rod_radius_callable)


class SceneSphere(Sphere):
    """
    Wrapper class for rendering a time-varying sphere.

    Parameters
    ----------
    name : str
        Name assigned to the rendered object.
    post_processing_dict : dict
        Dictionary containing the recorded sphere data. The following keys
        are required:

        - ``"time"`` : array_like, shape (T,)
            Simulation time values.
        - ``"position"`` : array_like, shape (T, 3, 1)
            Sphere center positions.
        - ``"radius"`` : array_like, shape (T,)
            Sphere radius over time.
    """

    def __init__(self, name: str, post_processing_dict: dict):
        if not isinstance(post_processing_dict, dict):
            raise TypeError("post_processing_dict must be a dictionary")
        if "time" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'time'")
        if "position" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'position'")
        if "radius" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'radius'")

        times = np.array(post_processing_dict["time"])  # shape: (T,)
        position = np.array(post_processing_dict["position"])  # shape: (T, 3, 1)
        radius = np.array(post_processing_dict["radius"])  # shape: (T,)

        position_callable = interpolate.interp1d(times, position, axis=0)
        radius_callable = lambda t: np.float64(
            interpolate.interp1d(times, radius, axis=0)(t)
        )
        super().__init__(name, position_callable, radius_callable)


class SceneCylinder(Cylinder):
    """
    Wrapper class for rendering a time-varying cylinder.

    Parameters
    ----------
    name : str
        Name assigned to the rendered object.
    post_processing_dict : dict
        Dictionary containing the recorded cylinder data. The following keys
        are required:

        - ``"time"`` : array_like, shape (T,)
            Simulation time values.
        - ``"position"`` : array_like, shape (T, 3, 2)
            End-point positions of the cylinder.
        - ``"radius"`` : array_like, shape (T,)
            Cylinder radius over time.
    """

    def __init__(self, name: str, post_processing_dict: dict):
        if not isinstance(post_processing_dict, dict):
            raise TypeError("post_processing_dict must be a dictionary")
        if "time" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'time'")
        if "position" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'position'")
        if "radius" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'radius'")

        times = np.array(post_processing_dict["time"])  # shape: (T,)
        position = np.array(post_processing_dict["position"])  # shape: (T, 3, 2)
        radius = np.array(post_processing_dict["radius"])  # shape: (T,)

        position_1_callable = interpolate.interp1d(times, position[..., 0], axis=0)
        position_2_callable = interpolate.interp1d(times, position[..., 1], axis=0)
        radius_callable = lambda t: np.float64(
            interpolate.interp1d(times, radius, axis=0)(t)
        )

        super().__init__(
            name,
            position_1_callable,
            position_2_callable,
            radius_callable,
        )


class SceneStaticMesh(Mesh):
    """
    Wrapper class for rendering a static triangular mesh.

    Parameters
    ----------
    name : str
        Name assigned to the rendered object.
    mesh : Geometry
        Geometry object containing the mesh vertices, faces, normals,
        and texture coordinates.
    """

    def __init__(self, name: str, mesh: Geometry):
        if not isinstance(mesh, Geometry):
            raise TypeError("mesh must be derived from the Geometry class")

        super().__init__(name, mesh.vertices, mesh.face_indices)

        self.vertex_normals = mesh.vertex_normals
        self.uv_vectors = mesh.texture_vertices


class SceneDynamicMesh(Mesh):
    """
    Wrapper class for rendering a deformable triangular mesh.

    The mesh topology remains fixed while the vertex positions are
    interpolated over time.

    Parameters
    ----------
    name : str
        Name assigned to the rendered object.
    mesh : Geometry
        Geometry object defining the mesh connectivity, normals, and
        texture coordinates.
    post_processing_dict : dict
        Dictionary containing the recorded mesh motion. The following
        keys are required:

        - ``"time"`` : array_like, shape (T,)
            Simulation time values.
        - ``"vertices"`` : array_like
            Vertex positions for each recorded time step.
    """

    def __init__(
        self,
        name: str,
        mesh: Geometry,
        post_processing_dict: dict,
    ):
        if not isinstance(mesh, Geometry):
            raise TypeError("mesh must be derived from the Geometry class")
        if not isinstance(post_processing_dict, dict):
            raise TypeError("post_processing_dict must be a dictionary")
        if "time" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'time'")
        if "vertices" not in post_processing_dict.keys():
            raise ValueError("post_processing_dict must contain the key 'vertices'")

        times = np.array(post_processing_dict["time"])  # shape: (T,)
        mesh_vertices = np.array(post_processing_dict["vertices"])

        mesh_vertices_callable = interpolate.interp1d(
            times,
            mesh_vertices,
            axis=0,
        )

        super().__init__(name, mesh_vertices_callable, mesh.face_indices)

        self.vertex_normals = mesh.vertex_normals
        self.uv_vectors = mesh.texture_vertices
