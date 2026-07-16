__doc__ = """General Rigid Body class defined using Pyvista mesh or SDF. This class inherits from both Geometry and RigidBodyBase. It computes the necessary properties for rigid body dynamics based on the provided mesh or SDF. The class also includes methods to update the positions and normals of the faces and vertices based on the current state of the rigid body."""

import numpy as np
from elastica.rigidbody.rigid_body_base import RigidBodyBase
from mesh_pyelastica.geometry import Geometry
from numpy.typing import NDArray
from mesh_pyelastica.SDF import SDF
import pyvista as pv
import dill
from elastica.rigidbody.data_structures import _RigidRodSymplecticStepperMixin


class GeneralRigidBody(Geometry, RigidBodyBase, _RigidRodSymplecticStepperMixin):
    def __init__(
        self,
        position: NDArray[np.float64],
        director: NDArray[np.float64],
        density: float,
        mesh: pv.PolyData = None,
        SDF: SDF = None,
        bounds: tuple = None,
        number_of_points: tuple = None,
    ):
        if density <= 0:
            raise ValueError("Density must be positive.")
        Geometry.__init__(self, mesh=mesh, SDF=SDF)
        RigidBodyBase.__init__(
            self,
        )
        self.density = density
        self.n_elems = 1
        if self.mesh is None:
            # generate mesh using SDF
            assert (bounds is not None) and (
                number_of_points is not None
            ), "if no mesh is given, bounds and number of points must be given"
            if len(bounds) != 3 or any(len(b) != 2 for b in bounds):
                raise ValueError(
                    "Bounds must be a list of three tuples, each containing the min and max values for x, y, and z axes respectively."
                )
            if (
                bounds[0][0] >= bounds[0][1]
                or bounds[1][0] >= bounds[1][1]
                or bounds[2][0] >= bounds[2][1]
            ):
                raise ValueError(
                    "Each tuple in bounds must have the first value less than the second value, representing the min and max values for each axis."
                )
            if not all(
                isinstance(b, (int, float)) for b in bounds[0] + bounds[1] + bounds[2]
            ):
                raise ValueError(
                    "All values in bounds must be integers or floats representing the min and max values for each axis."
                )
            if not isinstance(number_of_points, tuple) or len(number_of_points) != 3:
                raise ValueError(
                    "number_of_points must be a tuple of three integers representing the number of points along each axis for mesh generation."
                )
            if not all(isinstance(n, int) and n > 1 for n in number_of_points):
                raise ValueError(
                    "Each element in number_of_points must be an integer greater than 1, representing the number of points along each axis for mesh generation."
                )
            self.number_of_points = number_of_points
            self.bounds = bounds
            self.generate_mesh_from_SDF(self.bounds, self.number_of_points)
        (
            self.volume,
            mass,
            self.center_of_mass,
            mass_second_moment_of_inertia,
        ) = self.mass_properties_from_mesh(self.mesh, self.density)
        self.mass_second_moment_of_inertia = mass_second_moment_of_inertia.reshape(
            3, 3, 1
        )
        self.inv_mass_second_moment_of_inertia = np.linalg.inv(
            mass_second_moment_of_inertia
        ).reshape(3, 3, 1)
        self.mass = np.array([mass], dtype=np.float64)
        self.director_collection = director.reshape(3, 3, 1).astype(np.float64)
        self.position_collection = position.reshape(3, 1).astype(np.float64)

        # IMPORTANT: allocate the rate_collection first, then create views into it.
        # We'll create 4 rows: velocity, omega, acceleration, alpha each of length 3*n_elems (n_elems=1)
        self.rate_collection = np.zeros((4, 3 * self.n_elems), dtype=np.float64)

        # Create views for the public attributes the rest of the code expects:
        self.velocity_collection = self.rate_collection[0].reshape(3, 1)
        self.omega_collection = self.rate_collection[1].reshape(3, 1)
        self.acceleration_collection = self.rate_collection[2].reshape(3, 1)
        self.alpha_collection = self.rate_collection[3].reshape(3, 1)

        # Symplectic mixin views used by update_dynamics
        # v_w_collection shape should be (2, 3*n_elems)
        self.v_w_collection = self.rate_collection[0:2]  # view, shape (2, 3)
        # dvdt_dwdt_collection shape should be (2, 3*n_elems)
        self.dvdt_dwdt_collection = self.rate_collection[2:4]  # view, shape (2, 3)

        self.external_forces = np.zeros((3, 1), dtype=np.float64)
        self.external_torques = np.zeros((3, 1), dtype=np.float64)

        # Initialize the mixin (creates any internal fields it needs)
        _RigidRodSymplecticStepperMixin.__init__(self)

    @staticmethod
    def mass_properties_from_mesh(mesh, density):
        mesh = mesh.triangulate()

        faces = mesh.faces.reshape(-1, 4)[:, 1:]
        pts = mesh.points

        volume = mesh.volume
        com = np.zeros(3)
        inertia = np.zeros((3, 3))

        for f in faces:

            p0, p1, p2 = pts[f]

            cross = np.cross(p1, p2)
            vol = abs(np.dot(p0, cross)) / 6.0

            centroid = (p0 + p1 + p2) / 4.0
            com += vol * centroid

        com /= volume

        # shift points to COM
        for f in faces:

            p0, p1, p2 = pts[f] - com

            cross = np.cross(p1, p2)
            vol = abs(np.dot(p0, cross)) / 6.0
            m = density * vol

            centroid = (p0 + p1 + p2) / 4.0
            x, y, z = centroid

            inertia_component = m * np.array(
                [
                    [y * y + z * z, -x * y, -x * z],
                    [-x * y, x * x + z * z, -y * z],
                    [-x * z, -y * z, x * x + y * y],
                ]
            )

            inertia += inertia_component

        mass = density * volume

        return volume, mass, com.reshape((3, 1)), inertia

    @staticmethod
    def load(file_path: str):
        with open(file_path, "rb") as file:
            loaded_object = dill.load(file)
            assert isinstance(
                loaded_object, GeneralRigidBody
            ), "Loaded file must be a saved GeneralRigidBody object"
        return loaded_object
