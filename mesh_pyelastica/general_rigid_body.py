__doc__ = """General Rigid Body class defined using Pyvista mesh or SDF. This class inherits from both Geometry and RigidBodyBase. It computes the necessary properties for rigid body dynamics based on the provided mesh or SDF. The class also includes methods to update the positions and normals of the faces and vertices based on the current state of the rigid body."""

import warnings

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
        """
        This function computes the volume, mass, center of mass and mass second moment
        of inertia (about the center of mass) of a solid of uniform density, given its
        surface mesh. They are exact for the mesh, which has to be closed.

        The solid is the sum of the tetrahedra between the origin and each face. The
        volume of a tetrahedron is negative if the origin is on the outside of its face,
        so that the parts of a concave solid that are counted twice cancel out.
        """
        # All faces have to point outward for the signs to be right
        mesh = (
            mesh.triangulate()
            .clean(lines_to_points=False, polys_to_lines=False)
            .compute_normals(
                cell_normals=True,
                point_normals=False,
                split_vertices=False,
                consistent_normals=True,
                auto_orient_normals=True,
            )
        )
        # (n_faces, 3 vertices, 3 coordinates)
        triangles = mesh.points[mesh.regular_faces].astype(np.float64)
        # Start from the middle of the mesh, to keep accuracy if it is far from the origin
        middle = triangles.mean(axis=(0, 1))
        triangles -= middle

        area_vectors = 0.5 * np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        total_area = np.linalg.norm(area_vectors, axis=1).sum()
        # The area vectors of a closed surface add up to zero
        if np.linalg.norm(area_vectors.sum(axis=0)) > 1e-3 * total_area:
            warnings.warn(
                "The mesh is not closed, so its mass, center of mass and moment of "
                "inertia are not reliable.",
                stacklevel=2,
            )

        tetrahedra_volumes = (
            np.einsum(
                "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])
            )
            / 6.0
        )
        volume = tetrahedra_volumes.sum()
        if not volume > 1e-12 * total_area**1.5:
            raise ValueError("A rigid body needs a mesh that encloses a volume.")
        com = tetrahedra_volumes @ triangles.sum(axis=1) / (4.0 * volume)

        # Second moment of volume about the center of mass, which for a tetrahedron with
        # one vertex there is V / 20 * (sum of x_i x_i^T + (sum of x_i) (sum of x_i)^T)
        triangles -= com
        tetrahedra_volumes = (
            np.einsum(
                "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])
            )
            / 6.0
        )
        vertex_sums = triangles.sum(axis=1)
        second_moment = (
            np.einsum("i,ijk,ijl->kl", tetrahedra_volumes, triangles, triangles)
            + np.einsum("i,ik,il->kl", tetrahedra_volumes, vertex_sums, vertex_sums)
        ) / 20.0
        inertia = density * (np.trace(second_moment) * np.eye(3) - second_moment)

        com += middle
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
