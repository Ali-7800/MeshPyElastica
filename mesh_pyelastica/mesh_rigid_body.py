__doc__ = """rigid body class based on mesh"""

import numpy as np
import numba
from elastica._linalg import _batch_cross, _batch_norm
from elastica.utils import MaxDimension
from elastica.rigidbody.rigid_body import RigidBodyBase


class MeshRigidBody(RigidBodyBase):
    def __init__(
        self,
        mesh,
        center_of_mass,
        mass_second_moment_of_inertia,
        density,
        volume,
    ):
        """
        Mesh rigid body initializer.

        Parameters
        ----------
        mesh
        center_of_mass
        mass_second_moment_of_inertia
        density
        volume
        """
        # rigid body does not have elements it only have one node. We are setting n_elems to
        # zero for only make code to work. _bootstrap_from_data requires n_elems to be defined
        self.n_elems = 1  # center_mass

        self.density = density
        self.volume = volume
        self.mass = np.array([self.volume * self.density])
        self.radius = 1  # for PyElastica code to work
        self.length = 1  # for PyElastica code to work
        normal = np.array([1.0, 0.0, 0.0]).reshape(3, 1)
        tangents = np.array([0.0, 0.0, 1.0]).reshape(3, 1)
        binormal = _batch_cross(tangents, normal)
        self.faces = mesh.faces.copy()
        self.n_faces = mesh.n_faces

        self.n_vertices = mesh.n_vertices
        self.face_centers = np.array(mesh.face_centers.copy())
        self.face_normals = np.array(mesh.face_normals.copy())
        self.vertices = np.array(mesh.vertices.copy())
        self.distance_to_face_centers = _batch_norm(
            self.face_centers - center_of_mass.reshape(3, 1)
        )
        self.direction_to_face_centers = (
            self.face_centers - center_of_mass.reshape(3, 1)
        ) / self.distance_to_face_centers

        self.distance_to_vertices = _batch_norm(
            self.vertices - center_of_mass.reshape(3, 1)
        )
        self.direction_to_vertices = (
            self.vertices - center_of_mass.reshape(3, 1)
        ) / self.distance_to_vertices
        self.distance_to_faces = np.zeros((MaxDimension.value(), self.n_faces))
        self.direction_to_faces = np.zeros(
            (MaxDimension.value(), MaxDimension.value(), self.n_faces)
        )
        for i in range(MaxDimension.value()):
            for k in range(self.n_faces):
                self.distance_to_faces[i, k] = np.linalg.norm(
                    self.faces[:, i, k] - center_of_mass
                )
                self.direction_to_faces[:, i, k] = (
                    self.faces[:, i, k] - center_of_mass
                ) / self.distance_to_faces[i, k]

        self.mass_second_moment_of_inertia = mass_second_moment_of_inertia.reshape(
            MaxDimension.value(), MaxDimension.value(), 1
        )

        self.inv_mass_second_moment_of_inertia = np.linalg.inv(
            mass_second_moment_of_inertia
        ).reshape(MaxDimension.value(), MaxDimension.value(), 1)

        # position is at the center
        self.position_collection = np.zeros((MaxDimension.value(), 1))
        self.position_collection[:, 0] = center_of_mass

        self.velocity_collection = np.zeros((MaxDimension.value(), 1))
        self.omega_collection = np.zeros((MaxDimension.value(), 1))
        self.acceleration_collection = 0.0 * self.velocity_collection
        self.alpha_collection = 0.0 * self.omega_collection

        self.director_collection = np.zeros(
            (MaxDimension.value(), MaxDimension.value(), 1)
        )
        self.director_collection[0, ...] = normal
        self.director_collection[1, ...] = binormal
        self.director_collection[2, ...] = tangents

        self.face_normals_lagrangian = np.zeros((MaxDimension.value(), self.n_faces))
        for i in range(3):
            for j in range(3):
                for k in range(self.n_faces):
                    self.face_normals_lagrangian[i, k] += (
                        self.director_collection[j, i, 0] * self.face_normals[j, k]
                    )

        self.side_vectors = np.zeros((3, 3, self.n_faces))  # coords,sides,faces
        self.side_vectors[:, 0, :] = self.faces[:, 1, :] - self.faces[:, 0, :]  # AB
        self.side_vectors[:, 1, :] = self.faces[:, 2, :] - self.faces[:, 0, :]  # AC
        self.side_vectors[:, 2, :] = self.faces[:, 2, :] - self.faces[:, 1, :]  # BC
        self.side_vectors_lagrangian = np.zeros((MaxDimension.value(), 3, self.n_faces))
        for side in range(3):
            for i in range(3):
                for j in range(3):
                    for k in range(self.n_faces):
                        self.side_vectors_lagrangian[i, side, k] += (
                            self.director_collection[j, i, 0]
                            * self.side_vectors[j, side, k]
                        )

        if mesh.vertex_normals is not None:
            self.has_vertex_normals = True
            self.vertex_normals = np.array(mesh.vertex_normals.copy())
            self.vertex_normals_lagrangian = np.zeros(
                (MaxDimension.value(), self.n_vertices)
            )
            for i in range(3):
                for j in range(3):
                    for k in range(self.n_vertices):
                        self.vertex_normals_lagrangian[i, k] += (
                            self.director_collection[j, i, 0]
                            * self.vertex_normals[j, k]
                        )
        else:
            self.has_vertex_normals = False

        self.external_forces = np.zeros((MaxDimension.value())).reshape(
            MaxDimension.value(), 1
        )
        self.external_torques = np.zeros((MaxDimension.value())).reshape(
            MaxDimension.value(), 1
        )

    def update_attributes(self):
        # update faces
        _update_faces(
            self.director_collection,
            self.faces,
            self.position_collection,
            self.distance_to_faces,
            self.direction_to_faces,
            self.n_faces,
        )
        _update_positions(
            self.director_collection,
            self.face_centers,
            self.position_collection,
            self.distance_to_face_centers,
            self.direction_to_face_centers,
            self.n_faces,
        )
        _update_normals(
            self.director_collection,
            self.face_normals,
            self.face_normals_lagrangian,
            self.n_faces,
        )
        # update vertices
        _update_positions(
            self.director_collection,
            self.vertices,
            self.position_collection,
            self.distance_to_vertices,
            self.direction_to_vertices,
            self.n_vertices,
        )
        if self.has_vertex_normals:
            _update_normals(
                self.director_collection,
                self.vertex_normals,
                self.vertex_normals_lagrangian,
                self.n_vertices,
            )
        # update sides
        for side in range(3):
            temp = self.side_vectors[:, side, :]
            _update_normals(
                self.director_collection,
                temp,
                self.side_vectors_lagrangian[:, side, :],
                self.n_faces,
            )
            self.side_vectors[:, side, :] = temp


@numba.njit(cache=True)
def _update_positions(
    director_collection,
    positions,
    center_of_mass,
    distance_to_positions,
    direction_to_positions,
    n_positions,
):
    positions[:] = np.zeros((3, n_positions))
    for k in range(n_positions):
        for i in range(3):
            positions[i, k] += center_of_mass[i, 0]
            for j in range(3):
                positions[i, k] += (
                    distance_to_positions[k]
                    * director_collection[i, j, 0]
                    * direction_to_positions[j, k]
                )


@numba.njit(cache=True)
def _update_faces(
    director_collection,
    faces,
    center_of_mass,
    distance_to_faces,
    direction_to_faces,
    n_faces,
):
    faces[:] = np.zeros((3, 3, n_faces))  # dim,vertices,faces
    for k in range(n_faces):
        for m in range(3):
            for i in range(3):
                faces[i, m, k] += center_of_mass[i, 0]
                for j in range(3):
                    faces[i, m, k] += (
                        distance_to_faces[m, k]
                        * director_collection[i, j, 0]
                        * direction_to_faces[j, m, k]
                    )


@numba.njit(cache=True)
def _update_normals(
    director_collection,
    normals,
    normals_lagrangian,
    n_normals,
):
    normals[:] = np.zeros((3, n_normals))
    for i in range(3):
        for j in range(3):
            for k in range(n_normals):
                normals[i, k] += director_collection[i, j, 0] * normals_lagrangian[j, k]
