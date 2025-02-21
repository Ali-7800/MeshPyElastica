from elastica import NoContact
from elastica.typing import RodType, AllowedContactType
from elastica.rod import RodBase
from mesh_pyelastica.mesh_surface import MeshSurface
from numba import njit
from elastica.contact_utils import (
    _node_to_element_velocity,
    _elements_to_nodes_inplace,
)
import numpy as np
from mesh_pyelastica.mesh_surface_contact_utils import (
    _find_faces_from_2D_grid,
    _find_faces_from_3D_grid,
    _batch_sphere_triangle_intersection_check,
)
from elastica._linalg import (
    _batch_dot,
    _batch_norm,
    _batch_product_k_ik_to_ik,
)
from functools import partial


class RodMeshSurfaceContactGridMethod(NoContact):
    """
    This class is for applying contact forces between a rod and a mesh surface.

    Examples
    --------
    How to define contact between rod and mesh surface.

    >>> simulator.detect_contact_between(rod, mesh_surface).using(
    ...    RodMeshSurfaceContactGridMethod,
    ...    k=1e4,
    ...    nu=10,
    ...    grid_dimension=2,
    ...    exit_boundary_condition=True,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        grid_dimension: int,
        exit_boundary_condition: bool,
    ):
        super(RodMeshSurfaceContactGridMethod, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        grid_dimension : int
            Dimension of the mesh surface's grid.
        exit_boundary_condition : bool
            Bool to determine whether to exit the simulation if the rod leaves the grid or not.
        """
        self.k = k
        self.nu = nu
        self.grid_dimension = grid_dimension
        if grid_dimension == 2:
            self.find_faces_from_grid = partial(
                _find_faces_from_2D_grid, boundary_condition=exit_boundary_condition
            )
        elif grid_dimension == 3:
            self.find_faces_from_grid = partial(
                _find_faces_from_3D_grid, boundary_condition=exit_boundary_condition
            )
        else:
            raise (
                "Not a valid grid dimension, should either be 2 for 2D grids or 3 for 3D grids!"
            )

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: AllowedContactType,
    ) -> None:
        """
        This checks the contact order and type of a SystemType object and an AllowedContactType object.
        For the RodPlaneContact class system_one should be a rod and system_two should be a mesh surface.
        This also checks if chosen grid dimension matches the surface grid dimension.

        Parameters
        ----------
        system_one
            SystemType
        system_two
            AllowedContactType
        """
        if not issubclass(system_one.__class__, RodBase) or not issubclass(
            system_two.__class__, MeshSurface
        ):
            raise TypeError(
                "Systems provided to the contact class have incorrect order/type. \n"
                " First system is {0} and second system is {1}. \n"
                " First system should be a rod, second should be a mesh surface".format(
                    system_one.__class__, system_two.__class__
                )
            )
        if self.grid_dimension != system_two.grid_dimension:
            raise TypeError(
                "Provided grid dimension does not match surface grid dimension. \n"
                " Provided grid dimension is {0} and surface grid is {1}. \n"
                " First system should be a rod, second should be a mesh surface".format(
                    self.grid_dimension, system_two.grid_dimension
                )
            )

    def apply_contact(
        self, system_one: RodType, system_two: AllowedContactType
    ) -> None:
        """
        Apply contact forces and torques between rod object and mesh surface object.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: AllowedContactType
            mesh surface object.

        """
        (
            self.position_idx_array,
            self.face_idx_array,
            self.element_position,
        ) = self.find_faces_from_grid(
            surface_grid=system_two.surface_grid,
            x_min=system_two.x_min,
            y_min=system_two.y_min,
            z_min=system_two.z_min,
            grid_size=system_two.grid_size,
            position_collection=system_one.position_collection,
        )

        return apply_contact_numba(
            system_two.faces,
            system_two.faces_normals,
            system_two.faces_centers,
            self.element_position,
            system_two.side_vectors,
            self.position_idx_array,
            self.face_idx_array,
            system_two.surface_tol,
            self.k,
            self.nu,
            system_one.radius,
            system_one.mass,
            system_one.velocity_collection,
            system_one.external_forces,
        )


@njit(cache=True)
def apply_contact_numba(
    faces,
    face_normals,
    face_centers,
    element_position,
    side_vectors,
    position_idx_array,
    face_idx_array,
    surface_tol,
    k,
    nu,
    radius,
    mass,
    velocity_collection,
    external_forces,
):
    """
    This function computes the plane force response on the element, in the
    case of contact. Contact model given in Eqn 4.8 Gazzola et. al. RSoS 2018 paper
    is used.

    Parameters
    ----------
    system

    Returns
    -------
    magnitude of the plane response
    """

    # Damping force response due to velocity towards the plane
    element_velocity = _node_to_element_velocity(
        mass=mass, node_velocity_collection=velocity_collection
    )

    if len(face_idx_array) > 0:
        element_position_contacts = element_position[:, position_idx_array]
        contact_face_centers = face_centers[:, face_idx_array]
        normals_on_elements = face_normals[:, face_idx_array]
        radius_contacts = radius[position_idx_array]
        element_velocity_contacts = element_velocity[:, position_idx_array]
        contact_faces = faces[:, :, face_idx_array]
        contact_faces_vertex_A = contact_faces[:, 0, :]
        contact_faces_vertex_B = contact_faces[:, 1, :]
        contact_faces_vertex_C = contact_faces[:, 2, :]
        contact_faces_side_vectors = side_vectors[:, :, face_idx_array]
        contact_faces_side_AB = contact_faces_side_vectors[:, 0, :]
        contact_faces_side_AC = contact_faces_side_vectors[:, 1, :]
        contact_faces_side_BC = contact_faces_side_vectors[:, 2, :]
    else:
        element_position_contacts = element_position
        contact_face_centers = np.zeros_like(element_position)
        normals_on_elements = np.zeros_like(element_position)
        radius_contacts = radius
        element_velocity_contacts = element_velocity
        contact_faces = np.zeros_like(element_position)
        contact_faces_side_vectors = np.zeros_like(element_position)

    # Elastic force response due to penetration
    # intersection check
    # TODO replace sphere-triangle intersection with cylinder-triangle intersection
    (
        no_intersection_idx,
        distance_from_face_plane,
    ) = _batch_sphere_triangle_intersection_check(
        sphere_centers=element_position_contacts,
        sphere_radii=radius_contacts,
        triangle_centers=contact_face_centers,
        triangle_normals=normals_on_elements,
        triangle_vertices_A=contact_faces_vertex_A,
        triangle_vertices_B=contact_faces_vertex_B,
        triangle_vertices_C=contact_faces_vertex_C,
        triangle_side_AB=contact_faces_side_AB,
        triangle_side_AC=contact_faces_side_AC,
        triangle_side_BC=contact_faces_side_BC,
        surface_tol=surface_tol,
    )

    plane_penetration = np.minimum(distance_from_face_plane - radius_contacts, 0.0)
    elastic_force = -k * _batch_product_k_ik_to_ik(
        plane_penetration, normals_on_elements
    )

    normal_component_of_element_velocity = _batch_dot(
        normals_on_elements, element_velocity_contacts
    )
    damping_force = -nu * _batch_product_k_ik_to_ik(
        normal_component_of_element_velocity, normals_on_elements
    )

    # Compute total plane response force
    plane_response_force_contacts = elastic_force + damping_force

    # Check if the rod elements are in contact with plane.
    no_penetration_idx = np.where(
        (distance_from_face_plane - radius_contacts) > surface_tol
    )[0]
    # check if the distance to the closest point on the triangle is smaller than the plane_intersection_radius (we can modify this later for cylinder)

    # If rod element does not have any penetration with face plane, plane cannot apply response
    # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
    plane_response_force_contacts[..., no_penetration_idx] = 0.0

    # If rod element does not intersect with face, plane cannot apply response
    # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
    plane_response_force_contacts[..., no_intersection_idx] = 0.0

    plane_response_forces = np.zeros_like(external_forces)
    for i in range(len(position_idx_array)):
        plane_response_forces[
            :, position_idx_array[i]
        ] += plane_response_force_contacts[:, i]

    # Update the external forces
    _elements_to_nodes_inplace(plane_response_forces, external_forces)

    return (
        _batch_norm(plane_response_force_contacts),
        no_penetration_idx,
        no_intersection_idx,
        normals_on_elements,
    )
