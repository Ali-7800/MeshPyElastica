from numba import njit
import numpy as np
from elastica.contact_utils import (
    _node_to_element_velocity,
    _elements_to_nodes_inplace,
    _node_to_element_position,
)
from elastica._linalg import (
    _batch_dot,
    _batch_norm,
)
from elastica._linalg import (
    _batch_dot,
    _batch_norm,
    _batch_product_k_ik_to_ik,
)
from mesh_pyelastica.mesh_surface_integrator import BoundaryError


def compute_grid_size(rod):
    return np.sqrt((2 * max(rod.radius)) ** 2 + (max(rod.rest_lengths)) ** 2)


def _find_faces_from_2D_grid(
    surface_grid,
    x_min,
    y_min,
    z_min,
    grid_size,
    position_collection,
    exit_boundary_condition,
):

    element_position = _node_to_element_position(position_collection)
    n_element = element_position.shape[-1]
    position_idx_array = np.empty((0))
    face_idx_array = np.empty((0))
    grid_position = np.round(
        (element_position[0:2, :] - np.array([x_min, y_min]).reshape((2, 1)))
        / grid_size
    )
    # here we take the element position subtract the grid left most lower corner position (to get distance from that point)
    # The distance divided by the grid size converts the distance to units of grid size.
    # Rounding gives us the nearest corner to that element center position
    # Since any grid square can contain at most one element any element will have to lie within the four squares around the corner we found above.

    # find face neighborhood of each element position
    for i in range(n_element):
        try:
            face_idx_element_no_duplicates = surface_grid[
                (int(grid_position[0, i]), int(grid_position[1, i]))
            ]
        except KeyError:
            face_idx_element_no_duplicates = np.empty((0))
            if (exit_boundary_condition) and (face_idx_element_no_duplicates.size == 0):
                raise BoundaryError(
                    "Rod outside surface grid boundary"
                )  # a rod element is within four grid squares with no faces

        face_idx_array = np.concatenate(
            (face_idx_array, face_idx_element_no_duplicates)
        )
        n_contacts = face_idx_element_no_duplicates.shape[0]
        position_idx_array = np.concatenate(
            (position_idx_array, i * np.ones((n_contacts,)))
        )

    position_idx_array = position_idx_array.astype(int)
    face_idx_array = face_idx_array.astype(int)
    return position_idx_array, face_idx_array, element_position


def _find_faces_from_3D_grid(
    surface_grid,
    x_min,
    y_min,
    z_min,
    grid_size,
    position_collection,
    exit_boundary_condition,
):
    """
    here we take the element position subtract the grid left most lower corner position (to get distance from that point)
    The distance divided by the grid size converts the distance to units of grid size.
    Rounding gives us the nearest corner to that element center position
    Since any grid square can contain at most one element any element will have to lie within the 8 cubes around the corner we found above.
    """
    element_position = _node_to_element_position(position_collection)
    n_element = element_position.shape[-1]
    position_idx_array = np.empty((0))
    face_idx_array = np.empty((0))
    grid_position = np.round(
        (element_position - np.array([x_min, y_min, z_min]).reshape((3, 1))) / grid_size
    )

    # find face neighborhood of each element position
    for i in range(n_element):
        try:
            face_idx_element_no_duplicates = surface_grid[
                (
                    int(grid_position[0, i]),
                    int(grid_position[1, i]),
                    int(grid_position[2, i]),
                )
            ]
        except KeyError:
            face_idx_element_no_duplicates = np.empty((0))
            if (exit_boundary_condition) and (face_idx_element_no_duplicates.size == 0):
                raise BoundaryError(
                    "Rod outside surface grid boundary"
                )  # a rod element is within eight grid cubes with no faces

        face_idx_array = np.concatenate(
            (face_idx_array, face_idx_element_no_duplicates)
        )
        n_contacts = face_idx_element_no_duplicates.shape[0]
        position_idx_array = np.concatenate(
            (position_idx_array, i * np.ones((n_contacts,)))
        )

    position_idx_array = position_idx_array.astype(int)
    face_idx_array = face_idx_array.astype(int)
    return position_idx_array, face_idx_array, element_position


@njit(cache=True)
def _batch_sphere_triangle_intersection_check(
    sphere_centers,
    sphere_radii,
    triangle_centers,
    triangle_normals,
    triangle_vertices_A,
    triangle_vertices_B,
    triangle_vertices_C,
    triangle_side_AB,
    triangle_side_AC,
    triangle_side_BC,
    surface_tol,
):
    """
    This checks intersections between a set of spheres and corresponding sets of triangles
    ----------
    sphere_centers : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    sphere_radii : numpy.ndarray
        1D (blocksize) array containing data with 'float' type.
    triangle_centers : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_normals : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_vertices_A : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_vertices_B : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_vertices_C : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_side_AB : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_side_AC : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    triangle_side_BC : numpy.ndarray
        2D (dim, blocksize) array containing data with 'float' type.
    surface_tol : float

    Returns
    -------
    no_intersection_idx : numpy.ndarray
        1D (blocksize) array containing data with 'bool' type.
    distance_from_triangle_plane : numpy.ndarray
        1D (blocksize) array containing data with 'float' type.
    Notes
    ----------
    based on Fedor's answer in https://stackoverflow.com/questions/2924795/fastest-way-to-compute-point-to-triangle-distance-in-3d
    Parameters

    """
    center_to_center_vector = sphere_centers - triangle_centers
    distance_from_triangle_plane = np.abs(
        _batch_dot(triangle_normals, center_to_center_vector)
    )
    projected_sphere_center = (
        sphere_centers - distance_from_triangle_plane * triangle_normals
    )
    triangle_intersection_radius = np.sqrt(
        np.maximum(sphere_radii**2 - distance_from_triangle_plane**2, 0)
    )  # using pythagoras, figure out the intersection radius
    closest_point_on_triangle_to_projected_point = projected_sphere_center.copy()

    projected_sphere_center_to_vertex_A = projected_sphere_center - triangle_vertices_A
    projected_sphere_center_to_vertex_B = projected_sphere_center - triangle_vertices_B
    projected_sphere_center_to_vertex_C = projected_sphere_center - triangle_vertices_C

    d1 = _batch_dot(projected_sphere_center_to_vertex_A, triangle_side_AB)
    d2 = _batch_dot(projected_sphere_center_to_vertex_A, triangle_side_AC)
    d3 = _batch_dot(projected_sphere_center_to_vertex_B, triangle_side_AB)
    d4 = _batch_dot(projected_sphere_center_to_vertex_B, triangle_side_AC)
    d5 = _batch_dot(projected_sphere_center_to_vertex_C, triangle_side_AB)
    d6 = _batch_dot(projected_sphere_center_to_vertex_C, triangle_side_AC)

    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    region_1 = np.where((d1 <= 0) * (d2 <= 0))[0]  # region 1 (closest to vertex A)
    closest_point_on_triangle_to_projected_point[:, region_1] = triangle_vertices_A[
        :, region_1
    ]
    region_2 = np.where((d3 >= 0) * (d4 <= d3))[0]  # region 2 (closest to vertex B)
    closest_point_on_triangle_to_projected_point[:, region_2] = triangle_vertices_B[
        :, region_2
    ]
    region_3 = np.where((d6 >= 0) * (d5 <= d6))[0]  # region 3 (closest to vertex C)
    closest_point_on_triangle_to_projected_point[:, region_3] = triangle_vertices_C[
        :, region_3
    ]
    region_4 = np.where((vc <= 0) * (d1 >= 0) * (d3 <= 0))[
        0
    ]  # region 4 (closest to some point on AB)
    closest_point_on_triangle_to_projected_point[:, region_4] = triangle_vertices_A[
        :, region_4
    ] + d1[region_4] * triangle_side_AB[:, region_4] / (d1[region_4] - d3[region_4])
    region_5 = np.where((vb <= 0) * (d2 >= 0) * (d6 <= 0))[
        0
    ]  # region 5 (closest to some point on AC)
    closest_point_on_triangle_to_projected_point[:, region_5] = triangle_vertices_A[
        :, region_5
    ] + d2[region_5] * triangle_side_AC[:, region_5] / (d2[region_5] - d6[region_5])
    region_6 = np.where((va <= 0) * (d4 >= d3) * (d5 >= d6))[
        0
    ]  # region 6 (closest to some point on BC)
    closest_point_on_triangle_to_projected_point[:, region_6] = triangle_vertices_B[
        :, region_6
    ] + (d4[region_6] - d3[region_6]) * triangle_side_BC[:, region_6] / (
        (d4[region_6] - d3[region_6]) + (d5[region_6] - d6[region_6])
    )
    # otherwise it is inside the triangle hence closest point will be the same as the projected position
    distance_to_closest_triangle_point = _batch_norm(
        closest_point_on_triangle_to_projected_point - projected_sphere_center
    )
    no_intersection_idx = np.where(
        (distance_to_closest_triangle_point - triangle_intersection_radius)
        > surface_tol
    )[0]
    return no_intersection_idx, distance_from_triangle_plane


@njit(cache=True)
def _batch_cylinder_triangle_intersection_check(
    cylinder_centers,
    cylinder_directors,
    cylinder_lengths,
    triangle_vertex_A,
    triangle_vertex_B,
    triangle_vertex_C,
):
    """
    To be implemented
    """


# def _find_face_neighborhood(faces_centers,position_collection,neighborhood_size):
#     """
#     Finds indices of faces with centers within a sphere of neighborhood_size around each element_position
#     Parameters
#     ----------
#     faces_centers
#     element_centers
#     center_of_mass

#     Returns
#     -------
#     neighborhood_idx

#     Notes
#     -----
#     Not benchmarked

#     """
#     element_position = _node_to_element_position(position_collection)
#     n_element = element_position.shape[-1]
#     position_idx_array = np.empty((0))
#     face_idx_array = np.empty((0))

#     # find face neighborhood of each element position
#     for i in range(n_element):
#         deltas =  faces_centers - np.array([element_position[0,i],element_position[1,i],element_position[2,i]]).reshape((3,1))
#         distances = _batch_norm(deltas[:,:])
#         face_idx_element = np.where(distances<neighborhood_size)[0]
#         face_idx_array = np.concatenate(
#             (face_idx_array, face_idx_element)
#         )
#         n_contacts = face_idx_element.shape[0]
#         position_idx_array = np.concatenate(
#             (position_idx_array, i * np.ones((n_contacts,)))
#         )

#     position_idx_array = position_idx_array.astype(int)
#     face_idx_array = face_idx_array.astype(int)
#     return position_idx_array, face_idx_array, element_position


@njit(cache=True)
def _find_face_neighborhood(faces_centers, position_collection, neighborhood_size):
    """
    Finds indices of faces with centers within a sphere of neighborhood_size around each element_position
    Parameters
    ----------
    faces_centers
    element_centers
    center_of_mass

    Returns
    -------
    neighborhood_idx

    Notes
    -----
    Not benchmarked

    """
    element_position = _node_to_element_position(position_collection)
    n_element = element_position.shape[-1]
    n_faces = faces_centers.shape[-1]
    position_idx_array = np.zeros((n_element * n_faces), dtype=np.int64)
    face_idx_array = np.zeros((n_element * n_faces), dtype=np.int64)
    # find face neighborhood of each element position
    for i in range(n_element):
        for j in range(n_faces):
            position_idx_array[i * n_faces + j] = i
            face_idx_array[i * n_faces + j] = j
    return position_idx_array, face_idx_array, element_position


@njit(cache=True)
def rod_mesh_contact(
    faces,
    face_normals,
    face_centers,
    element_position,
    element_directors,
    side_vectors,
    position_idx_array,
    face_idx_array,
    surface_tol,
    penetration_depth,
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
        # element_directors_contacts = element_directors[:, :, position_idx_array]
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
        # element_directors_contacts = element_directors
        contact_face_centers = np.zeros_like(element_position)
        normals_on_elements = np.zeros_like(element_position)
        radius_contacts = radius
        element_velocity_contacts = element_velocity
        contact_faces_vertex_A = np.zeros_like(element_position)
        contact_faces_vertex_B = np.zeros_like(element_position)
        contact_faces_vertex_C = np.zeros_like(element_position)
        contact_faces_side_AB = np.zeros_like(element_position)
        contact_faces_side_AC = np.zeros_like(element_position)
        contact_faces_side_BC = np.zeros_like(element_position)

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

    # Elastic force response due to penetration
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
    deep_penetration_idx = np.where(plane_penetration < -penetration_depth)[0]
    # check if the distance to the closest point on the triangle is smaller than the plane_intersection_radius (we can modify this later for cylinder)

    # If rod element does not have any penetration with face plane, plane cannot apply response
    # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
    plane_response_force_contacts[..., no_penetration_idx] = 0.0

    # If rod element does not intersect with face, plane cannot apply response
    # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
    plane_response_force_contacts[..., no_intersection_idx] = 0.0

    # for rigid body cases we specify a penetration depth to stop the contact from happening when it's not actually in contact
    plane_response_force_contacts[..., deep_penetration_idx] = 0.0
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
        element_position_contacts,
    )
