from numba import njit
import numpy as np
from elastica.contact_utils import (
    _node_to_element_position,
)
from elastica._linalg import (
    _batch_dot,
    _batch_norm,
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
    distance_from_triangle_plane = _batch_dot(triangle_normals, center_to_center_vector)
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
    surface_tolerance,
    scales
    ):

    '''
    This check intersections of corresponding triangles and cylinders.
    ----------
    cylinder_centers : numpy.ndarray
    2D (dim, blocksize) array containing data with 'float' type.
    cylinder_directors : numpy.ndarray
    3D (dim, dim, blocksize) array containing data with 'float' type.
    cylinder_lengths : numpy.ndarray
    1D (blocksize) array containing data with 'float' type.
    triangle_vertex_A : numpy.ndarray
    2D (dim, blocksize) array containing data with 'float' type.
    triangle_vertex_B : numpy.ndarray
    2D (dim, blocksize) array containing data with 'float' type.
    triangle_vertex_C : numpy.ndarray
    2D (dim, blocksize) array containing data with 'float' type.
    surface_tolerance : float
    scales : integer
    
    Returns
    -------
    no_intersection_idx : numpy.ndarray
        1D (blocksize) array containing data with 'bool' type.
    center_distance_from_triangle : numpy.ndarray
        1D (blocksize) array containing data with 'float' type.
    '''

    batchsize = cylinder_centers.shape[1]

    center_distance_from_triangle = np.ones((batchsize))*1e6

    transposed_cylinder_directors = np.transpose(cylinder_directors, (1, 0, 2))

    cyl_triangle = np.empty((3,3,batchsize)) #converting to cyl frame (component, triangle point, batch iterator)
    
    cyl_triangle[:,0,:] = _batch_matvec(transposed_cylinder_directors, triangle_vertex_A - cylinder_centers)
    cyl_triangle[:,1,:] = _batch_matvec(transposed_cylinder_directors, triangle_vertex_B - cylinder_centers)
    cyl_triangle[:,2,:] = _batch_matvec(transposed_cylinder_directors, triangle_vertex_C - cylinder_centers)

    cyl_triangle_center = np.zeros((3,batchsize))
    for i in range(batchsize):
        cyl_triangle_center[:,i] = (cyl_triangle[:,0,i]+cyl_triangle[:,1,i]+cyl_triangle[:,2,i]) / 3

    cyl_triangle_scale = np.zeros((scales,3,3,batchsize)) #scale, component, point, batch iterator
    for i in range(scales):
        for letter in range(3):
            for axis in range(3):
                cyl_triangle_scale[i,axis,letter,:] = cyl_triangle_center[axis,:] + (cyl_triangle[axis,letter,:]-cyl_triangle_center[axis,:]) * (i+1)/scales
    for i in range(batchsize):
        min_distance = 1e6  # some large number
        for scale in range(scales):
            L = cylinder_lengths[i]
            triangle_points = cyl_triangle_scale[scale,:,:,i]

            z_min = -L / 2
            z_max = L / 2

            for k, j in zip([0, 1, 2], [1, 2, 0]):
                q = triangle_points[:, k]
                p = triangle_points[:, j]

                # Ensure q[2] <= p[2]
                if q[2] > p[2]:
                    q, p = p, q

                dz = p[2] - q[2]

                if q[2] < z_max and p[2] > z_min:
                    max_height = min(p[2], z_max)
                    min_height = max(q[2], z_min)
                    max_time = (max_height - q[2]) / dz
                    min_time = (min_height - q[2]) / dz

                    # Vector from q to p in xy
                    dx = p[0] - q[0]
                    dy = p[1] - q[1]
                    dxy2 = dx**2 + dy**2
                    if dxy2 < 1e-12:
                        t_closest = 0.0
                    else:
                        t_closest = -(q[0]*dx + q[1]*dy) / dxy2

                    t_closest = min(max_time, max(min_time, t_closest))

                    # Interpolated point on edge
                    interp_x = q[0] + t_closest * dx
                    interp_y = q[1] + t_closest * dy

                    dist = sqrt(interp_x**2 + interp_y**2)
                    min_distance = min(min_distance, dist)

        center_distance_from_triangle[i] = min(min_distance, center_distance_from_triangle[i])

    no_intersection_idx = list(np.where((center_distance_from_triangle - cylinder_lengths > surface_tolerance))[0])

    return no_intersection_idx, center_distance_from_triangle
