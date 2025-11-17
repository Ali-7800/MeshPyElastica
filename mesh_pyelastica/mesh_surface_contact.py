from elastica.contact_forces import NoContact, common_check_systems_validity
from elastica.typing import RodType, SurfaceType
from mesh_pyelastica.mesh_surface import MeshSurface
from numba import njit
from elastica.contact_utils import (
    _node_to_element_velocity,
    _elements_to_nodes_inplace,
    _find_slipping_elements,
)
import numpy as np
from mesh_pyelastica.mesh_contact_utils import (
    _find_faces_from_2D_grid,
    _find_faces_from_3D_grid,
    rod_mesh_contact,
)
from elastica._linalg import (
    _batch_dot,
    _batch_norm,
    _batch_product_k_ik_to_ik,
    _batch_cross,
    _batch_matvec,
    _batch_matrix_transpose,
)
from functools import partial
from typing import TypeVar, Generic, Type
from numpy.typing import NDArray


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
        surface_tol=1e-4,
        penetration_depth=np.inf,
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
        self.surface_tol = surface_tol
        self.penetration_depth = penetration_depth
        if grid_dimension == 2:
            self.find_faces_from_grid = partial(
                _find_faces_from_2D_grid,
                exit_boundary_condition=exit_boundary_condition,
            )
        elif grid_dimension == 3:
            self.find_faces_from_grid = partial(
                _find_faces_from_3D_grid,
                exit_boundary_condition=exit_boundary_condition,
            )
        else:
            raise (
                "Not a valid grid dimension, should either be 2 for 2D grids or 3 for 3D grids!"
            )

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshSurface]

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: SurfaceType,
    ) -> None:
        """
        This checks the contact order and type of a SystemType object and a SurfaceType object.
        For the RodPlaneContact class system_one should be a rod and system_two should be a mesh surface.
        This also checks if chosen grid dimension matches the surface grid dimension.

        Parameters
        ----------
        system_one
            SystemType
        system_two
            SurfaceType
        """
        common_check_systems_validity(system_one, self._allowed_system_one)
        common_check_systems_validity(system_two, self._allowed_system_two)

        if self.grid_dimension != system_two.grid_dimension:
            raise TypeError(
                "Provided grid dimension does not match surface grid dimension. \n"
                " Provided grid dimension is {0} and surface grid is {1}. \n"
                " First system should be a rod, second should be a mesh surface".format(
                    self.grid_dimension, system_two.grid_dimension
                )
            )

    def apply_contact(
        self,
        system_one: RodType,
        system_two: SurfaceType,
        time: np.float64 = np.float64(0.0),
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

        return rod_mesh_contact(
            system_two.faces,
            system_two.face_normals,
            system_two.face_centers,
            self.element_position,
            system_one.director_collection,
            system_two.side_vectors,
            self.position_idx_array,
            self.face_idx_array,
            self.surface_tol,
            self.penetration_depth,
            self.k,
            self.nu,
            system_one.radius,
            system_one.mass,
            system_one.velocity_collection,
            system_one.external_forces,
        )


class RodMeshSurfaceContactGridMethodWithAnisotropicFriction(
    RodMeshSurfaceContactGridMethod
):
    """
    This class is for applying contact forces between a rod and a mesh surface
    with anisotropic friction.

    Examples
    --------
    How to define contact between rod and mesh surface.

    >>> simulator.detect_contact_between(rod, mesh_surface).using(
    ...    RodMeshSurfaceContactGridMethod,
    ...    k=1e4,
    ...    nu=10,
    ...    grid_dimension=2,
    ...    exit_boundary_condition=True,
    ...    static_mu_array=np.array([0, 0, 0]),
    ...    kinetic_mu_array=np.array([1, 1.5, 2]),
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        slip_velocity_tol: float,
        gamma: float,
        grid_dimension: int,
        exit_boundary_condition: bool,
        static_mu_array: np.ndarray,
        kinetic_mu_array: np.ndarray,
        penetration_depth=np.inf,
    ):
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        slip_velocity_tol: float
            Velocity tolerance to determine if the element is slipping or not.
        gamma: float
            Viscous damping coefficient.
        grid_dimension : int
            Dimension of the mesh surface's grid.
        exit_boundary_condition : bool
            Bool to determine whether to exit the simulation if the rod leaves the grid or not.
        static_mu_array: numpy.ndarray
            1D (3,) array containing data with 'float' type.
            [forward, backward, sideways] static friction coefficients.
        kinetic_mu_array: numpy.ndarray
            1D (3,) array containing data with 'float' type.
            [forward, backward, sideways] kinetic friction coefficients.
        """
        RodMeshSurfaceContactGridMethod.__init__(
            self, k, nu, grid_dimension, exit_boundary_condition
        )
        self.slip_velocity_tol = slip_velocity_tol
        self.penetration_depth = penetration_depth
        self.gamma = gamma
        (
            self.static_mu_forward,
            self.static_mu_backward,
            self.static_mu_sideways,
        ) = static_mu_array
        (
            self.kinetic_mu_forward,
            self.kinetic_mu_backward,
            self.kinetic_mu_sideways,
        ) = kinetic_mu_array

    def apply_contact(
        self,
        system_one: RodType,
        system_two: SurfaceType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between rod object and mesh surface object.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: SurfaceType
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

        anisotropic_friction(
            system_two.faces,
            system_two.face_centers,
            system_two.face_normals,
            self.element_position,
            system_two.side_vectors,
            self.position_idx_array,
            self.face_idx_array,
            self.surface_tol,
            self.penetration_depth,
            self.slip_velocity_tol,
            self.k,
            self.nu,
            self.kinetic_mu_forward,
            self.kinetic_mu_backward,
            self.kinetic_mu_sideways,
            self.gamma,
            self.static_mu_forward,
            self.static_mu_backward,
            self.static_mu_sideways,
            system_one.radius,
            system_one.mass,
            system_one.tangents,
            system_one.director_collection,
            system_one.velocity_collection,
            system_one.omega_collection,
            system_one.internal_forces,
            system_one.external_forces,
            system_one.internal_torques,
            system_one.external_torques,
        )


@njit(cache=True)
def anisotropic_friction(
    faces,
    face_centers,
    face_normals,
    element_position,
    side_vectors,
    position_idx_array,
    face_idx_array,
    surface_tol,
    penetration_depth,
    slip_velocity_tol,
    k,
    nu,
    kinetic_mu_forward,
    kinetic_mu_backward,
    kinetic_mu_sideways,
    gamma,
    static_mu_forward,
    static_mu_backward,
    static_mu_sideways,
    radius,
    mass,
    tangents,
    director_collection,
    velocity_collection,
    omega_collection,
    internal_forces,
    external_forces,
    internal_torques,
    external_torques,
):

    (
        plane_response_force_mag,
        no_penetration_idx,
        no_intersection_idx,
        normals_on_elements,
        element_position_contacts,
    ) = rod_mesh_contact(
        faces,
        face_normals,
        face_centers,
        element_position,
        director_collection,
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
    )
    # First compute component of rod tangent in plane. Because friction forces acts in plane not out of plane. Thus
    # axial direction has to be in plane, it cannot be out of plane. We are projecting rod element tangent vector in
    # to the plane. So friction forces can only be in plane forces and not out of plane.

    element_velocity = _node_to_element_velocity(
        mass=mass, node_velocity_collection=velocity_collection
    )

    if len(position_idx_array) > 0:
        tangents_contacts = tangents[:, position_idx_array]
        element_velocity_contacts = element_velocity[:, position_idx_array]
        radius_contacts = radius[position_idx_array]
        omega_collection_contacts = omega_collection[:, position_idx_array]
        director_collection_contacts = director_collection[:, :, position_idx_array]
        kinetic_mu_sideways_array = kinetic_mu_sideways * np.ones_like(
            position_idx_array
        )
    else:
        tangents_contacts = tangents
        element_velocity_contacts = element_velocity
        radius_contacts = radius
        omega_collection_contacts = omega_collection
        director_collection_contacts = director_collection
        kinetic_mu_sideways_array = kinetic_mu_sideways * np.ones_like(radius)

    tangent_along_normal_direction = _batch_dot(normals_on_elements, tangents_contacts)
    tangent_perpendicular_to_normal_direction = (
        tangents_contacts
        - _batch_product_k_ik_to_ik(tangent_along_normal_direction, normals_on_elements)
    )

    tangent_perpendicular_to_normal_direction_mag = _batch_norm(
        tangent_perpendicular_to_normal_direction
    )

    # Normalize tangent_perpendicular_to_normal_direction. This is axial direction for plane. Here we are adding
    # small tolerance (1e-10) for normalization, in order to prevent division by 0.
    axial_direction = _batch_product_k_ik_to_ik(
        1 / (tangent_perpendicular_to_normal_direction_mag + 1e-14),
        tangent_perpendicular_to_normal_direction,
    )

    # first apply axial kinetic friction
    velocity_mag_along_axial_direction = _batch_dot(
        element_velocity_contacts, axial_direction
    )
    velocity_along_axial_direction = _batch_product_k_ik_to_ik(
        velocity_mag_along_axial_direction, axial_direction
    )

    # Friction forces depends on the direction of velocity, in other words sign
    # of the velocity vector.
    velocity_sign_along_axial_direction = np.sign(velocity_mag_along_axial_direction)
    # Check top for sign convention
    kinetic_mu = 0.5 * (
        kinetic_mu_forward * (1 + velocity_sign_along_axial_direction)
        + kinetic_mu_backward * (1 - velocity_sign_along_axial_direction)
    )
    # Call slip function to check if elements slipping or not
    slip_function_along_axial_direction = _find_slipping_elements(
        velocity_along_axial_direction, slip_velocity_tol
    )

    # Now rolling kinetic friction
    rolling_direction = _batch_cross(axial_direction, normals_on_elements)
    torque_arm = -_batch_product_k_ik_to_ik(radius_contacts, normals_on_elements)
    velocity_along_rolling_direction = _batch_dot(
        element_velocity_contacts, rolling_direction
    )
    velocity_sign_along_rolling_direction = np.sign(velocity_along_rolling_direction)

    directors_transpose_contacts = _batch_matrix_transpose(director_collection_contacts)
    # directors_transpose = _batch_matrix_transpose(director_collection)

    # w_rot = Q.T @ omega @ Q @ r
    rotation_velocity = _batch_matvec(
        directors_transpose_contacts,
        _batch_cross(
            omega_collection_contacts,
            _batch_matvec(director_collection_contacts, torque_arm),
        ),
    )
    rotation_velocity_along_rolling_direction = _batch_dot(
        rotation_velocity, rolling_direction
    )
    slip_velocity_mag_along_rolling_direction = (
        velocity_along_rolling_direction + rotation_velocity_along_rolling_direction
    )
    slip_velocity_along_rolling_direction = _batch_product_k_ik_to_ik(
        slip_velocity_mag_along_rolling_direction, rolling_direction
    )
    slip_function_along_rolling_direction = _find_slipping_elements(
        slip_velocity_along_rolling_direction, slip_velocity_tol
    )
    # Compute unitized total slip velocity vector. We will use this to distribute the weight of the rod in axial
    # and rolling directions.
    unitized_total_velocity = (
        slip_velocity_along_rolling_direction + velocity_along_axial_direction
    )
    unitized_total_velocity /= _batch_norm(unitized_total_velocity + 1e-14)
    # Apply kinetic friction in axial direction.
    kinetic_friction_force_along_axial_direction_contacts = -(
        (1.0 - slip_function_along_axial_direction)
        * kinetic_mu
        * plane_response_force_mag
        * _batch_dot(unitized_total_velocity, axial_direction)
        * axial_direction
    )
    # If rod element does not have any contact with plane, plane cannot apply friction
    # force on the element. Thus lets set kinetic friction force to 0.0 for the no contact points.
    kinetic_friction_force_along_axial_direction_contacts[..., no_penetration_idx] = 0.0
    kinetic_friction_force_along_axial_direction_contacts[
        ..., no_intersection_idx
    ] = 0.0

    # Apply kinetic friction in rolling direction.
    kinetic_friction_force_along_rolling_direction_contacts = -(
        (1.0 - slip_function_along_rolling_direction)
        * kinetic_mu_sideways_array
        * plane_response_force_mag
        * _batch_dot(unitized_total_velocity, rolling_direction)
        * rolling_direction
    )
    # If rod element does not have any contact with plane, plane cannot apply friction
    # force on the element. Thus lets set kinetic friction force to 0.0 for the no contact points.
    kinetic_friction_force_along_rolling_direction_contacts[
        ..., no_penetration_idx
    ] = 0.0
    kinetic_friction_force_along_rolling_direction_contacts[
        ..., no_intersection_idx
    ] = 0.0

    # torque = Q @ r @ Fr
    kinetic_rolling_torque_contacts = _batch_matvec(
        director_collection_contacts,
        _batch_cross(
            torque_arm, kinetic_friction_force_along_rolling_direction_contacts
        ),
    )

    # now axial static friction

    # check top for sign convention
    static_mu = 0.5 * (
        static_mu_forward * (1 + velocity_sign_along_axial_direction)
        + static_mu_backward * (1 - velocity_sign_along_axial_direction)
    )
    max_friction_force = (
        slip_function_along_axial_direction * static_mu * plane_response_force_mag
    )
    # friction = min(mu N, gamma v)
    static_friction_force_along_axial_direction_contacts = -(
        np.minimum(np.fabs(gamma * velocity_along_axial_direction), max_friction_force)
        * velocity_sign_along_axial_direction
        * axial_direction
    )
    # If rod element does not have any contact with plane, plane cannot apply friction
    # force on the element. Thus lets set static friction force to 0.0 for the no contact points.
    static_friction_force_along_axial_direction_contacts[..., no_penetration_idx] = 0.0
    kinetic_friction_force_along_rolling_direction_contacts[
        ..., no_intersection_idx
    ] = 0.0

    # now rolling static friction
    # there is some normal, tangent and rolling directions inconsitency from Elastica
    # total_torques = _batch_matvec(directors_transpose, (internal_torques + external_torques))[:,position_idx_array]

    # Elastica has opposite defs of tangents in interaction.h and rod.cpp
    # total_torques_along_axial_direction = _batch_dot(total_torques, axial_direction)

    # noslip_force = -(
    #     (
    #         radius[position_idx_array] * force_component_along_rolling_direction
    #         - 2.0 * total_torques_along_axial_direction
    #     )
    #     / 3.0
    #     / radius[position_idx_array]
    # )

    max_friction_force = (
        slip_function_along_rolling_direction
        * static_mu_sideways
        * plane_response_force_mag
    )
    # noslip_force_sign = np.sign(noslip_force)

    static_friction_force_along_rolling_direction_contacts = (
        np.minimum(
            np.fabs(gamma * velocity_along_rolling_direction), max_friction_force
        )
        * velocity_sign_along_rolling_direction
        * rolling_direction
    )
    # If rod element does not have any contact with plane, plane cannot apply friction
    # force on the element. Thus lets set plane static friction force to 0.0 for the no contact points.
    static_friction_force_along_rolling_direction_contacts[
        ..., no_penetration_idx
    ] = 0.0

    static_rolling_torque_contacts = _batch_matvec(
        director_collection_contacts,
        _batch_cross(
            torque_arm, static_friction_force_along_rolling_direction_contacts
        ),
    )

    # add up contribution from all contacts

    kinetic_friction_force_along_axial_direction = np.zeros_like(element_velocity)
    kinetic_friction_force_along_rolling_direction = np.zeros_like(element_velocity)
    kinetic_rolling_torque = np.zeros_like(element_velocity)
    static_friction_force_along_axial_direction = np.zeros_like(element_velocity)
    static_friction_force_along_rolling_direction = np.zeros_like(element_velocity)
    static_rolling_torque = np.zeros_like(element_velocity)

    for i in range(len(position_idx_array)):
        kinetic_friction_force_along_axial_direction[
            :, position_idx_array[i]
        ] += kinetic_friction_force_along_axial_direction_contacts[:, i]
        kinetic_friction_force_along_rolling_direction[
            :, position_idx_array[i]
        ] += kinetic_friction_force_along_rolling_direction_contacts[:, i]
        kinetic_rolling_torque[
            :, position_idx_array[i]
        ] += kinetic_rolling_torque_contacts[:, i]
        static_friction_force_along_axial_direction[
            :, position_idx_array[i]
        ] += static_friction_force_along_axial_direction_contacts[:, i]
        static_friction_force_along_rolling_direction[
            :, position_idx_array[i]
        ] += static_friction_force_along_rolling_direction_contacts[:, i]
        static_rolling_torque[
            :, position_idx_array[i]
        ] += static_rolling_torque_contacts[:, i]

    # apply all forces and torques
    _elements_to_nodes_inplace(
        kinetic_friction_force_along_axial_direction, external_forces
    )
    _elements_to_nodes_inplace(
        kinetic_friction_force_along_rolling_direction, external_forces
    )
    external_torques += kinetic_rolling_torque
    _elements_to_nodes_inplace(
        static_friction_force_along_axial_direction, external_forces
    )
    _elements_to_nodes_inplace(
        static_friction_force_along_rolling_direction, external_forces
    )
    external_torques += static_rolling_torque

    return no_penetration_idx, no_intersection_idx
