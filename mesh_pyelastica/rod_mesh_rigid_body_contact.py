from elastica.contact_forces import NoContact, common_check_systems_validity
from elastica.typing import RodType, SystemType
from typing import Type
from numba import njit
import numpy as np
from mesh_pyelastica.mesh_rigid_body import MeshRigidBody
from mesh_pyelastica.mesh_contact_utils import (
    rod_mesh_contact,
    _find_face_neighborhood,
)
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_product_k_ik_to_ik,
    _batch_product_i_ik_to_k,
    _batch_product_i_k_to_ik,
    _batch_vec_oneD_vec_cross,
)
from elastica.contact_utils import (
    _node_to_element_velocity,
    _elements_to_nodes_inplace,
    _node_to_element_position,
)


class RodMeshRigidBodyContact(NoContact):
    """
    This class is for applying contact forces between a rod and a mesh rigid body.
    This will work best with meshes with low number of faces

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodyContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        surface_tol=1e-4,
        penetration_depth=np.inf,
    ):
        super(RodMeshRigidBodyContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        surface_tol : float
            Contact surface tolerace constant.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.penetration_depth = penetration_depth

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def apply_contact(
        self,
        system_one: RodType,
        system_two: SystemType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between a rod and a rigid body.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: SystemType
            Rigid body object.

        """

        (
            self.position_idx_array,
            self.face_idx_array,
            self.element_position,
        ) = _find_face_neighborhood(
            system_two.face_centers, system_one.position_collection, 1
        )

        (
            plane_response_force_contacts_mag,
            no_penetration_idx,
            no_intersection_idx,
            normals_on_elements,
            element_position_contacts,
        ) = rod_mesh_contact(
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
        response_forces = -normals_on_elements * plane_response_force_contacts_mag
        response_force_sum = np.sum(response_forces, axis=1)
        system_two.external_forces[..., 0] += response_force_sum
        # response_torques = _batch_cross(element_position_contacts-system_two.position_collection[..., 0].reshape(3,1),response_forces)
        # response_torques_sum = np.sum(response_torques,axis=1)
        # system_two.external_torques[..., 0] -= response_torques_sum


class RodMeshRigidBodySubsetContact(NoContact):
    """
    This class is for applying contact forces between a rod and a region of the mesh rigid body.
    This will work best with meshes with low number of faces

    Examples
    --------
    How to define contact between a rod and mesh rigid body.

    >>> simulator.detect_contact_between(rod, mesh_rigid_body).using(
    ...    RodMeshRigidBodySubsetContact,
    ...    k = 1,
    ...    nu = 1e-2,
    ...    surface_tol = 1e-4,
    ...    subset_idx = [1,2,3],
    ... )

    """

    def __init__(
        self,
        k: float,
        nu: float,
        subset_idx=list,
        surface_tol=1e-4,
        penetration_depth=np.inf,
    ):
        super(RodMeshRigidBodySubsetContact, self).__init__()
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        surface_tol : float
            Contact surface tolerace constant.
        """
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.subset_idx = subset_idx
        self.penetration_depth = penetration_depth

    @property
    def _allowed_system_two(self) -> list[Type]:
        # Modify this list to include the allowed system types for contact
        return [MeshRigidBody]

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: SystemType,
    ) -> None:
        """
        This checks the contact order and type of a rod object and an SystemType object.
        For the RodMeshRigidBodyContact class system_one should be a rod and system_two should be a rigid body.

        Parameters
        ----------
        system_one
            RodType
        system_two
            SystemType
        """

        common_check_systems_validity(system_one, self._allowed_system_one)
        common_check_systems_validity(system_two, self._allowed_system_two)

        # initialized these here to save time
        (
            self.position_idx_array,
            self.face_idx_array,
            self.element_position,
        ) = _find_face_neighborhood(
            system_two.face_centers[:, self.subset_idx],
            system_one.position_collection,
            1,
        )
        # for i in self.face_idx_array:
        #     print(i)

    def apply_contact(
        self,
        system_one: RodType,
        system_two: SystemType,
        time: np.float64 = np.float64(0.0),
    ) -> None:
        """
        Apply contact forces and torques between a rod and a rigid body.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: SystemType
            Rigid body object.

        """

        (
            plane_response_force_contacts_mag,
            no_penetration_idx,
            no_intersection_idx,
            normals_on_elements,
            element_position_contacts,
        ) = rod_mesh_contact(
            system_two.faces[:, :, self.subset_idx],
            system_two.face_normals[:, self.subset_idx],
            system_two.face_centers[:, self.subset_idx],
            self.element_position,
            system_one.director_collection,
            system_two.side_vectors[:, :, self.subset_idx],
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
        self.apply_force_on_rigid_body(
            normals_on_elements,
            plane_response_force_contacts_mag,
            system_two.external_forces,
            element_position_contacts,
            system_two.position_collection[:, 0].reshape(3, 1),
            system_two.external_torques,
            system_two.director_collection[:, :, 0],
        )

    @staticmethod
    @njit(cache=True)
    def apply_force_on_rigid_body(
        normals_on_elements,
        plane_response_force_contacts_mag,
        system_two_external_forces,
        element_position_contacts,
        system_two_position,
        system_two_external_torques,
        system_two_director_collection,
    ):
        response_forces = -_batch_product_k_ik_to_ik(
            plane_response_force_contacts_mag, normals_on_elements
        )
        response_force_sum = np.sum(response_forces, axis=1)
        system_two_external_forces[:, 0] += response_force_sum
        response_torques = _batch_cross(
            element_position_contacts - system_two_position, response_forces
        )
        response_torques_sum = np.sum(response_torques, axis=1)
        system_two_external_torques[:, 0] += (
            system_two_director_collection @ response_torques_sum
        )
