from elastica import NoContact
from elastica.typing import RodType, AllowedContactType
from elastica.rod import RodBase
from mesh_pyelastica.mesh_surface import MeshSurface

class RodMeshSurfaceContactGrid2D(NoContact):
    def __init__(self,):
        super(RodMeshSurfaceContactGrid2D, self).__init__()
        """
        TODO: add init parameters
        """

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: AllowedContactType,
    ) -> None:
        """
        This checks the contact order and type of a SystemType object and an AllowedContactType object.
        For the RodPlaneContact class first_system should be a rod and second_system should be a mesh surface.
        TODO: check that grid is 2D
        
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

    def apply_contact(self, system_one: RodType, system_two: AllowedContactType) -> None:
        """
        Apply contact forces and torques between rod object and mesh surface object.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: AllowedContactType
            mesh surface object.

        """
        pass

class RodMeshSurfaceContactGrid3D(NoContact):
    def __init__(self,):
        super(RodMeshSurfaceContactGrid3D, self).__init__()
        """
        TODO: add init parameters
        """

    def _check_systems_validity(
        self,
        system_one: RodType,
        system_two: AllowedContactType,
    ) -> None:
        """
        This checks the contact order and type of a SystemType object and an AllowedContactType object.
        For the RodPlaneContact class first_system should be a rod and second_system should be a mesh surface.
        TODO: check that grid is 3D
        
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

    def apply_contact(self, system_one: RodType, system_two: AllowedContactType) -> None:
        """
        Apply contact forces and torques between rod object and mesh surface object.

        Parameters
        ----------
        system_one: RodType
            Rod object.
        system_two: AllowedContactType
            mesh surface object.

        """
        pass