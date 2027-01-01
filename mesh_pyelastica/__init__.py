from mesh_pyelastica.rigid_body_connection import (
    RodRigidBodyFreeJoint,
    RigidBodyRigidBodyFreeJoint,
    RigidBodyRigidBodyHingeJoint,
    RigidBodyRigidBodyFixedJoint,
)
from mesh_pyelastica.structured_surface import TubeSystem
from mesh_pyelastica.general_surface import (
    GeneralSurface,
)
from mesh_pyelastica.general_rigid_body import GeneralRigidBody
from mesh_pyelastica.contact.general_rigid_body_structured_surface_contact import (
    GeneralRigidBodyPlaneContact,
)
from mesh_pyelastica.contact.general_rigid_body_general_surface_contact import (
    GeneralRigidBodyGeneralSurfaceContact,
)
from mesh_pyelastica.contact.rod_general_rigid_body_contact import (
    RodGeneralRigidBodyContact,
)
from mesh_pyelastica.contact.rod_general_surface_contact import (
    RodGeneralSurfaceContact,
    RodGeneralSurfaceContactWithAnisotropicFriction,
)
from mesh_pyelastica.contact.mesh_contact_utils import Grid, Searcher
from mesh_pyelastica.grid_integrator import grid_integrate
from mesh_pyelastica.contact.general_rigid_body_rigid_body_contact import (
    GeneralRigidBodyRigidBodyContact,
)
from mesh_pyelastica.contact.sphere_cylinder_contact import (
    SpherePlaneContact,
    SphereSphereContact,
    SphereCylinderContact,
    SphereGeneralRigidBodyContact,
    SphereGeneralSurfaceContact,
    CylinderPlaneContactWithFriction,
    CylinderCylinderContact,
    CylinderGeneralRigidBodyContact,
    CylinderGeneralSurfaceContact,
)
from mesh_pyelastica.motion_limits import (
    RelativeLinearMotionLimits,
    RelativeAngularMotionLimits,
    AbsoluteAngularMotionLimits,
)
from mesh_pyelastica.geometry import (
    Geometry,
)
from mesh_pyelastica.SDF import SDF
from mesh_pyelastica.rigid_body_damping import (
    AnalyticalLinearRigidBodyDamper,
)
from mesh_pyelastica.rigid_body_forcing import (
    RigidBodyPointSpring,
    RigidBodyPointForce,
)
from mesh_pyelastica.mesh_callback import (
    DynamicMeshCallBack,
)
from mesh_pyelastica.contact.rod_rigid_body_hole_contact import (
    RodRigidBodyCircularHoleContact,
    RodRigidBodyCircularPathHoleContact,
    RodRigidBodyQuadrilateralHoleContact,
)
from mesh_pyelastica.virtual_muscles import (
    VirtualMuscle,
    RigidBodyVirtualMuscleForcing,
    RigidBodyRigidBodyVirtualMuscleConnection,
    RodVirtualMuscleParallelConnection,
    MultiRigidBodyVirtualMuscleInteraction,
    RodVirtualMuscleGroupParallelConnection,
)
from mesh_pyelastica.multi_body_interaction import Interactions
from mesh_pyelastica.interaction import NoInteraction

try:
    from mesh_pyelastica.render import (
        SceneRod,
        SceneSphere,
        SceneCylinder,
        SceneStaticMesh,
        SceneDynamicMesh,
    )
except ImportError as error:
    # Only rendering needs SVT, so the rest works without it.
    if error.name != "svt":
        raise

    def __getattr__(name):
        if name in (
            "SceneRod",
            "SceneSphere",
            "SceneCylinder",
            "SceneStaticMesh",
            "SceneDynamicMesh",
        ):
            raise ImportError(
                f"{name} needs SVT, which is not installed. "
                "See Installation in the README of MeshPyElastica."
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
