__doc__ = """Contact of the spheres and cylinders of PyElastica with planes, surfaces, rigid bodies and each other."""

from typing import Type

import numpy as np
from elastica.contact_forces import (
    S1,
    S2,
    NoContact,
    common_check_systems_identity,
    common_check_systems_validity,
)
from elastica.rigidbody import Cylinder, Sphere
from elastica.surface.plane import Plane
from numba import njit

from mesh_pyelastica.general_rigid_body import GeneralRigidBody
from mesh_pyelastica.general_surface import GeneralSurface
from mesh_pyelastica.SDF import SDFCoordinateTransform

# Points around each circle of a cylinder. The first one is the closest to the other
# object, so a cylinder rolls smoothly.
_AROUND = 8
# A second circle of points on each end of a cylinder, as a fraction of its radius, so
# that cylinders of the same size can stand on each other.
_INNER = 0.7


@njit(cache=True)
def _cross(a, b):
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


@njit(cache=True)
def _push_apart(
    points,
    distances,
    normals,
    strengths,
    k,
    nu,
    surface_tol,
    velocity_damping_coefficient,
    friction_coefficient,
    position_one,
    velocity_one,
    omega_one,
    director_one,
    forces_one,
    torques_one,
    position_two,
    velocity_two,
    omega_two,
    director_two,
    forces_two,
    torques_two,
):
    """
    Apply equal and opposite forces at each point (3, n) that is closer than surface_tol.
    normals (3, n) point from system two toward system one. Both forces act at the same
    point, so momentum and angular momentum are kept.
    """
    spin_one = director_one.T @ omega_one[:, 0]
    spin_two = director_two.T @ omega_two[:, 0]
    for i in range(points.shape[1]):
        if not distances[i] <= surface_tol:
            continue
        normal = normals[:, i].copy()
        arm_one = points[:, i] - position_one[:, 0]
        arm_two = points[:, i] - position_two[:, 0]
        velocity = (velocity_one[:, 0] + _cross(spin_one, arm_one)) - (
            velocity_two[:, 0] + _cross(spin_two, arm_two)
        )
        approach = np.sum(velocity * normal)
        # Contact never pulls, also when the objects separate quickly.
        push = max(0.0, -k * min(distances[i], 0.0) - nu * approach) * strengths[i]
        force = push * normal

        slip = velocity - approach * normal
        speed = np.sqrt(np.sum(slip * slip))
        if speed > 1e-14:
            friction = min(
                velocity_damping_coefficient * speed * strengths[i],
                friction_coefficient * push,
            )
            force -= friction * slip / speed

        forces_one[:, 0] += force
        forces_two[:, 0] -= force
        torques_one[:, 0] += director_one @ _cross(arm_one, force)
        torques_two[:, 0] -= director_two @ _cross(arm_two, force)


@njit(cache=True)
def _cylinder_distance(points, radius, length):
    """
    Distance to a cylinder centered at the origin along z, and its normals, both (.., n).
    """
    distances = np.empty(points.shape[1])
    normals = np.zeros(points.shape)
    for i in range(points.shape[1]):
        x, y, z = points[0, i], points[1, i], points[2, i]
        from_axis = np.sqrt(x * x + y * y)
        out_x, out_y = 1.0, 0.0
        if from_axis > 1e-14:
            out_x, out_y = x / from_axis, y / from_axis
        out_z = 1.0 if z >= 0.0 else -1.0
        side = from_axis - radius
        end = abs(z) - 0.5 * length
        if side > 0.0 and end > 0.0:  # closest to the edge
            distances[i] = np.sqrt(side * side + end * end)
            normals[0, i] = out_x * side / distances[i]
            normals[1, i] = out_y * side / distances[i]
            normals[2, i] = out_z * end / distances[i]
        elif side > end:
            distances[i] = side
            normals[0, i] = out_x
            normals[1, i] = out_y
        else:
            distances[i] = end
            normals[2, i] = out_z
    return distances, normals


@njit(cache=True)
def _circle_centers(position, director, length, n_side):
    """
    Centers (3, n_side + 2) of the circles of points on a cylinder: its two ends, and
    then n_side along its side.
    """
    centers = np.empty((3, n_side + 2))
    axis = director[2]
    for i in range(n_side + 2):
        if i < 2:
            along = (i - 0.5) * length
        else:
            along = ((i - 1) / (n_side + 1) - 0.5) * length
        centers[:, i] = position[:, 0] + along * axis
    return centers


@njit(cache=True)
def _points_on_cylinder(centers, normals, director, radius):
    """
    Points on the circles of a cylinder. normals (3, n) point away from the other object
    at the centers, so the first point of each circle faces the other object. The two
    ends also have points inside of the circle.
    """
    axis = director[2]
    points = np.empty((3, centers.shape[1] * _AROUND + 2 * (_AROUND + 1)))
    count = 0
    for i in range(centers.shape[1]):
        toward = -normals[:, i]
        toward = toward - np.sum(toward * axis) * axis
        size = np.sqrt(np.sum(toward * toward))
        if size > 1e-9:
            toward = toward / size
        else:  # The end faces the other object.
            toward = director[0].copy()
        across = _cross(axis, toward)
        for j in range(_AROUND):
            angle = 2.0 * np.pi * j / _AROUND
            arm = radius * (np.cos(angle) * toward + np.sin(angle) * across)
            points[:, count] = centers[:, i] + arm
            count += 1
            if i < 2:
                points[:, count] = centers[:, i] + _INNER * arm
                count += 1
        if i < 2:
            points[:, count] = centers[:, i]
            count += 1
    return points


@njit(cache=True)
def _crossing_point(
    position_one,
    axis_one,
    radius_one,
    length_one,
    position_two,
    axis_two,
    radius_two,
    length_two,
):
    """
    Where the sides of two cylinders that cross each other are closest: the point, the
    distance, the normal toward the first one, and a strength between 0 and 1. The
    strength is 0 where the closest points are at an end, and goes to 0 as the cylinders
    become parallel, where the circles of points take over.
    """
    none = np.zeros((3, 1)), np.array([np.inf]), np.zeros((3, 1)), np.zeros(1)
    between = position_one[:, 0] - position_two[:, 0]
    cosine = np.sum(axis_one * axis_two)
    sine_squared = 1.0 - cosine * cosine
    if sine_squared < 1e-12:
        return none
    one, two = np.sum(axis_one * between), np.sum(axis_two * between)
    along_one = (cosine * two - one) / sine_squared
    along_two = (two - cosine * one) / sine_squared
    if abs(along_one) >= 0.5 * length_one or abs(along_two) >= 0.5 * length_two:
        return none
    normal = between + along_one * axis_one - along_two * axis_two
    apart = np.sqrt(np.sum(normal * normal))
    if apart < 1e-14:
        return none
    normal = normal / apart
    point = position_one[:, 0] + along_one * axis_one - radius_one * normal
    strength = min(1.0, np.sqrt(sine_squared) / 0.02)
    return (
        point.reshape((3, 1)),
        np.array([apart - radius_one - radius_two]),
        normal.reshape((3, 1)),
        np.array([strength]),
    )


class _SphereCylinderContact(NoContact, SDFCoordinateTransform):
    """
    Base class of the contacts of spheres and cylinders.

    Each point where the objects touch pushes with k times the depth, minus nu times the
    velocity along the normal, but never pulls. So k is in N/m, as for the contact of
    rods, and not per area as for the contact of a GeneralRigidBody.
    """

    _system_one: Type
    _system_two: Type

    def __init__(
        self,
        k: float,
        nu: float,
        surface_tol: float = 1e-4,
        velocity_damping_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
    ):
        """
        Parameters
        ----------
        k : float
            Contact spring constant of each point that touches.
        nu : float
            Contact damping constant of each point that touches.
        surface_tol : float
            Distance at which the damping starts.
        velocity_damping_coefficient: float
            Friction force per slip velocity, for slow sliding.
        friction_coefficient: float
            Coulomb friction coefficient, which limits the friction force.
        """
        super().__init__()
        self.k = k
        self.nu = nu
        self.surface_tol = surface_tol
        self.velocity_damping_coefficient = velocity_damping_coefficient
        self.friction_coefficient = friction_coefficient

    @property
    def _allowed_system_one(self) -> list[Type]:
        return [self._system_one]

    @property
    def _allowed_system_two(self) -> list[Type]:
        return [self._system_two]

    def _check_systems_validity(self, system_one: S1, system_two: S2) -> None:
        common_check_systems_validity(system_one, self._allowed_system_one)
        common_check_systems_validity(system_two, self._allowed_system_two)
        common_check_systems_identity(system_one, system_two)
        if self._system_two in (GeneralRigidBody, GeneralSurface):
            if getattr(system_two, "SDF", None) is None:
                raise ValueError(
                    "System two must have a signed distance function (SDF) attribute "
                    f"for {type(self).__name__}."
                )
            self._set_SDF_coordinate_transform(system_two)

    def _distance(self, system, points):
        """Distance (n) of points (3, n) from an object, and the normals (3, n) there."""
        if isinstance(system, Plane):
            normal = np.asarray(system.normal, dtype=np.float64).reshape((3, 1))
            origin = np.asarray(system.origin, dtype=np.float64).reshape((3, 1))
            distances = (normal * (points - origin)).sum(axis=0)
            return distances, np.repeat(normal, points.shape[1], axis=1)
        if isinstance(system, Sphere):
            normals = points - system.position_collection
            apart = np.sqrt((normals * normals).sum(axis=0))
            return apart - system.radius, normals / (apart + 1e-14)
        if isinstance(system, GeneralSurface):
            return self._function_distance(system, points)
        director = system.director_collection[..., 0]
        own = director @ (points - system.position_collection)
        if isinstance(system, Cylinder):
            distances, normals = _cylinder_distance(own, system.radius, system.length)
        else:
            own += np.asarray(system.center_of_mass).reshape((3, 1))
            distances, normals = self._function_distance(system, own)
        return distances, director.T @ normals

    def _function_distance(self, system, points):
        q = self.SDF_coordinate_transform(points)
        distances, normals = system.SDF.defining_function(q[0], q[1], q[2])
        return distances, normals / (np.sqrt((normals * normals).sum(axis=0)) + 1e-14)

    def _push(self, system_one, system_two, points, distances, normals, strengths=None):
        if not (distances <= self.surface_tol).any():
            return
        if strengths is None:
            strengths = np.ones(distances.shape)
        if hasattr(system_two, "velocity_collection"):
            two = _state(system_two)
        else:  # planes and surfaces don't move
            two = (*(np.zeros((3, 1)) for _ in range(3)), np.eye(3)) + (
                np.zeros((3, 1)),
                np.zeros((3, 1)),
            )
        _push_apart(
            np.ascontiguousarray(points),
            np.ascontiguousarray(distances),
            np.ascontiguousarray(normals),
            strengths,
            self.k,
            self.nu,
            self.surface_tol,
            self.velocity_damping_coefficient,
            self.friction_coefficient,
            *_state(system_one),
            *two,
        )


def _state(system):
    return (
        system.position_collection,
        system.velocity_collection,
        system.omega_collection,
        np.ascontiguousarray(system.director_collection[..., 0]),
        system.external_forces,
        system.external_torques,
    )


class _SphereContact(_SphereCylinderContact):
    """The sphere touches at the point below its center."""

    _system_one = Sphere

    def apply_contact(
        self, system_one: S1, system_two: S2, time: np.float64 = np.float64(0.0)
    ) -> None:
        center = system_one.position_collection
        distances, normals = self._distance(system_two, center)
        self._push(
            system_one,
            system_two,
            center - system_one.radius * normals,
            distances - system_one.radius,
            normals,
        )


class SpherePlaneContact(_SphereContact):
    """
    Contact between a sphere and a plane.

    Examples
    --------
    >>> simulator.detect_contact_between(sphere, plane).using(
    ...    SpherePlaneContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = Plane


class SphereSphereContact(_SphereContact):
    """
    Contact between two spheres.

    Examples
    --------
    >>> simulator.detect_contact_between(sphere, other_sphere).using(
    ...    SphereSphereContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = Sphere


class SphereCylinderContact(_SphereContact):
    """
    Contact between a sphere and a cylinder, on its side, its ends and its edges.

    Examples
    --------
    >>> simulator.detect_contact_between(sphere, cylinder).using(
    ...    SphereCylinderContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = Cylinder


class SphereGeneralRigidBodyContact(_SphereContact):
    """
    Contact between a sphere and a GeneralRigidBody, which must have a signed distance
    function.

    Examples
    --------
    >>> simulator.detect_contact_between(sphere, general_rigid_body).using(
    ...    SphereGeneralRigidBodyContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = GeneralRigidBody


class SphereGeneralSurfaceContact(_SphereContact):
    """
    Contact between a sphere and a GeneralSurface, which must have a signed distance
    function.

    Examples
    --------
    >>> simulator.detect_contact_between(sphere, general_surface).using(
    ...    SphereGeneralSurfaceContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = GeneralSurface


class _CylinderContact(_SphereCylinderContact):
    """
    A cylinder touches with points on circles around it: one at each end, and n_side
    along its side. The points turn with the direction to the other object, so a cylinder
    rolls smoothly.
    """

    _system_one = Cylinder

    def __init__(
        self,
        k: float,
        nu: float,
        surface_tol: float = 1e-4,
        velocity_damping_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
        n_side: int = 16,
    ):
        """
        Parameters
        ----------
        k : float
            Contact spring constant of each point that touches.
        nu : float
            Contact damping constant of each point that touches.
        surface_tol : float
            Distance at which the damping starts.
        velocity_damping_coefficient: float
            Friction force per slip velocity, for slow sliding.
        friction_coefficient: float
            Coulomb friction coefficient, which limits the friction force.
        n_side: int
            Number of circles of points along the side, between the ends. Increase it for
            a long cylinder that touches small or sharp objects.
        """
        super().__init__(
            k, nu, surface_tol, velocity_damping_coefficient, friction_coefficient
        )
        assert n_side >= 0, "n_side can't be negative"
        self.n_side = n_side

    def _points(self, cylinder, other):
        director = np.ascontiguousarray(cylinder.director_collection[..., 0])
        centers = _circle_centers(
            cylinder.position_collection, director, cylinder.length, self.n_side
        )
        normals = np.ascontiguousarray(self._distance(other, centers)[1])
        return _points_on_cylinder(centers, normals, director, cylinder.radius)

    def apply_contact(
        self, system_one: S1, system_two: S2, time: np.float64 = np.float64(0.0)
    ) -> None:
        points = self._points(system_one, system_two)
        self._push(system_one, system_two, points, *self._distance(system_two, points))


class CylinderPlaneContactWithFriction(_CylinderContact):
    """
    Contact between a cylinder and a plane, for a cylinder that stands, lies or is tilted.

    CylinderPlaneContact of PyElastica is for cylinders that stand upright, and has no
    friction.

    Examples
    --------
    >>> simulator.detect_contact_between(cylinder, plane).using(
    ...    CylinderPlaneContactWithFriction,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = Plane

    def __init__(
        self,
        k: float,
        nu: float,
        surface_tol: float = 1e-4,
        velocity_damping_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
    ):
        """
        Parameters
        ----------
        k : float
            Contact spring constant of each point that touches.
        nu : float
            Contact damping constant of each point that touches.
        surface_tol : float
            Distance at which the damping starts.
        velocity_damping_coefficient: float
            Friction force per slip velocity, for slow sliding.
        friction_coefficient: float
            Coulomb friction coefficient, which limits the friction force.
        """
        # A plane can only touch the ends of a cylinder, or all of its side.
        super().__init__(
            k,
            nu,
            surface_tol,
            velocity_damping_coefficient,
            friction_coefficient,
            n_side=0,
        )


class CylinderCylinderContact(_CylinderContact):
    """
    Contact between two cylinders, which can cross, lie next to each other or stand on
    each other.

    Examples
    --------
    >>> simulator.detect_contact_between(cylinder, other_cylinder).using(
    ...    CylinderCylinderContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = Cylinder

    def apply_contact(
        self, system_one: S1, system_two: S2, time: np.float64 = np.float64(0.0)
    ) -> None:
        reach = sum(
            np.hypot(system.radius, 0.5 * system.length)
            for system in (system_one, system_two)
        )
        between = system_one.position_collection - system_two.position_collection
        if np.sqrt((between * between).sum()) > reach + self.surface_tol:
            return
        for one, two in ((system_one, system_two), (system_two, system_one)):
            points = self._points(one, two)
            self._push(one, two, points, *self._distance(two, points))
        self._push(
            system_one,
            system_two,
            *_crossing_point(
                *(
                    value
                    for system in (system_one, system_two)
                    for value in (
                        system.position_collection,
                        np.ascontiguousarray(system.director_collection[2, :, 0]),
                        system.radius,
                        system.length,
                    )
                )
            ),
        )


class CylinderGeneralRigidBodyContact(_CylinderContact):
    """
    Contact between a cylinder and a GeneralRigidBody, which must have a signed distance
    function.

    Examples
    --------
    >>> simulator.detect_contact_between(cylinder, general_rigid_body).using(
    ...    CylinderGeneralRigidBodyContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = GeneralRigidBody


class CylinderGeneralSurfaceContact(_CylinderContact):
    """
    Contact between a cylinder and a GeneralSurface, which must have a signed distance
    function.

    Examples
    --------
    >>> simulator.detect_contact_between(cylinder, general_surface).using(
    ...    CylinderGeneralSurfaceContact,
    ...    k = 1e4,
    ...    nu = 10,
    ... )
    """

    _system_two = GeneralSurface
