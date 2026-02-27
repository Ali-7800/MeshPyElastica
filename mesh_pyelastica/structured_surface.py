__doc__ = """ surface classes and implementation details """

import numpy as np
from elastica.surface.surface_base import SurfaceBase
from elastica.surface.plane import Plane
from mesh_pyelastica.mesh_initializer import Mesh2DFromPoints
from elastica._rotations import _inv_rotate
from elastica.utils import Tolerance

class HalfPlane(Plane):
    def __init__(self,
                 plane_origin,
                 plane_normal,
                 interior_direction):
        """
        Half plane initializer.
        Parameters
        ----------
        plane_origin: np.ndarray
            Origin of the plane.
            Expect (3,1)-shaped array.
        plane_normal: np.ndarray
            The normal vector of the plane, must be normalized.
            Expect (3,1)-shaped array.
        interior_direction: np.ndarray
            The vector defining the half plane interior direction, must be normalized
        """
        super().__init__(plane_origin, plane_normal)
        assert np.allclose(
            np.linalg.norm(interior_direction),
            1,
            atol=float(Tolerance.atol()),
        ), "interior direction is not a unit vector"
        assert np.allclose(
            np.dot(interior_direction,plane_normal),
            0,
            atol=float(Tolerance.atol()),
        ), "interior direction and normal must be orthogonal"
        self.interior_direction = interior_direction
        self.line_direction = np.cross(self.interior_direction,self.normal)

class FunctionBasedSurface(SurfaceBase):
    def __init__(self,
                defining_function,
                origin,
                x_axis,
                y_axis):
        """
        Function based surface initializer.
        Parameters
        ----------
        defining_function: callable
            Function that defines the surface and normal vectors.
            Expect takes an x position and y position and returns surface height value and surface normal vector components.
        origin: np.ndarray
            Origin of the plane the surface is defined on.
            Expect (3,1)-shaped array.
        x_axis: np.ndarray
            x_axis for the function, must be normalized.
            Expect (3,1)-shaped array.
        y_axis: np.ndarray
            y_axis for the function, must be normalized.
            Expect (3,1)-shaped array.
        """
        self.defining_function = defining_function
        self.origin = origin.reshape((3,1))
        assert np.allclose(
            np.linalg.norm(x_axis),
            1,
            atol=float(Tolerance.atol()),
        ), "x_axis is not a unit vector"
        assert np.allclose(
            np.linalg.norm(y_axis),
            1,
            atol=float(Tolerance.atol()),
        ), "y_axis is not a unit vector"
        assert np.allclose(
            np.dot(x_axis,y_axis),
            0,
            atol=float(Tolerance.atol()),
        ), "x_axis and y_axis must be orthogonal"
        self.x_axis = x_axis
        self.y_axis = y_axis 
        self.z_axis = np.cross(
            self.x_axis, self.y_axis
        )

    def sample_mesh(self,x_positions,y_positions):
        """
        returns a mesh of the surface based on the provided x_positions and y_positions.
        Parameters
        ----------
        x_positions: np.ndarray
            x positions where the surface will be sampled.
            Expect (3,N)-shaped array.
        y_positions: np.ndarray
            y positions where the surface will be sampled.
            Expect (3,M)-shaped array.
        """
        xx, yy = np.meshgrid(x_positions, y_positions)
        zz,_,_,_ = self.defining_function(xx,yy)
        points = np.c_[xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]
        mesh = Mesh2DFromPoints(points)
        rotation_matrix = np.dstack((np.eye(3),np.vstack((self.x_axis,self.y_axis,self.z_axis))))
        rotation_vector = _inv_rotate(rotation_matrix)[:,0]
        rotation_angle = np.linalg.norm(rotation_vector)
        mesh.rotate(rotation_vector/rotation_angle,np.rad2deg(rotation_angle))
        mesh.translate(self.origin)
        return mesh