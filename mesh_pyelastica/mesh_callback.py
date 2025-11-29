__doc__ = """ Module containing callback and datafile classes. """
__all__ = ["MeshRigidBodyCallBack"]

from elastica import CallBackBaseClass
import numpy as np


class MeshRigidBodyCallBack(CallBackBaseClass):
    """ """

    def __init__(self, step_skip: int, callback_params: dict, **kwargs):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params
        self.kwargs = kwargs

    def make_callback(
        self,
        system,
        time,
        current_step: int,
    ):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["com"].append(system.compute_position_center_of_mass())
            self.callback_params["faces"].append(system.faces.copy())
            self.callback_params["vertices"].append(system.vertices.copy())
            self.callback_params["face_centers"].append(system.face_centers.copy())
            self.callback_params["face_normal"].append(system.face_normals.copy())
            self.callback_params["directors"].append(system.director_collection.copy())
            if system.has_vertex_normals:
                self.callback_params["vertex_normals"].append(
                    system.vertex_normals.copy().T
                )
            system.update_attributes()
            return


class MeshRigidBodySubsetCallBack(CallBackBaseClass):
    """ """

    def __init__(
        self, step_skip: int, callback_params: dict, subset_idx: list, **kwargs
    ):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params
        self.subset_idx = subset_idx
        self.kwargs = kwargs

    def make_callback(
        self,
        system,
        time,
        current_step: int,
    ):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["com"].append(system.compute_position_center_of_mass())
            self.callback_params["faces"].append(
                system.faces[..., self.subset_idx].copy()
            )
            self.callback_params["vertices"].append(system.vertices.copy())
            self.callback_params["face_centers"].append(
                system.face_centers[..., self.subset_idx].copy()
            )
            self.callback_params["face_normal"].append(
                system.face_normals[..., self.subset_idx].copy()
            )
            self.callback_params["directors"].append(system.director_collection.copy())
            if system.has_vertex_normals:
                self.callback_params["vertex_normals"].append(
                    system.vertex_normals[..., self.subset_idx].copy().T
                )
            return
