__doc__ = """ Module containing callback and datafile classes. """
__all__ = ["DynamicMeshCallBack"]

from elastica import CallBackBaseClass


class DynamicMeshCallBack(CallBackBaseClass):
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
            self.callback_params["directors"].append(system.director_collection.copy())
            self.callback_params["vertices"].append(
                system.position_collection
                + system.director_collection[..., 0].T
                @ (system.mesh.points.T - system.center_of_mass)
            )
