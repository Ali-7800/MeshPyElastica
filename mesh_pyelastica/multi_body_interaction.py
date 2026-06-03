__doc__ = """
Interaction
-------

Provides the Interactions interface to connect entities (rods,
rigid bodies) using interactions (see `interaction.py`).
"""
from typing import Type, cast, Any
from typing_extensions import Self
from elastica.typing import (
    SystemIdxType,
    OperatorFinalizeType,
    ConnectionIndex,
    RodType,
    RigidBodyType,
)
import numpy as np
import functools
from mesh_pyelastica.interaction import NoInteraction

class Interactions:
    """
    The interactions class is a module for defining interactions between multiple rod-like objects using interactions selected
    by the user. To connect two rod-like objects, the simulator class must be derived from
    the Interactions class.

        Attributes
        ----------
        _interactions: list
            List of interactions classes defined for rod-like objects.
    """

    def __init__(self) -> None:
        self._interactions = []
        super(Interactions, self).__init__()
        self._feature_group_finalize.append(self._finalize_interactions)

    def define_interaction_between(
        self,
        **kwargs:"RodType | RigidBodyType",
    ):
        """
        This method defines interactions between multiple rod-like objects using the selected interaction class.
        You need to input to input at least 3 rod-like objects.

        Parameters
        ----------
        *kwargs: RodType | RigidBodyType
            Additional rod-like objects


        Returns
        -------

        """
        # For each system identified find idx
        kwarg_sys_idx = {}
        for key,kwarg in zip(kwargs.keys(),kwargs.values()):
            kwarg_sys_idx[key] = self.get_system_index(kwarg)

        # Create _Interact object, cache it and return to user
        _interact = _Interact(
            **kwarg_sys_idx
        )
        self._interactions.append(_interact)
        self._feature_group_synchronize.append_id(_interact)

        return _interact

    def _finalize_interactions(self) -> None:
        # From stored _Interact objects, instantiate the interactions and store it
        # (first_rod_idx, second_rod_idx, third_rod_idx,*arg_idx,**kwarg_idx)
        # to apply the interactions to.

        for interaction in self._interactions:
            kwargs_sys_idx = (
                interaction.id()
            )
            system_dict = {}
            for key,value in kwargs_sys_idx.items():
                system_dict[key] = self[value]
            interaction_instance: NoInteraction = interaction.instantiate()

            func_interaction = functools.partial(
                interaction_instance.apply_interaction,
                **system_dict,
            )

            self._feature_group_synchronize.add_operators(
                interaction, [func_interaction]
            )

        self._interactions = []
        del self._interactions


class _Interact:
    """
    Connect module private class

    Attributes
    ----------
    _connect_class: list
    **kwargs
        Arbitrary keyword arguments.
    """

    def __init__(
        self,
        **kwargs:SystemIdxType,
    ):
        """

        Parameters
        ----------
        """
        self.kwarg_sys_idx = kwargs
        self._interaction_cls: Type[NoInteraction]


    def using(
        self,
        cls: Type[NoInteraction],
        *args: Any,
        **kwargs: Any,
    ) -> Self:
        """
        This method is a module to set which interaction class is used to define the interactions 
        between user defined rod-like objects.

        Parameters
        ----------
        cls: object
            User defined interaction class.
        *args
            Variable length argument list
        **kwargs
            Arbitrary keyword arguments.

        Returns
        -------

        """
        assert issubclass(
            cls, NoInteraction
        ), "{} is not a valid NoInteraction class. Did you forget to derive from NoInteraction?".format(
            cls
        )
        self._interaction_cls = cls
        self._args = args
        self._kwargs = kwargs
        return self

    def id(
        self,
    ) -> tuple[SystemIdxType, SystemIdxType, ConnectionIndex, ConnectionIndex]:
        return self.kwarg_sys_idx

    def instantiate(self) -> NoInteraction:
        if not hasattr(self, "_interaction_cls"):
            raise RuntimeError(
                "No interactions provided to link the foloowing systems: {0}," \
                " but an Interaction was intended as per code."\
                "Did you forget to call the `using` method?".format(self.id())
            )

        try:
            return self._interaction_cls(*self._args, **self._kwargs)
        except (TypeError, IndexError):
            raise TypeError(
                r"Unable to construct Interaction class.\n"
                r"Did you provide all necessary interaction properties?"
            )
