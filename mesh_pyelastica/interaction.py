__doc__ = """ Module containing interaction classes to define interactions between multiple rods together. """
__all__ = ["NoInteraction"]

from elastica._rotations import _inv_rotate
from elastica.typing import SystemType, RodType, RigidBodyType

import numpy as np
from numpy.typing import NDArray


class NoInteraction:
    """
    This interaction class is the base class for all interaction.

    Notes
    -----
    Every new interaction class must be derived from the NoInteraction class.


    """
    def __init__(self) -> None:
        """

        """

    def apply_interaction(
        self,
        time: np.float64 = np.float64(0.0),
        **kwargs: "RodType | RigidBodyType",
    ) -> None:
        """
        In the no interaction class, this just passes.

        Parameters
        ----------
        **kwargs: RodType | RigidBodyType
            Rod or rigid-body object
        Returns
        -------

        """
        
        pass
