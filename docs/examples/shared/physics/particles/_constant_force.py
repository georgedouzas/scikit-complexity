"""Define constant force interactions.

They push a target with a fixed force.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, vector
from sage.modules.free_module_element import FreeModuleElement

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Interaction
from skcomplex.types import Role


class ConstantForceInteraction(Interaction):
    """Constant force `F` on a particle of mass `m`.

    The position follows `x'' = F / m`. It is gravity near the ground, an electric field on a charge, or the pull of
    optical tweezers far from their center. A number applies to every component of a vector position. The LAMMPS
    solver runs it as `fix addforce`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or the group of particles.

        F:
            The force vector, or a number for every component.

        state:
            The name of the position of the target.

        inertia:
            The label of the interaction that holds the masses of the target, such as an `InertiaInteraction`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        F: npt.ArrayLike = 0.0,
        state: str = 'x',
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.F = F
        self.state = state
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        t, target, mass = (
            context.get_value('time'),
            context.get_value(self.target),
            context.get_value(f'{self.inertia}.mass'),
        )
        x = getattr(target, self.state)
        force = context.get_value('F')
        if isinstance(x, FreeModuleElement) and not isinstance(force, FreeModuleElement):
            force = vector(SR, [force] * len(x))
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=force / mass)]
