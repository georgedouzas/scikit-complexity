"""Define the interaction that gives the states of an element their equations."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from types import SimpleNamespace
from typing import ClassVar

from ....core import Tags
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw, UpdateLaw
from ....core.types import Role
from .types import Equations, Noises

PRIME = "'"


class EquationInteraction(Interaction):
    """An interaction that gives the states of an element their rates or next values.

    In continuous time the equation of a state is its rate, or the rate of its derivative of order `k` when the state is
    named with `k` primes, such as `"x''"` for an acceleration, and a noise amplitude adds a noise in the Itô or
    Stratonovich convention. In discrete time the equation is the next value of the state, read from the values at the
    start of the step. An equation and a noise are functions of the namespace whose `target` holds the values of the
    element, whose `t` holds the time, and which holds every entry of `params` by name, such as
    `lambda s: -s.k * s.target.x`.

    Unlike `Interaction`, which a subclass gives laws of its own, it takes the equations as functions, and it holds the
    model parameters they read, as one scikit-learn estimator holds the parameters of its model. Choose it when states
    follow formulas, with no class of their own.

    It appears in many fields. The decay of a tank, the logistic map of a population, and the income of an economy are
    equations of states.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element whose states the equations change.

        equations:
            The rate or the next value of every state, by name, as a function of the namespace, or `None`. The name of
            a state takes a prime for every order of the derivative its equation gives.

        noises:
            The noise amplitude of every state that has one, by name, as a function of the namespace or a number, or
            `None` for none.

        convention:
            The stochastic calculus of the noises, `'ito'` or `'stratonovich'`.

        time:
            The time of the equations, `'continuous'` for rates or `'discrete'` for next values.

        params:
            The model parameters its functions read as `s.<name>`, by name, such as `{'k': 0.5}`, or `None`. A system
            lists them as `<label>__<name>`.

        per_member:
            The role whose members an entry of `params` holds one value for, by the name of the entry, such as
            `{'k': 'target'}`, or `None` for entries of one value. A function reads the value of its own member as
            `s.<name>`.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.dynamics import EquationInteraction
        >>> decay = EquationInteraction(
        ...     'decay', target='tank', equations={'x': lambda s: -s.k * s.target.x}, params={'k': 0.5}
        ... )
        >>> system = System(elements=[Element('tank', values={'x': 1.0})], interactions=[decay])
        >>> round(float(system.prepare().simulate(horizon=np.arange(2) * 2.0).get_values('tank.x')[-1]), 4)
        0.3679
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw, NoiseLaw, UpdateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        equations: Equations | None = None,
        noises: Noises | None = None,
        convention: str = 'ito',
        time: str = 'continuous',
        params: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(label, params=params, per_member=per_member)
        self.target = target
        self.equations = equations
        self.noises = noises
        self.convention = convention
        self.time = time

    def _get_tags(self) -> Tags:
        """Return the tags of the updates, or of the rates and noises of the equations."""
        if self.time == 'discrete':
            return self._get_variant_tags((UpdateLaw,))
        classes = (RateLaw,) if self.equations else ()
        return self._get_variant_tags((*classes, NoiseLaw) if self.noises else classes)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate and the noise, or the next value, of every state.

        Args:
            context:
                The namespace of the element.
        """
        super()._prepare(context)
        equations = self.equations or {}
        noises = (self.noises or {}) if self.time != 'discrete' else {}
        laws: list[BaseLaw] = []
        for name in [*equations, *(name for name in noises if name not in equations)]:
            state = getattr(context.target, name.rstrip(PRIME))
            order = len(name) - len(name.rstrip(PRIME))
            equation, noise = equations.get(name), noises.get(name)
            if self.time == 'discrete' and equation is not None:
                laws.append(UpdateLaw(state, equation(context)))
                continue
            rate = state.diff(context.t, max(order, 1))
            if equation is not None:
                laws.append(RateLaw(rate, equation(context)))
            if noise is not None:
                amplitude = noise(context) if callable(noise) else noise
                laws.append(NoiseLaw(rate, amplitude, convention=self.convention))
        self.laws_: list[BaseLaw] = laws
