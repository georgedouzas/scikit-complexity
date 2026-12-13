"""Define Michaelis-Menten reactions.

Their propensity saturates in the amount of their substrate.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression

from .....core.errors import ValidationError
from ....general.reactions import ReactionInteraction
from ....general.reactions.types import Stoichiometry


class MichaelisMentenInteraction(ReactionInteraction):
    """Reaction at the Michaelis-Menten propensity `vmax S / (km + S)`.

    The propensity is multiplied by every modifier to its coefficient.

    The substrate `S` is a state of the target, or a function of the namespace that returns an amount that is no state
    of its own, such as the phosphorylated form `A_T - A` of a protein whose total is conserved. The modifiers are the
    enzymes that catalyse the reaction, which scale the propensity but do not change, so `vmax` is a catalytic rate when
    the reaction has modifiers and a maximal rate when it has none. The maximal rate and the Michaelis constant are
    functions of the namespace, which reads the values of the target and `params`, or numbers.

    Args:
        label:
            The label of the reaction, unique among the components of its system.

        target:
            The path of the element, group, or field whose states the species named by a state alone are.

        reactants:
            The coefficients of the reactants, or `None` for a source.

        products:
            The coefficients of the products, or `None` for a sink.

        substrate:
            The name of the state of the target that saturates the propensity, or a function of the namespace that
            returns the amount that does.

        vmax:
            A function of the namespace that returns the maximal or catalytic rate, or a number.

        km:
            A function of the namespace that returns the Michaelis constant, or a number.

        modifiers:
            The coefficients of the modifiers, the enzymes that scale the propensity, or `None`.

        params:
            The model parameters by name that the functions of the namespace read as `s.<name>`, or `None`.

        mode:
            The form of the laws, `'rate'`, `'jump'`, or `'langevin'`.

    Raises:
        ValidationError:
            The substrate is neither a name nor a function, a rate is neither a function nor a number, or the reaction
            cannot take its species or mode.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.biology.common.kinetics import CompartmentElement
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.common.kinetics import MichaelisMentenInteraction
        >>> uptake = MichaelisMentenInteraction(
        ...     'uptake', target='cell', reactants={'x': 1}, substrate='x', vmax=1.0, km=100.0
        ... )
        >>> system = System(elements=[CompartmentElement('cell', x=500.0)], interactions=[uptake])
        >>> trajectory = system.prepare().simulate(horizon=np.arange(11.0))
        >>> round(float(trajectory.get_values('cell.x')[-1]), 3)
        491.679
    """

    def __init__(
        self,
        label: str,
        *,
        target: str | None = None,
        reactants: Stoichiometry | None = None,
        products: Stoichiometry | None = None,
        substrate: str | Callable[[SimpleNamespace], object] = 'x',
        vmax: Callable[[SimpleNamespace], object] | float = 1.0,
        km: Callable[[SimpleNamespace], object] | float = 1.0,
        modifiers: Stoichiometry | None = None,
        params: Mapping[str, object] | None = None,
        mode: str = 'rate',
    ) -> None:
        super().__init__(
            label,
            target=target,
            reactants=reactants,
            products=products,
            modifiers=modifiers,
            params=params,
            mode=mode,
        )
        self.substrate = substrate
        self.vmax = vmax
        self.km = km

    def _check(self) -> None:
        """Raise an error for a substrate or rates the reaction cannot take.

        Raises:
            ValidationError:
                The substrate is neither a name nor a function, a rate is neither a function nor a number, or the
                reaction cannot take its species or mode.
        """
        super()._check()
        if not (callable(self.substrate) or (isinstance(self.substrate, str) and self.substrate.isidentifier())):
            error_msg = (
                f'The substrate of {self.label!r} is {self.substrate!r}. Give the name of a state of the target or a '
                'function of the namespace.'
            )
            raise ValidationError(error_msg)
        for name, value in {'vmax': self.vmax, 'km': self.km}.items():
            if not (callable(value) or isinstance(value, int | float)):
                error_msg = f'The {name} of {self.label!r} is {value!r}. Give a function of the namespace or a number.'
                raise ValidationError(error_msg)

    def _evaluate(
        self,
        name: str,
        value: Callable[[SimpleNamespace], object] | float,
        namespace: SimpleNamespace,
    ) -> object:
        """Return the value of a function, or the parameter symbol `name` of a number."""
        return value(namespace) if callable(value) else getattr(namespace, name)

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the saturating propensity of the substrate.

        The propensity is multiplied by every modifier to its coefficient.

        Args:
            namespace:
                The namespace of the reaction, with the namespace of the target.

        Returns:
            propensity:
                The propensity of the reaction.
        """
        if callable(self.substrate):
            substrate = SR(self.substrate(namespace))
        else:
            substrate = SR(getattr(namespace.target, self.substrate))
        vmax = SR(self._evaluate('vmax', self.vmax, namespace))
        km = SR(self._evaluate('km', self.km, namespace))
        propensity = vmax * substrate / (km + substrate)
        for state, coefficient in self._get_terms(self._get_modifiers(), namespace, 'modifiers'):
            propensity *= state**coefficient
        return propensity
