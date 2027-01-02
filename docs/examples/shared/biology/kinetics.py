"""Reaction kinetics shared by the biology packages.

They cover compartments, molecular species, saturating reactions, and repression.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import SR, Expression, oo
from sage.sets.real_set import RealSet

from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction, Stoichiometry
from skcomplex.components.laws.utils import hill
from skcomplex.components.spaces import BaseSpace
from skcomplex.errors import ValidationError


class CompartmentElement(NonnegativeElement):
    """Compartment, the amount `x` of units in one named state, as a count or a fraction.

    The label of the element names the compartment, such as `'S'`, `'I'`, or `'plasma'`. A compartment has no laws of
    its own, and the reactions and flows of epidemics, pharmacokinetics, and populations move its units.

    Args:
        label:
            The label of the compartment, unique among the components of its system.

        x:
            The initial amount, a nonnegative count or fraction.

        n_members:
            The number of members, or `None` for one.

        space:
            The space with one member per site, such as a lattice of classes, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, space=space)
        self.n_members = n_members


class MichaelisMentenInteraction(ReactionInteraction):
    """Reaction at the Michaelis-Menten propensity `vmax S / (km + S)`.

    The propensity is multiplied by every modifier to its coefficient.

    The substrate `S` is a state of the target, or a function of the namespace that returns an amount that is no state
    of its own, such as the phosphorylated form `A_T - A` of a protein whose total is conserved. The modifiers are the
    enzymes that catalyse the reaction, which scale the propensity but do not change, so `vmax` is a catalytic rate when
    the reaction has modifiers and a maximal rate when it has none. The maximal rate and the Michaelis constant are
    functions of the namespace, which reads the values of the target and `constants`, or numbers.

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

        constants:
            The model constants by name that the functions of the namespace read as `s.<name>`, or `None`.

        mode:
            The form of the laws, `'rate'`, `'jump'`, or `'langevin'`.

    Raises:
        ValidationError:
            The substrate is neither a name nor a function, a rate is neither a function nor a number, or the reaction
            cannot take its species or mode.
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
        constants: Mapping[str, object] | None = None,
        mode: str = 'rate',
    ) -> None:
        super().__init__(
            label,
            target=target,
            reactants=reactants,
            products=products,
            modifiers=modifiers,
            constants=constants,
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
        """Return the value of a function, or the constant symbol `name` of a number."""
        return value(namespace) if callable(value) else namespace.get_value(name)

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the saturating propensity of the substrate.

        The propensity is multiplied by every modifier to its coefficient.

        Args:
            namespace:
                The view of the reaction, which reads the values of the target by path.

        Returns:
            propensity:
                The propensity of the reaction.
        """
        if callable(self.substrate):
            substrate = SR(self.substrate(namespace))
        else:
            substrate = SR(namespace.get_value(f'{self.target}.{self.substrate}'))
        vmax = SR(self._evaluate('vmax', self.vmax, namespace))
        km = SR(self._evaluate('km', self.km, namespace))
        propensity = vmax * substrate / (km + substrate)
        for state, coefficient in self._get_terms(self._get_modifiers(), namespace, 'modifiers'):
            propensity *= state**coefficient
        return propensity


class RepressionInteraction(ReactionInteraction):
    """Synthesis of a product at the rate `alpha0 + alpha (1 - hill(y, K, n))`.

    The synthesis is repressed by a modifier `y`.

    The product, such as the mRNA of a gene, gains units at the leaky rate `alpha0` plus the rate `alpha` lowered by the
    decreasing Hill function `1 / (1 + (y / K)^n)` of the one modifier, the repressor. The repressor enters the rate
    and does not change. In the mode `'jump'` every synthesis is a random event that adds one unit.

    Args:
        label:
            The label of the repression.

        reactants:
            The coefficients of the reactants, or `None` for a synthesis from a source.

        products:
            The coefficient of the synthesized state, such as `{('gene', 'm'): 1}`.

        modifiers:
            The coefficient of the repressor state, such as `{('repressor', 'p'): 1}`.

        alpha:
            The synthesis rate without repressor.

        alpha0:
            The leaky synthesis rate at saturating repressor.

        K:
            The repressor amount at half repression.

        n:
            The Hill coefficient of the repression.

        mode:
            The form of the laws, `'rate'`, `'jump'`, or `'langevin'`.

    Raises:
        ValidationError:
            The mode is unknown, the reaction has neither reactants nor products, or an entry is not a pair of a path
            and a state name with a positive coefficient.
    """

    def __init__(
        self,
        label: str,
        *,
        reactants: Stoichiometry | None = None,
        products: Stoichiometry | None = None,
        modifiers: Stoichiometry | None = None,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        alpha0: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        K: Annotated[float, RealSet.open(0, oo)] = 1.0,
        n: Annotated[float, RealSet.open(0, oo)] = 1.0,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label, reactants=reactants, products=products, modifiers=modifiers, mode=mode)
        self.alpha = alpha
        self.alpha0 = alpha0
        self.K = K
        self.n = n

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the repressed synthesis rate of the repressor `y`.

        The rate is `alpha0 + alpha (1 - hill(y, K, n))`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the namespaces of the modifiers.

        Returns:
            rate:
                The propensity of the synthesis.
        """
        ((repressor, _),) = self._get_terms(self._get_modifiers(), namespace, 'modifiers')
        alpha0, alpha, K, n = (namespace.get_value(name) for name in ('alpha0', 'alpha', 'K', 'n'))
        return alpha0 + alpha * (1 - hill(repressor, K, n))


class SpeciesElement(NonnegativeElement):
    """Molecular species with a nonnegative concentration `x`.

    It is an mRNA, an enzyme, a messenger, or a metabolite.

    A species has no laws of its own, and reactions synthesize, convert, and degrade it.

    Args:
        label:
            The label of the species.

        x:
            The initial concentration.

        n_members:
            The number of members, or `None` for one.

        space:
            The space with one member per site, such as a lattice of classes, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, space=space)
        self.n_members = n_members


__all__: list[str] = [
    'CompartmentElement',
    'MichaelisMentenInteraction',
    'RepressionInteraction',
    'SpeciesElement',
]
