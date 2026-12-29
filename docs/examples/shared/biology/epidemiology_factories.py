"""The infection and recovery that the gallery scripts of compartmental epidemics share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.general.reactions import ReactionInteraction, Stoichiometry
from skcomplex.types import Role


class InfectionInteraction(ReactionInteraction):
    """Mass-action infection, the reaction `S + I -> 2 I` at the rate `beta S I`.

    The reaction moves individuals from susceptible to infected.

    It is a `ReactionInteraction` between the states `x` of the two compartments its roles bind, a rate equation, or
    in stochastic mode a random event that moves one individual.

    Args:
        label:
            The label of the interaction.

        susceptible:
            The path of the susceptible compartment.

        infected:
            The path of the infected compartment.

        beta:
            The transmission rate.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.
    """

    def __init__(
        self,
        label: str,
        *,
        susceptible: Role,
        infected: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.susceptible = susceptible
        self.infected = infected
        self.beta = beta
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction consumes."""
        return {(self.susceptible, 'x'): 1, (self.infected, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction produces."""
        return {(self.infected, 'x'): 2}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the mass action of the reaction at the rate constant `beta`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the compartments.

        Returns:
            rate:
                The propensity of the reaction.
        """
        return self._get_product_propensity(namespace, namespace.get_value('beta'))


class RecoveryInteraction(ReactionInteraction):
    """Recovery, the reaction `I -> R` at the rate `gamma I`.

    The reaction moves individuals from infected to recovered.

    It is a `ReactionInteraction` between the states `x` of the two compartments its roles bind, a rate equation, or
    in stochastic mode a random event that moves one individual.

    Args:
        label:
            The label of the interaction.

        infected:
            The path of the infected compartment.

        recovered:
            The path of the recovered compartment.

        gamma:
            The recovery rate.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.
    """

    def __init__(
        self,
        label: str,
        *,
        infected: Role,
        recovered: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.infected = infected
        self.recovered = recovered
        self.gamma = gamma
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction consumes."""
        return {(self.infected, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction produces."""
        return {(self.recovered, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the mass action of the reaction at the rate constant `gamma`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the compartments.

        Returns:
            rate:
                The propensity of the reaction.
        """
        return self._get_product_propensity(namespace, namespace.get_value('gamma'))
