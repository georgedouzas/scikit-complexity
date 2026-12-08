"""A neutral community of constant size with speciation and drift.

Its species arise by speciation and vanish by drift.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import AnyArray, Observable, Role, check_random_state
from ...general.agents import EvolutionInteraction


class OrganismElement(Element):
    """Individual of a neutral community, labelled by its species.

    Args:
        label:
            The label of the agent or group.

        species:
            The label of the species.

        values:
            Further values by name, or `None` for none.

        n_members:
            The number of individuals, or `None` for one.

        space:
            The space of the individuals, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.ecology import OrganismElement
        >>> OrganismElement('community', species=0.0, n_members=10).n_members
        10
    """

    _visual = ('agents', {'color_by': 'species'})

    def __init__(
        self,
        label: str,
        *,
        species: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.species = species


class NeutralReplacementInteraction(EvolutionInteraction):
    """Deaths of random individuals at unit rate, each replaced by an offspring.

    The offspring is of another individual, and of a new species at rate `nu`.

    One unit of time holds `N` deaths. The offspring belongs to the species of a parent drawn among the individuals, or
    with the probability `mutation` to a new species, labelled one above the largest label present. It is the neutral
    Moran replacement of `EvolutionInteraction` with mutation to new labels.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of individuals.

        mutation:
            The probability `nu` that an offspring founds a new species.

    Examples:
        >>> from skcomplex.systems.biology.ecology import NeutralReplacementInteraction
        >>> NeutralReplacementInteraction('replacement', target='community', mutation=0.01).change
        'new'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mutation: Annotated[float, RealSet.closed(0, 1)] = 0.01,
    ) -> None:
        super().__init__(
            label,
            target=target,
            strategy='species',
            fitness=None,
            selection='proportional',
            replacement='moran',
            mutation=mutation,
            alphabet=None,
            change='new',
        )


def _get_richness(species: AnyArray) -> float:
    """Return the number of distinct species among the individuals."""
    return float(len(np.unique(species)))


class NeutralBiodiversitySystem(BaseSystem):
    """A neutral community of constant size with speciation and drift.

    Its species arise by speciation and vanish by drift.

    Every species is transient, yet the number of species settles around `S_N = sum_n theta / (theta + n)` for `n` from
    0 to `N - 1`, with `theta = (N - 1) nu / (1 - nu)`, and the mean number of species of `k` individuals around `phi_k
    = theta / k prod_j (N - j + 1) / (N - j + theta)` for `j` from 1 to `k`. The system has the group `community` and
    the number `richness` of species.

    `simulate()` runs to time 500 by default, in frames at the default spacing of its form.

    Args:
        individuals:
            The number of individuals `N`.

        nu:
            The probability that an offspring founds a new species.

        species:
            The initial number of species, to which the individuals belong at random.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial species.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin 2021
        - Hubbell 2001
        - Vallade and Houchmandzadeh 2003

    Examples:
        >>> from skcomplex.systems.biology.ecology import NeutralBiodiversitySystem
        >>> NeutralBiodiversitySystem(individuals=20, random_state=0).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 500

    _topics = ('neutral theory', 'biodiversity', 'speciation', 'agents', 'species abundance')

    def __init__(
        self,
        *,
        individuals: int = 200,
        nu: float = 0.01,
        species: int = 1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('richness', group='community', variable='species', kind=_get_richness),
        ),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.individuals = individuals
        self.nu = nu
        self.species = species

    def _build_system(self) -> System:
        """Return the system of a neutral community of constant size."""
        labels = check_random_state(self.random_state).integers(self.species, size=self.individuals).astype(float)
        return System(
            self.label,
            elements=[
                OrganismElement('community', species=labels, n_members=self.individuals),
            ],
            interactions=[NeutralReplacementInteraction('replacement', target='community', mutation=self.nu)],
        )
