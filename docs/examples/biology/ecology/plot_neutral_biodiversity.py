"""
# Neutral biodiversity

The number of species of a neutral community of 200 individuals, all of one species at the start, rises as new
species arise and then fluctuates around a stationary value, while every single species appears and dies out by
drift.
"""

# %%
# The example builds `NeutralBiodiversitySystem` with the speciation probability `nu = 0.01` per birth. One unit of time
# holds 200 deaths, each replaced by the offspring of another individual. The observer saves every fourth frame with the
# default blueprint, whose primary view is the time series of the number of species.

import itertools
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import EvolutionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, Observable, Role, check_random_state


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
    """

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


SYSTEM = 'neutral_biodiversity'
SIZE, NU = 200, 0.01

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = (
    NeutralBiodiversitySystem(individuals=SIZE, nu=NU, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=1000)
)

# %%
# Number and abundances of species
# --------------------------------
# With `theta = (N - 1) nu / (1 - nu)`, the mean number of species is `S_N = sum_n theta / (theta + n)` and the mean
# number of species of `k` individuals is `phi_k = theta / k prod_j (N - j + 1) / (N - j + theta)`. After the first
# 200 units of time, the number of species should fluctuate around `S_N`, and the abundances counted at every frame,
# summed over bins of doubling width, should follow `phi_k`.

theta = (SIZE - 1) * NU / (1 - NU)
expected_richness = np.sum(theta / (theta + np.arange(SIZE)))
abundances = np.arange(1, SIZE + 1)
phi = theta / abundances * np.cumprod((SIZE - abundances + 1) / (SIZE - abundances + theta))
times = trajectory.times
counts = np.zeros(SIZE + 1)
for frame in np.flatnonzero(times >= 200):
    _, sizes = np.unique(trajectory.get_agents('community', int(frame)).values['species'], return_counts=True)
    counts += np.bincount(sizes, minlength=SIZE + 1)
counts /= np.sum(times >= 200)
bins = list(itertools.pairwise(2 ** np.arange(9)))

fig, (richness, distribution) = plt.subplots(1, 2, figsize=(10, 4))
richness.plot(times, trajectory.get_values('richness'), label='simulated')
richness.axhline(expected_richness, color='black', linestyle='--', label='S_N')
richness.set_xlabel('time')
richness.set_ylabel('number of species')
richness.set_title('Biodiversity settles around S_N')
richness.legend()
binned = [counts[low:high].sum() for low, high in bins]
predicted = [phi[low - 1 : high - 1].sum() for low, high in bins]
distribution.bar(np.arange(len(binned)), binned, label='simulated')
distribution.plot(np.arange(len(predicted)), predicted, 'o', color='black', label='phi_k')
distribution.set_xticks(np.arange(len(binned)), [f'{low}-{high - 1}' for low, high in bins])
distribution.set_xlabel('individuals k of a species')
distribution.set_ylabel('mean number of species')
distribution.set_title('Species abundance distribution')
distribution.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the number of species matches the sum of Ewens.

check_system(NeutralBiodiversitySystem(individuals=SIZE, nu=NU, random_state=0))

# Check that the mean number of species matches S_N = sum_n theta / (theta + n) within 5%.
size, nu = 100, 0.02
theta = (size - 1) * nu / (1 - nu)
trajectory = NeutralBiodiversitySystem(individuals=size, nu=nu, random_state=0).prepare().simulate(horizon=3000)
expected = np.sum(theta / (theta + np.arange(size)))
np.testing.assert_allclose(trajectory.get_values('richness')[500:].mean(), expected, rtol=0.05, atol=0.0)
