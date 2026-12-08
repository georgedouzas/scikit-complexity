"""Epidemiology systems: outbreaks that confer immunity, in mean field.

The outbreaks spread on networks of heterogeneous degree.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable
from ..common.networks import DegreeClassInfectionInteraction


class ImmunizingDegreeClassElement(Element):
    """Susceptible, infected, and recovered densities of the nodes of one degree.

    The densities are in heterogeneous mean field.

    A susceptible node of degree `k` is infected at rate `beta k theta` and an infected node recovers at rate `mu`, so
    `d i_k / dt = -mu i_k + beta k s_k theta` and `d r_k / dt = mu i_k`. On an uncorrelated network, the probability
    that a contact of a susceptible node is infected is `theta = sum_k (k - 1) P(k) i_k / <k>`, a total over the
    degree classes, since an infected neighbour of degree `k` has at most `k - 1` other contacts. The classes are the
    members of a group, and the infections and the recoveries are interactions of the group, which
    `HeterogeneousMeanFieldSIRSystem` adds. `DegreeClassInfectionInteraction` holds the degree and its probability of
    every class.

    Args:
        label:
            The label of the class or the group of classes.

        s:
            The initial susceptible density.

        i:
            The initial infected density.

        r:
            The initial recovered density.

        n_members:
            The number of degree classes, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ImmunizingDegreeClassElement
        >>> ImmunizingDegreeClassElement('network', i=[0.1, 0.2, 0.3], n_members=3).n_members
        3
    """

    def __init__(
        self,
        label: str,
        *,
        s: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.999,
        i: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.001,
        r: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.s = s
        self.i = i
        self.r = r


def _get_infected_share(member: SimpleNamespace) -> Expression:
    """Return the share of the population a degree class holds as infected."""
    return member.infection.P * member.i


def _get_recovered_share(member: SimpleNamespace) -> Expression:
    """Return the share of the population a degree class holds as recovered."""
    return member.infection.P * member.r


class HeterogeneousMeanFieldSIRSystem(BaseSystem):
    """The SIR epidemic on an uncorrelated network of power-law degrees.

    It is in heterogeneous mean field.

    The degrees run from `k_min` to `k_max` with `P(k) ~ k^-exponent`. An outbreak grows when `beta / mu > <k> / (<k^2>
    - <k>)`, a threshold close to `<k> / <k^2>` on heterogeneous networks, which vanishes on scale-free networks as
    `k_max` grows. Below it the epidemic dies out after infecting a share of the order of the initial one, and above it
    a finite share of the population ends recovered. The hubs are infected first. The system has the densities
    `network.s`, `network.i`, and `network.r` of the degree classes from `k_min` to `k_max`, members of the group
    `network`, and the shares `infected` and `recovered` of the whole population, the last one the final epidemic size
    at the end of the outbreak.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

    Args:
        exponent:
            The exponent of the degree distribution.

        k_min:
            The smallest degree.

        k_max:
            The largest degree.

        beta:
            The rate of transmission along one contact.

        mu:
            The recovery rate.

        infected:
            The initial infected density of every class.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Moreno, Pastor-Satorras, and Vespignani 2002
        - Barrat, Barthelemy, and Vespignani 2008

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import HeterogeneousMeanFieldSIRSystem
        >>> HeterogeneousMeanFieldSIRSystem(k_min=2, k_max=5).prepare().system_.elements[0].n_members
        4
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('network', 'mean field', 'ode', 'epidemic threshold', 'scale-free', 'final size')

    def __init__(
        self,
        *,
        exponent: float = 2.5,
        k_min: int = 3,
        k_max: int = 100,
        beta: float = 0.1,
        mu: float = 1.0,
        infected: float = 0.0001,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('infected', _get_infected_share, group='network', kind='sum'),
            Observable('recovered', _get_recovered_share, group='network', kind='sum'),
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
        self.exponent = exponent
        self.k_min = k_min
        self.k_max = k_max
        self.beta = beta
        self.mu = mu
        self.infected = infected

    @staticmethod
    def _get_recovery(namespace: SimpleNamespace) -> Expression:
        """Return the recovery `mu i_k` of a degree class."""
        return namespace.mu * namespace.target.i

    def _build_system(self) -> System:
        """Return the system of the SIR epidemic on an uncorrelated power-law network."""
        degrees = np.arange(self.k_min, self.k_max + 1, dtype=float)
        weights = degrees**-self.exponent / np.sum(degrees**-self.exponent)
        classes = ImmunizingDegreeClassElement(
            'network',
            s=1.0 - self.infected,
            i=self.infected,
            r=0.0,
            n_members=len(degrees),
        )
        interactions = [
            DegreeClassInfectionInteraction(
                'infection',
                target='network',
                beta=self.beta,
                k=degrees,
                P=weights,
                compartments='sir',
            ),
            Interaction(
                'recovery',
                roles={'target': 'network'},
                params={'mu': self.mu},
                laws=lambda s: [
                    RateLaw({s.target.i: -1, s.target.r: +1}, self._get_recovery(s), label='flow'),
                ],
            ),
        ]
        return System(self.label, elements=[classes], interactions=interactions)
