"""Epidemiology systems: outbreaks that confer immunity, in mean field.

The outbreaks spread on networks of heterogeneous degree.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable


class ImmunizingDegreeClassElement(Element):
    """Susceptible, infected, and recovered densities of the nodes of one degree.

    The densities are in heterogeneous mean field.

    A susceptible node of degree `k` is infected at rate `beta k theta` and an infected node recovers at rate `mu`, so
    `d i_k / dt = -mu i_k + beta k s_k theta` and `d r_k / dt = mu i_k`. On an uncorrelated network, the probability
    that a contact of a susceptible node is infected is `theta = sum_k (k - 1) P(k) i_k / <k>`, a total over the
    degree classes, since an infected neighbour of degree `k` has at most `k - 1` other contacts. The classes are the
    members of a group, and the infections and the recoveries are interactions of the group, which
    `HeterogeneousMeanFieldSIRSystem` adds.

    Args:
        label:
            The label of the class or the group of classes.

        s:
            The initial susceptible density.

        i:
            The initial infected density.

        r:
            The initial recovered density.

        beta:
            The rate of transmission along one contact.

        k:
            The degree of the class.

        P:
            The probability `P(k)` of the degree.

        n_members:
            The number of degree classes, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ImmunizingDegreeClassElement
        >>> ImmunizingDegreeClassElement('network', k=[1.0, 2.0, 3.0], P=[0.5, 0.3, 0.2], n_members=3).n_members
        3
    """

    def __init__(
        self,
        label: str,
        *,
        s: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.999,
        i: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.001,
        r: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        beta: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.1,
        k: Annotated[float | Array, RealSet.open(0, oo)] = 1.0,
        P: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.s = s
        self.i = i
        self.r = r
        self.beta = beta
        self.k = k
        self.P = P


def _get_infected_share(member: SimpleNamespace) -> Expression:
    """Return the share of the population a degree class holds as infected."""
    return member.P * member.i


def _get_recovered_share(member: SimpleNamespace) -> Expression:
    """Return the share of the population a degree class holds as recovered."""
    return member.P * member.r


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

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        until: float | None = 100.0,
        dt: float | None = 0.5,
        observables: Sequence[Observable] = (
            Observable('infected', _get_infected_share, group='network', kind='sum'),
            Observable('recovered', _get_recovered_share, group='network', kind='sum'),
        ),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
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
    def _get_edge_weight(namespace: SimpleNamespace) -> Expression:
        """Return the share `k P(k)` of the ends of edges that another degree class holds."""
        return namespace.other.k * namespace.other.P

    @staticmethod
    def _get_infection(namespace: SimpleNamespace) -> Expression:
        """Return the infection `beta k s_k (k' - 1) i_k' / k'` of a degree class.

        The infection is by the nodes of another class.
        """
        member, other = namespace.member, namespace.other
        return member.beta * member.k * member.s * (other.k - 1) * other.i / other.k

    def _get_susceptible_loss(self, namespace: SimpleNamespace) -> Expression:
        """Return the loss of susceptible density of a degree class.

        The loss is to the infection by another class.
        """
        return -self._get_infection(namespace)

    @staticmethod
    def _get_recovery(namespace: SimpleNamespace) -> Expression:
        """Return the recovery `mu i_k` of a degree class."""
        return namespace.mu * namespace.target.i

    @staticmethod
    def _get_mean(s: SimpleNamespace, term: Callable[[SimpleNamespace], Expression]) -> Expression:
        """Return the mean of a term over every degree class, weighted by the share of the ends of edges."""
        pair = SimpleNamespace(member=s.target, other=s.target.other)
        weight = HeterogeneousMeanFieldSIRSystem._get_edge_weight(pair)
        mean: Expression = reduction(weight * term(pair), over=s.target.other) / reduction(weight, over=s.target.other)
        return mean

    def _prepare(self, context: None = None) -> None:
        """Set the system of the SIR epidemic on an uncorrelated power-law network.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        degrees = np.arange(self.k_min, self.k_max + 1, dtype=float)
        weights = degrees**-self.exponent / np.sum(degrees**-self.exponent)
        classes = ImmunizingDegreeClassElement(
            'network',
            s=1.0 - self.infected,
            i=self.infected,
            r=0.0,
            beta=self.beta,
            k=degrees,
            P=weights,
            n_members=len(degrees),
        )
        interactions = [
            Interaction(
                'infection',
                roles={'target': 'network'},
                laws=lambda s: [RateLaw(s.target.i, self._get_mean(s, self._get_infection))],
            ),
            Interaction(
                'contagion',
                roles={'target': 'network'},
                laws=lambda s: [RateLaw(s.target.s, self._get_mean(s, self._get_susceptible_loss))],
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
        self.system_ = System(self.label, elements=[classes], interactions=interactions)
