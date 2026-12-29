"""
# Zone exchange in a two-phase apparatus

A small zone of an apparatus, a tenth of its volume, exchanges particles with the rest: each of the 100 particles
enters the zone at rate `k p` and leaves it at rate `k (1 - p)`. Started empty, the zones fill within a few exchange
times and then fluctuate around ten particles, each zone independently. The view shows the numbers of particles in
ten zones rising from zero and then jumping up and down around the mean.
"""

# %%
# The example builds `TwoPhaseZoneExchangeSystem` with ten zones, `Na = 100` particles, volume fraction `p = 0.1`, and
# exchange rate `k = 1`. The observer saves every frame of 0.1 with the default blueprint, whose primary view is the
# time series of the numbers in the zones.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy import stats

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ZoneElement(Element):
    """Small zones of a two-phase apparatus, with the number `N` of particles in each.

    Args:
        label:
            The label of the zone or the group.

        N:
            The initial number of particles in the zone, or one number per zone.

        n_members:
            The number of zones, or `None` for one.
    """

    def __init__(self, label: str, *, N: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.N = N


class ZoneExchangeInteraction(Interaction):
    """Exchange of particles between a small zone and the rest of a two-phase apparatus.

    Every one of the `Na` particles enters the zone at the rate `k p` and leaves it at the rate `k (1 - p)`, where
    `p = dV / V` is the volume fraction of the zone, so the number in the zone is binomial with mean `Na p`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the zones, whose value `N` counts their particles.

        Na:
            The number of particles in the apparatus and the zone.

        p:
            The volume fraction of the zone.

        k:
            The rate of exchange.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        Na: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.Na = Na
        self.p = p
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the entries into and exits from the zone.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, N = context, context.get_value(f'{self.target}.N')
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': s.get_value('k') * s.get_value('p') * (s.get_value('Na') - N),
                        'change': {N: 1},
                    },
                },
            ),
            DynamicLaw(jumps={'jump': {'frequency': s.get_value('k') * (1 - s.get_value('p')) * N, 'change': {N: -1}}}),
        ]


class TwoPhaseZoneExchangeSystem(BaseSystem):
    """Independent zones of a two-phase apparatus.

    Each zone exchanges particles with the rest of the apparatus.

    The zones start empty and their numbers of particles settle on the binomial distribution of mean `Na p` and variance
    `Na p (1 - p)`. The system has the numbers `zones.N`.

    Args:
        n_zones:
            The number of independent zones.

        Na:
            The number of particles in the apparatus and a zone.

        p:
            The volume fraction of a zone.

        k:
            The rate of exchange.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Barsky 2020
    """

    _topics = ('jump process', 'binomial', 'fluctuations', 'two-phase flow')

    def __init__(
        self,
        *,
        n_zones: int = 100,
        Na: float = 100.0,
        p: float = 0.1,
        k: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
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
        self.n_zones = n_zones
        self.Na = Na
        self.p = p
        self.k = k

    def _build_system(self) -> System:
        """Return the zones and their exchange of particles."""
        return System(
            self.label,
            components=[
                ZoneElement('zones', n_members=self.n_zones),
                ZoneExchangeInteraction('exchange', target='zones', Na=self.Na, p=self.p, k=self.k),
            ],
        )


SYSTEM = 'two_phase_zone_exchange'

system = TwoPhaseZoneExchangeSystem(n_zones=10, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# Binomial occupation
# -------------------
# Every particle sits in the zone independently with probability `p` once the exchange has relaxed, after a few
# times `1 / k`, so the number of particles in a zone is binomial with mean `Na p = 10` and variance
# `Na p (1 - p) = 9`. Pooled over 2000 zones and the second half of the run, the histogram should match this
# distribution.

run = TwoPhaseZoneExchangeSystem(n_zones=2000, random_state=1).prepare().simulate(horizon=np.arange(21.0))
numbers = run.get_values('zones.N')[10:].ravel()
counts = np.arange(numbers.max() + 2)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(numbers, bins=counts - 0.5, density=True, alpha=0.5, label=f'simulation, variance {numbers.var():.2f}')
ax.plot(counts, stats.binom.pmf(counts, 100, 0.1), 'o-', color='black', label='binomial(100, 0.1), variance 9')
ax.set_xlabel('particles in the zone')
ax.set_ylabel('probability')
ax.set_title('The occupation of a zone is binomial')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the number of particles in a zone settles on the binomial
# mean and variance.

check_system(TwoPhaseZoneExchangeSystem(n_zones=10, random_state=0))
run = TwoPhaseZoneExchangeSystem(n_zones=300, random_state=0).prepare().simulate(horizon=12)
numbers = run.get_values('zones.N')[run.times >= 8]
assert math.isclose(numbers.mean(), 10.0, rel_tol=0.05)
assert math.isclose(numbers.var(), 9.0, rel_tol=0.15)
