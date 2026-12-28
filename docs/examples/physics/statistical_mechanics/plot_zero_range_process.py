"""
# Zero-range process

Above the critical density `1 / (b - 2)`, the particles of a zero-range process on a ring gather on one site, a
condensate that holds the excess particles while the other sites keep a fluid at the critical density. The space-time
image shows the occupation of the 50 sites over the last 64 frames, one row per frame with the earliest at the top:
one bright column, the condensate, holds about 125 particles while the other sites hold one or two.
"""

# %%
# The example builds `ZeroRangeProcessSystem` on 50 sites at density 3 with `u(n) = 1 + 4 / n`, so the critical
# density is 0.5 and the condensate should hold about `50 (3 - 0.5) = 125` particles. The observer saves every frame
# with the default blueprint, whose primary view is the space-time image of the occupations. The Numba backend runs
# the hops in a compiled loop.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.special import gammaln

from shared.checks import check_system
from shared.physics.driven_particles import ZeroRangeHopInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import shift_member
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state


class ZeroRangeHopsInteraction(Interaction):
    """Hops of one particle from every site of a ring.

    The particle hops to the right at rate `p u(n)` and to the left at rate `q u(n)`.

    The rate depends only on the occupation `n` of the departure site, through `u(n) = 1 + b / n`. Every site moves one
    particle to the site on its right, a jump of the frequency `p u(n)` and the change `{n: -1, n': 1}` with `n'` the
    site on the right, and the site on the right moves one back at the rate `q u(n')`.

    Args:
        label:
            The label of the hops.

        sites:
            The group of sites, in ring order.

        p:
            The rate scale of hops to the right.

        q:
            The rate scale of hops to the left.

        b:
            The strength of the decrease of `u(n)` with the occupation, 0 for a constant rate.
    """

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops of a particle to the site on the right and back.

        Args:
            context:
                The namespace of the sites, the time `t`, and the constants.
        """
        super()._prepare(context)
        n = context.get_value(f'{self.sites}.n')
        right = shift_member(n, 1)
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('p')
                        * ZeroRangeHopInteraction._get_departure_rate(n, context.get_value('b')),
                        'change': {n: -1, right: 1},
                    },
                },
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('q')
                        * ZeroRangeHopInteraction._get_departure_rate(right, context.get_value('b')),
                        'change': {right: -1, n: 1},
                    },
                },
            ),
        ]


class ZeroRangeProcessSystem(BaseSystem):
    """The zero-range process on a ring.

    The process condenses above the critical density `1 / (b - 2)` for `b > 2`.

    A particle leaves a site with `n` particles at rate `u(n) = 1 + b / n`, to the right with weight `p` and to the left
    with weight `q`. The stationary distribution factorizes with the weights `f(n) = prod_k 1 / u(k)`, which decay as
    `n^-b`. Above the critical density a fluid at density `1 / (b - 2)` coexists with one site that holds the excess
    particles. The system has the occupations `sites.n`.

    Args:
        n_sites:
            The number of sites.

        density:
            The number of particles per site.

        b:
            The strength of the decrease of the departure rate with the occupation.

        p:
            The rate scale of hops to the right.

        q:
            The rate scale of hops to the left.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial sites of the particles.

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
        - Evans and Hanney 2005
        - Bertin 2021
    """

    _topics = ('zero-range process', 'condensation', 'nonequilibrium', 'jump process')

    def __init__(
        self,
        *,
        n_sites: int = 50,
        density: float = 3.0,
        b: float = 4.0,
        p: float = 1.0,
        q: float = 0.0,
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
        self.n_sites = n_sites
        self.density = density
        self.b = b
        self.p = p
        self.q = q

    @staticmethod
    def _scatter(n_particles: int, n_sites: int, random_state: int | np.random.Generator | None) -> Array:
        """Return the occupations of sites that received a number of particles.

        The particles arrive one at a time on random sites.
        """
        sites = check_random_state(random_state).integers(0, n_sites, n_particles)
        return np.bincount(sites, minlength=n_sites).astype(float)

    def _build_system(self) -> System:
        """Return the zero-range process on a ring, with the particles scattered on random sites, run on Numba."""
        occupations = self._scatter(round(self.density * self.n_sites), self.n_sites, self.random_state)
        return System(
            self.label,
            components=[
                Element('sites', values={'n': occupations}, space=LatticeSpace(self.n_sites)),
                ZeroRangeHopsInteraction('hops', sites='sites', p=self.p, q=self.q, b=self.b),
            ],
            backend=NumbaBackend(),
        )


SYSTEM = 'zero_range_process'

system = ZeroRangeProcessSystem(n_sites=50, density=3.0, b=4.0, backend=NumbaBackend(), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251) * 12.0)

# %%
# Condensate and fluid
# --------------------
# The stationary weights of one site are `f(n) = prod_(k <= n) 1 / u(k) = n! b! / (n + b)!`, which decay as `n^-b`.
# At the critical point the fluid sites follow `p(n) = f(n) / sum_n f(n)`, of mean `1 / (b - 2)`. The occupations of
# all sites but the largest, after the condensate forms, should follow this law, and the largest occupation should
# approach `L (rho - rho_c) = 125`.

occupations = trajectory.get_values('sites.n')
settled = np.sort(occupations[100:], axis=1)[:, :-1].ravel()
counts = np.arange(0, 12)
weights = np.exp(gammaln(counts + 1) + gammaln(5) - gammaln(counts + 5))
measured = np.array([(settled == count).mean() for count in counts])
fig, (growth, fluid) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(trajectory.times, occupations.max(axis=1), label='largest site')
growth.axhline(125, color='black', linestyle='--', label='L (rho - rho_c)')
growth.set_xlabel('time')
growth.set_ylabel('particles')
growth.set_title('Growth of the condensate')
growth.legend()
fluid.semilogy(counts, measured, 'o', label='fluid sites')
fluid.semilogy(counts, weights / weights.sum(), color='black', label='f(n) / sum f')
fluid.set_xlabel('occupation n')
fluid.set_ylabel('probability')
fluid.set_title('The fluid stays at the critical density')
fluid.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Above the critical density `1 / (b - 2)` one site holds the
# excess particles, and below it no site does.

check_system(ZeroRangeProcessSystem(n_sites=50, density=3.0, b=4.0, backend=NumbaBackend(), random_state=0))
for density in (3.0, 0.25):
    sites = ZeroRangeProcessSystem(n_sites=50, density=density, b=4.0, backend=NumbaBackend(), random_state=0)
    occupations = sites.prepare().simulate(horizon=np.arange(201) * 100).get_values('sites.n')[50:]
    assert (occupations.sum(axis=1) == round(density * 50)).all()
    largest = occupations.max(axis=1).mean()
    if density > 0.5:
        assert abs(largest - 50 * (density - 0.5)) < 20
    else:
        assert largest < 8
