"""
# Asymmetric simple exclusion process

Particles enter an empty line of 100 sites at rate `alpha = 0.3` and leave at rate `gamma = 0.7`, so the line fills
to the low density `alpha` set by the entry, with a current `alpha (1 - alpha)`. The space-time image shows the
occupations over the last 100 frames, one row per frame with the earliest at the top: particles and small
clusters stream to the right along diagonal tracks, at low density.
"""

# %%
# The example builds `ASEPSystem` with forward hops at rate 1 and no backward hops. The observer saves
# every frame with the default blueprint, whose primary view is the space-time image of the occupations. The Numba
# backend runs the hops in a compiled loop.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.driven_particles import ReservoirInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import shift_member
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state


class ExclusionHopsInteraction(Interaction):
    """Hops of a particle from every site of a line to an empty neighbour.

    The particle hops to the right at rate `p` and to the left at `q`.

    No particle hops past the ends of the line, where the site on the right reads as full. Every site moves one
    particle to the site on its right, a jump of the frequency `p n (1 - n')` and the change `{n: -1, n': 1}` with `n'`
    the site on the right, and back.

    Args:
        label:
            The label of the hops.

        sites:
            The group of sites, in line order.

        p:
            The rate of hops to the right.

        q:
            The rate of hops to the left.
    """

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.p = p
        self.q = q

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops of a particle to the empty site on the right and back.

        Args:
            context:
                The namespace of the sites, the time `t`, and the constants.
        """
        super()._prepare(context)
        n = context.get_value(f'{self.sites}.n')
        right = shift_member(n, 1, boundary='fixed')
        full = shift_member(n, 1, boundary='fixed', fill=1.0)
        self.laws_ = [
            DynamicLaw(
                jumps={'jump': {'frequency': context.get_value('p') * n * (1 - full), 'change': {n: -1, right: 1}}},
            ),
            DynamicLaw(
                jumps={'jump': {'frequency': context.get_value('q') * right * (1 - n), 'change': {right: -1, n: 1}}},
            ),
        ]


class ASEPSystem(BaseSystem):
    """The asymmetric simple exclusion process on an open line, in continuous time.

    A particle hops to the empty right neighbour at rate `p` and to the empty left neighbour at rate `q`, enters the
    empty first site at rate `alpha`, and leaves the last site at rate `gamma`, the exit rate that Bertin writes `gamma`
    and others write `beta`. For `p = 1` and `q = 0` the current is `alpha (1 - alpha)` in the low-density phase `alpha
    < 1/2, gamma > alpha`, `gamma (1 - gamma)` in the high-density phase `gamma < 1/2, gamma < alpha`, and `1/4` in the
    maximal-current phase `alpha, gamma > 1/2`. The system has the occupations `lane.n`.

    Args:
        n_sites:
            The number of sites.

        alpha:
            The entry rate.

        gamma:
            The exit rate.

        p:
            The rate of hops to the right.

        q:
            The rate of hops to the left.

        density:
            The initial fraction of occupied sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial occupations.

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
        - Derrida, Evans, Hakim, and Pasquier 1993
        - Bertin 2021
    """

    _topics = ('exclusion', 'nonequilibrium', 'phase transition', 'traffic', 'jump process')
    backend = NumbaBackend()

    def __init__(
        self,
        *,
        n_sites: int = 100,
        alpha: float = 0.3,
        gamma: float = 0.7,
        p: float = 1.0,
        q: float = 0.0,
        density: float = 0.0,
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
        self.alpha = alpha
        self.gamma = gamma
        self.p = p
        self.q = q
        self.density = density

    def _build_system(self) -> System:
        """Return the asymmetric simple exclusion process on an open line, in continuous time."""
        occupied = (check_random_state(self.random_state).random(self.n_sites) < self.density).astype(float)
        lane = Element('lane', values={'n': occupied}, space=LatticeSpace(self.n_sites, boundary='fixed'))
        interactions = [
            ExclusionHopsInteraction('hops', sites='lane', p=self.p, q=self.q),
            ReservoirInteraction('entry', sites=('lane[0]',), inflow=self.alpha, exclusion=True),
            ReservoirInteraction('exit', sites=(f'lane[{self.n_sites - 1}]',), outflow=self.gamma, exclusion=True),
        ]
        return System(self.label, components=[lane, *interactions])


SYSTEM = 'asep'

system = ASEPSystem(n_sites=100, alpha=0.3, gamma=0.7, backend=NumbaBackend(), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251.0))

# %%
# Density profiles and currents of the three phases
# -------------------------------------------------
# For `p = 1` and `q = 0` the phase diagram of Bertin's figure 3.6 has a low-density phase with bulk density `alpha`
# and current `alpha (1 - alpha)`, a high-density phase with bulk density `1 - gamma` and current `gamma (1 - gamma)`,
# and a maximal-current phase with bulk density `1/2` and current `1/4`. The time-averaged profiles should be flat at
# these densities away from the ends, and the measured current `gamma <n_L>` should match the predicted one.

phases = {'low density': (0.3, 0.7), 'high density': (0.7, 0.3), 'maximal current': (0.8, 0.8)}
fig, (profiles, currents) = plt.subplots(1, 2, figsize=(10, 4))
for index, (name, (alpha, gamma)) in enumerate(phases.items()):
    run = (
        ASEPSystem(alpha=alpha, gamma=gamma, backend=NumbaBackend(), random_state=0)
        .prepare()
        .simulate(horizon=np.arange(2001) * 2)
    )
    lane = run.get_values('lane.n')[250:]
    predicted = 0.25 if min(alpha, gamma) > 0.5 else min(alpha, gamma) * (1 - min(alpha, gamma))
    profiles.plot(lane.mean(axis=0), label=f'{name}, alpha = {alpha}, gamma = {gamma}')
    currents.bar(index - 0.2, gamma * lane[:, -1].mean(), width=0.4, color='tab:blue')
    currents.bar(index + 0.2, predicted, width=0.4, color='gray')
profiles.set_xlabel('site')
profiles.set_ylabel('mean occupation')
profiles.set_title('Density profiles of the three phases')
profiles.set_ylim(0, 1.1)
profiles.legend(loc='upper center', fontsize='small')
currents.set_xticks(range(3), list(phases))
currents.set_ylabel('current')
currents.set_title('Measured (blue) and predicted (gray) currents')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the current and the bulk density take their values in the
# low-density, high-density, and maximal-current phases.

check_system(ASEPSystem(n_sites=100, alpha=0.3, gamma=0.7, backend=NumbaBackend(), random_state=0))
for alpha, gamma, current, bulk in [(0.2, 0.7, 0.16, 0.2), (0.7, 0.2, 0.16, 0.8), (0.8, 0.8, 0.25, 0.5)]:
    lane = ASEPSystem(n_sites=100, alpha=alpha, gamma=gamma, backend=NumbaBackend(), random_state=0).prepare()
    occupations = lane.simulate(horizon=np.arange(2001) * 2).get_values('lane.n')[250:]
    assert abs(gamma * occupations[:, -1].mean() - current) < 0.02
    assert abs(occupations[:, 40:60].mean() - bulk) < 0.05
