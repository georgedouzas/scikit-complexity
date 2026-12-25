"""
# Fully biased walk among broad traps

Each row is the landscape of one walker, and the bright part of a row is the stretch of sites the walker has already
crossed. The walkers move only to the right, but a few deep traps hold them for most of the time, so the bright bars
grow in bursts and end at very different lengths.
"""

# %%
# The example builds `BiasedTrapWalkSystem` with 56 walkers, each in its own line of 80 traps whose trapping times
# are distributed as `tau^(-3/2)`, and simulates it for 1495 steps. The observer saves every frame with the default
# blueprint, whose primary view is the lattice of the sites the walkers have visited.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state

ALONG_ROW = Neighborhood('lattice', {'offsets': ((0, 0), (0, -1), (0, 1))})
VISITED = ('image', {'states': ['visited'], 'low': 0.0, 'high': 1.0})


class TrapSiteElement(Element):
    """Site of a line of traps.

    The site holds a walker for its trapping time before the walker hops to the right.

    The walker on a site counts the steps it has spent there with `clock`, and every site keeps a record of whether a
    walker has visited it.

    Args:
        label:
            The label of the site or the lattice of sites.

        occupied:
            Whether a walker is on the site.

        visited:
            Whether a walker has been on the site.

        clock:
            The number of steps the walker has spent on the site.

        space:
            The lattice whose sites hold one site each, or `None` for one site.
    """

    _visual = VISITED

    def __init__(
        self,
        label: str,
        *,
        occupied: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        visited: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        clock: Annotated[object, NN] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.occupied = occupied
        self.visited = visited
        self.clock = clock


class BiasedHopInteraction(Interaction):
    """Hops of walkers that always move to the right out of their traps.

    A walker on a site hops to the next site after `tau` steps there, and only onto a site of positive trapping time,
    so on a lattice that reads `-1` outside its edges a walker on the last site stays there. It is a carrier driven
    through a disordered wire, or a motor protein stalling on a damaged track. The hops hold the trapping time `tau`
    of every site, which the rule reads at the site and its two neighbours along the row.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the lattice of sites.

        tau:
            The trapping time of every site, in the order of the sites of the lattice.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        tau: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.tau = tau

    @staticmethod
    def _hop(*values: Array, **kwargs: object) -> tuple[Array, Array, Array]:
        """Return the occupation, the visits, and the clocks after one step.

        The step is one of fully biased hops out of the traps.
        """
        occupied, left_occupied, _, visited, _, _, clock, left_clock, _, tau, left_tau, right_tau = values
        leaves = (occupied == 1) & (clock + 1 >= tau) & (right_tau > 0)
        arrives = (left_occupied == 1) & (left_clock + 1 >= left_tau)
        stays = (occupied == 1) & ~leaves
        next_occupied = (stays | arrives).astype(float)
        return next_occupied, np.maximum(visited, next_occupied), np.where(stays, clock + 1, 0.0)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops of the walkers on the sites of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        states = (s.occupied, s.visited, s.clock)
        self.laws_ = [
            DynamicLaw(
                target=states,
                update=self._hop,
                update_params={'neighborhood': ALONG_ROW, 'reads': (*states, context.tau)},
                label=self.label,
            ),
        ]


def _get_mean_position(s: SimpleNamespace) -> object:
    """Return the mean distance travelled by the walkers."""
    return s.visits / s.walkers - 1


class BiasedTrapWalkSystem(BaseSystem):
    """Walkers that hop always to the right through quenched traps.

    The trapping times are broadly distributed.

    Every walker moves along its own line of sites and stays `tau_i` steps on site `i` before it hops to site `i + 1`.
    The trapping times are drawn once, as `ceil(tau0 u^(-1 / alpha))` for uniform numbers `u`, so their distribution
    decays as `tau0^alpha / tau^(1 + alpha)`. For `alpha < 1` their mean diverges, the time to cross `N` sites grows as
    `N^(1 / alpha)`, and the displacement grows subdiffusively as `x ~ (t / tau0)^alpha`, with the mean `<x> = (t /
    tau0)^alpha sin(pi alpha) / (pi alpha)` at long times. The walkers start on the first site. The system has the
    lattice `traps` of shape `(n_walkers, n_sites)` and the mean displacement `position`, and the interaction `hops`
    holds the trapping times `hops.tau`.

    Args:
        n_walkers:
            The number of walkers, each in its own landscape.

        n_sites:
            The number of sites of every landscape.

        alpha:
            The exponent of the distribution of trapping times.

        tau0:
            The smallest trapping time.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the trapping times.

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
        - Bertin 2021
        - Bouchaud and Georges 1990
    """

    _topics = ('lattice', 'anomalous diffusion', 'disorder', 'traps', 'subdiffusion')

    def __init__(
        self,
        *,
        n_walkers: int = 100,
        n_sites: int = 300,
        alpha: float = 0.5,
        tau0: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('visits', group='traps', variable='visited', kind='sum'),
            Observable('walkers', group='traps', variable='occupied', kind='sum'),
            Observable('position', _get_mean_position),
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
        self.n_walkers = n_walkers
        self.n_sites = n_sites
        self.alpha = alpha
        self.tau0 = tau0

    def _build_system(self) -> System:
        """Return the lines of traps with the walkers on their first sites."""
        shape = (self.n_walkers, self.n_sites)
        tau = np.ceil(self.tau0 * (1 - check_random_state(self.random_state).random(shape)) ** (-1 / self.alpha))
        start = np.zeros(shape)
        start[:, 0] = 1.0
        traps = TrapSiteElement(
            'traps',
            occupied=start,
            visited=start,
            clock=np.zeros(shape),
            space=LatticeSpace(shape, boundary='fixed', fill=-1.0),
        )
        hops = BiasedHopInteraction('hops', target='traps', tau=tau.ravel())
        return System(self.label, elements=[traps], interactions=[hops])


SYSTEM = 'biased_trap_walk'

system = BiasedTrapWalkSystem(n_walkers=56, n_sites=80, alpha=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 5.0)

# %%
# Subdiffusive displacement
# -------------------------
# The time to cross `N` sites is a sum of `N` trapping times of infinite mean, which grows as `N^(1 / alpha)`, so the
# displacement grows as `t^alpha`. Renewal theory gives the mean displacement `(t / tau0)^alpha sin(pi alpha) /
# (pi alpha)` at long times. The mean displacements of 100 walkers for three exponents should approach these lines, and
# the displacements of the walkers above should spread over a broad range, since a single deep trap stops a walker.

fig, (scaling, spread) = plt.subplots(1, 2, figsize=(10, 4))
for alpha in (0.3, 0.5, 0.7):
    walkers = BiasedTrapWalkSystem(n_walkers=100, n_sites=400, alpha=alpha, random_state=1).prepare()
    trajectory = walkers.set_params(random_state=0).prepare().simulate(horizon=np.arange(301) * 10.0)
    times, position = trajectory.times[1:], trajectory.get_values('position')[1:]
    (line,) = scaling.loglog(times, position, label=f'alpha = {alpha}')
    prediction = times**alpha * np.sin(np.pi * alpha) / (np.pi * alpha)
    scaling.loglog(times, prediction, color=line.get_color(), linestyle='--')
scaling.set_xlabel('time t')
scaling.set_ylabel('mean displacement <x>')
scaling.set_title('Subdiffusion, <x> ~ t^alpha (dashed: renewal theory)')
scaling.legend()
visited = simulation.get_values('traps.visited')[-1].reshape(56, 80)
spread.hist(visited.sum(axis=1) - 1, bins=15)
spread.set_xlabel('displacement at t = 1495')
spread.set_ylabel('number of walkers')
spread.set_title('A broad spread of displacements')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the walkers travel as `t^alpha` with the renewal prefactor.

check_system(BiasedTrapWalkSystem(n_walkers=56, n_sites=80, alpha=0.5, random_state=0))

# Check that walkers among traps of exponent 1/2 travel as t^(1/2) with the renewal prefactor.
alpha = 0.5
trajectory = (
    BiasedTrapWalkSystem(n_walkers=100, n_sites=200, alpha=alpha, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201) * 10)
)
times, position = trajectory.times, trajectory.get_values('position')
late = times >= 50
slope = np.polyfit(np.log(times[late]), np.log(position[late]), 1)[0]
np.testing.assert_allclose(slope, alpha, rtol=0, atol=0.1)
prediction = times[-1] ** alpha * math.sin(math.pi * alpha) / (math.pi * alpha)
np.testing.assert_allclose(position[-1], prediction, rtol=0.2)
