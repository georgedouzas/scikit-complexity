"""
# Eigen's quasispecies

Mutations carry a population away from the master sequence and selection pulls it back. Below the error threshold the
two balance in a quasispecies, a stable cloud of mutants around a master sequence that keeps a share `1 - u / sigma`.
Above it the master sequence is lost, the error catastrophe.
"""

# %%
# The example builds `EigenQuasispeciesSystem` with the mutation rate `u = 0.3` below the selective disadvantage
# `sigma = 0.5`, starting from the master sequence alone. The blueprint shows the shares of the master sequence and of
# the first five classes of mutants in one time series view.

import itertools
import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class GenotypeClassElement(Element):
    """Share of a population some number of point mutations from the master sequence.

    Args:
        label:
            The label of the class.

        x:
            The initial share.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x


class MasterSequenceElement(GenotypeClassElement):
    """Share of the population with the fittest genome, in a sharp-peak landscape.

    In the landscape every other genome is less fit.

    The master sequence has fitness 1 and every other genome `1 - sigma`. A genome mutates at one locus with
    probability `u` per generation. The maps of every class hold these parameters of the landscape and read the share
    of the master sequence.

    Args:
        label:
            The label of the class.

        x:
            The initial share.
    """


class EigenQuasispeciesSystem(BaseSystem):
    """The linear chain system of a population around a master sequence.

    It holds the shares of a population at every number of mutations from the master sequence.

    Below the error threshold, `u < sigma`, a quasispecies forms around the master sequence, whose share settles at `x0
    = 1 - u / sigma`. Above it the master sequence is lost, the error catastrophe. Back mutations and multiple mutations
    are neglected, so the chain holds only forward mutations, and the last class collects the far mutants. The system
    has the shares `master.x` and `k1.x` to `k<classes>.x`.

    Args:
        classes:
            The number of classes of mutants after the master sequence.

        u:
            The mutation rate per genome and generation.

        sigma:
            The selective disadvantage of the mutants.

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
        - Eigen 1971
        - Gros 2015
    """

    _topics = ('quasispecies', 'error threshold', 'discrete map', 'mutation', 'selection')

    def __init__(
        self,
        *,
        classes: int = 12,
        u: float = 0.3,
        sigma: float = 0.5,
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
        self.classes = classes
        self.u = u
        self.sigma = sigma

    @staticmethod
    def _get_mean_fitness(master: SimpleNamespace, sigma: Expression) -> Expression:
        """Return the mean fitness of a population around a master sequence.

        The mean fitness is `x0 + (1 - sigma) (1 - x0)`.
        """
        return master.x + (1 - sigma) * (1 - master.x)

    def _replicate_master(self, s: SimpleNamespace) -> Expression:
        """Return the next share of the master sequence, replicated without mutation.

        The share is `x0 (1 - u) / <W>`.
        """
        master = s.target
        return master.x * (1 - s.u) / self._get_mean_fitness(master, s.sigma)

    def _replicate_mutants(self, s: SimpleNamespace, *, first: bool, last: bool) -> list[BaseLaw]:
        """Return the update of the share of a class of mutants.

        The share is `(u W_{k-1} x_{k-1} + kept (1 - sigma) x_k) / <W>`.

        The sources are the class one mutation closer to the master sequence and the master sequence. The fitness of the
        source is 1 for the first class, whose source is the master sequence, and the last class keeps its own mutants.
        """
        source, master = s.source, s.master
        u, sigma = s.u, s.sigma
        source_fitness = 1 if first else 1 - sigma
        kept = 1 if last else 1 - u
        gained = u * source_fitness * source.x + kept * (1 - sigma) * s.target.x
        return [UpdateLaw(s.target.x, gained / self._get_mean_fitness(master, sigma))]

    def _build_system(self) -> System:
        """Return the system of shares of a population around a master sequence."""
        labels = ['master', *(f'k{k}' for k in range(1, self.classes + 1))]
        landscape = {'u': self.u, 'sigma': self.sigma}
        elements = [
            MasterSequenceElement('master', x=1.0),
            *(GenotypeClassElement(label) for label in labels[1:]),
        ]
        selection = Interaction(
            'selection',
            roles={'target': 'master'},
            laws=lambda s: [UpdateLaw(s.target.x, self._replicate_master(s))],
            params=landscape,
        )
        mutations = [
            Interaction(
                f'mutation_{target}',
                roles={'target': target, 'source': source, 'master': 'master'},
                laws=partial(self._replicate_mutants, first=source == 'master', last=target == labels[-1]),
                params=landscape,
            )
            for source, target in itertools.pairwise(labels)
        ]
        interactions = [selection, *mutations]
        return System(self.label, elements=elements, interactions=interactions)


SYSTEM = 'eigen_quasispecies'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
shares = rrb.TimeSeriesView(
    origin='/',
    contents=['/master/**'] + [f'/k{k}/**' for k in range(1, 6)],
    name='shares of the classes',
    defaults=[rr.SeriesLines.from_fields(widths=2.5)],
    axis_x=rrb.TimeAxis(view_range=whole_run),
)
blueprint = rrb.Blueprint(
    shares,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = EigenQuasispeciesSystem(u=0.3, sigma=0.5).prepare().simulate(observers=[observer], horizon=40)

# %%
# The error threshold
# -------------------
# Sweeping the mutation rate, the final share of the master sequence should follow `1 - u / sigma` and vanish at the
# error threshold `u = sigma`.

rates = np.linspace(0.0, 0.7, 15)
shares = [
    EigenQuasispeciesSystem(u=rate, sigma=0.5).prepare().simulate(horizon=200).get_values('master.x')[-1]
    for rate in rates
]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(rates, shares, 'o', label='simulated')
ax.plot(rates, np.clip(1 - rates / 0.5, 0, None), '--', color='black', label='1 - u / sigma')
ax.axvline(0.5, color='grey', linestyle=':', label='error threshold')
ax.set_xlabel('mutation rate u')
ax.set_ylabel('share of the master sequence')
ax.set_title('The master sequence is lost at the error threshold')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the master sequence keeps the share `1 - u / sigma` below
# the error threshold and is lost above it.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with a solver and a seed it does not hold, if given."""
    if solver is not None:
        system.set_params(solver=solver)
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


check_system(EigenQuasispeciesSystem(u=0.3, sigma=0.5))
assert '\nReferences:\n' in str(EigenQuasispeciesSystem.__doc__)
for u, master in [(0.3, 0.4), (0.6, 0.0)]:
    run = _run_until(EigenQuasispeciesSystem(u=u, sigma=0.5), 200, dt=1)
    assert abs(run.get_values('master.x')[-1] - master) <= 1e-3
    total = sum(run.get_values(f'{label}.x')[-1] for label in ['master', *(f'k{k}' for k in range(1, 13))])
    assert abs(total - 1) <= 1e-6
