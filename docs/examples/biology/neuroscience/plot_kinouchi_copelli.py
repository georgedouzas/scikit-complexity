"""
# Kinouchi-Copelli excitable network

A thousand excitable elements on a random network excite their quiescent neighbours with a probability set by the
branching ratio, the mean number of elements one excitation excites. At the critical branching ratio of 1, a weak
external stimulus sets off avalanches of every size, which neither die out at once nor sustain themselves. The view
shows the fraction of excited elements over time, rising in irregular bursts of very different heights.
"""

# %%
# The example builds `KinouchiCopelliSystem` on an Erdős-Rényi graph of 1000 nodes with mean degree 10, at the branching
# ratio `sigma = 1`, with 5 states per cycle, every element quiescent at the start, and a weak stimulus of rate
# `r = 0.002` per step, so about two elements per step are excited from outside. The blueprint shows the standard
# observable `activity`, the fraction of excited elements, over the whole run of 280 steps.

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, SR, exp

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.laws.utils import (
    draw,
    neighbors,
    where,
)
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import AnyArray, Observable, check_random_state

EXCITED = 1


class ExcitableElement(Element):
    """Cyclic excitable element of the Kinouchi-Copelli network.

    The element is quiescent at 0, excited at 1, and refractory up to `m - 1`.

    Transitions move its phase every step. A quiescent element is excited by the external stimulus with probability
    `1 - exp(-r)`, where `r` is the stimulus rate per step, or by each excited neighbour with the transmission
    probability `p`, both parameters of the excitation, so it stays quiescent with probability `exp(-r) (1 - p)^n`
    when `n` neighbours are excited. An excited or refractory element moves to the next state, and the last refractory
    state returns to quiescence.

    Args:
        label:
            The label of the element or the site group.

        phase:
            The initial state, 0 for quiescent, 1 for excited, and 2 to `n_states - 1` for refractory.

        space:
            The space whose sites hold one member each, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        phase: Annotated[float, NN] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.phase = phase


def _get_excited_fraction(phases: AnyArray) -> float:
    """Return the fraction of elements that are excited."""
    return float(np.mean(np.asarray(phases) == EXCITED))


class KinouchiCopelliSystem(BaseSystem):
    """The Kinouchi-Copelli network of excitable elements.

    Its dynamic range peaks at the critical point.

    Every element excites each quiescent neighbour with the transmission probability `p = sigma / K`, where `K` is the
    mean degree of the graph, so `sigma` is the branching ratio, the mean number of elements one excitation excites.
    Below `sigma = 1` activity dies out without a stimulus, and above it activity sustains itself. The response, the
    mean firing rate against the stimulus rate, spans the most decades of stimulus at `sigma = 1`. The system has the
    states `neurons.phase`, one value per node. Its standard observable `activity` is the fraction of excited elements,
    the firing rate per step.

    Args:
        graph:
            The NetworkX graph, or `None` for an Erdős-Rényi graph of `n_nodes` nodes with mean degree 10.

        n_nodes:
            The number of nodes of the default graph.

        sigma:
            The branching ratio.

        stimulus:
            The rate `r` of the external stimulus per step, which excites a quiescent element with probability
            `1 - exp(-r)`.

        n_states:
            The number of states of the cycle, one quiescent, one excited, and `n_states - 2` refractory.

        excited:
            The initial fraction of excited elements, with the others quiescent, or `None` for states drawn uniformly
            over the cycle.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the default graph and of the initial states.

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
        - Kinouchi and Copelli 2006
        - Larremore et al. 2011
    """

    _topics = ('excitable', 'network', 'criticality', 'dynamic range', 'stochastic')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        n_nodes: int = 1000,
        sigma: float = 1.0,
        stimulus: float = 0.0,
        n_states: int = 5,
        excited: float | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('activity', group='neurons', variable='phase', kind=_get_excited_fraction),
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
        self.graph = graph
        self.n_nodes = n_nodes
        self.sigma = sigma
        self.stimulus = stimulus
        self.n_states = n_states
        self.excited = excited

    @staticmethod
    def _get_excitation(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the excitation of a quiescent element in a step.

        The stimulus or an excited neighbour excites it.
        """
        phase = s.target.phase
        excited = neighbors(where(s.target.other.phase == EXCITED, 1, 0))
        probability = 1 - exp(-s.stimulus) * (1 - s.p) ** excited
        moves = draw('transition_excitation', 'uniform') < probability
        return [
            DynamicLaw(
                target=phase,
                update=where(phase == 0, where(moves, EXCITED, 0), phase),
                update_params={'source': 0},
            ),
        ]

    @staticmethod
    def _get_cycle(n_states: int) -> list[Interaction]:
        """Return the moves of an excited or refractory element to the next state.

        The element moves to the next state of its cycle, and the last state moves to rest.
        """
        return [
            Interaction(
                f'cycle_{phase}',
                roles={'target': 'neurons'},
                laws=partial(KinouchiCopelliSystem._get_move, source=phase, destination=(phase + 1) % n_states),
            )
            for phase in range(EXCITED, n_states)
        ]

    @staticmethod
    def _get_move(s: SimpleNamespace, *, source: int, destination: int) -> list[BaseTerm]:
        """Return the move of an element from one state of its cycle to the next."""
        phase = s.target.phase
        return [
            DynamicLaw(
                target=phase,
                update=where(phase == source, where(SR(1), destination, source), phase),
                update_params={'source': source},
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the Kinouchi-Copelli network of excitable elements."""
        graph = self.graph
        rng = check_random_state(self.random_state)
        graph = (
            nx.gnp_random_graph(self.n_nodes, 10 / (self.n_nodes - 1), seed=int(rng.integers(2**31)))
            if graph is None
            else graph
        )
        size = graph.number_of_nodes()
        degree = 2 * graph.number_of_edges() / size
        phase = (
            rng.integers(0, self.n_states, size=size).astype(float)
            if self.excited is None
            else (rng.random(size) < self.excited).astype(float)
        )
        neurons = ExcitableElement(
            'neurons',
            phase=phase,
            space=NetworkSpace(graph),
        )
        excitation = Interaction(
            'excitation',
            roles={'target': 'neurons'},
            laws=self._get_excitation,
            params={'p': self.sigma / degree, 'stimulus': self.stimulus},
        )
        return System(
            self.label,
            elements=[neurons],
            interactions=[excitation, *self._get_cycle(self.n_states)],
        )


SYSTEM = 'kinouchi_copelli'

graph = nx.gnp_random_graph(1000, 10 / 999, seed=0)
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/activity', name='excited fraction', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    KinouchiCopelliSystem(graph=graph, sigma=1.0, stimulus=0.002, excited=0.0, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=280)
)

# %%
# Response curves and the dynamic range
# -------------------------------------
# The response `F` is the mean firing rate, the fraction of excited elements per step, against the stimulus rate `r`.
# Its dynamic range `10 log10(r_0.9 / r_0.1)` is the number of decibels of stimulus between 10% and 90% of the span of
# the response. Kinouchi and Copelli (2006) found that it peaks at the critical branching ratio 1: below it, weak
# stimuli are not amplified, and above it, self-sustained activity masks them. The curve at `sigma = 1` should rise
# from the weakest stimuli, and the dynamic range should peak at `sigma = 1`.

rates = np.logspace(-5, 1, 13)
sigmas = (0.6, 0.8, 1.0, 1.2, 1.4)
responses = {}
for sigma in sigmas:
    responses[sigma] = []
    for rate in rates:
        run = (
            KinouchiCopelliSystem(graph=graph, sigma=sigma, stimulus=rate, random_state=0)
            .prepare()
            .simulate(horizon=600)
        )
        responses[sigma].append((run.get_values('neurons.phase')[100:] == 1).mean())


def dynamic_range(response):
    """Return the dynamic range of a response curve in decibels."""
    response = np.maximum.accumulate(response)
    low, high = response[0], response[-1]
    r_10, r_90 = (np.exp(np.interp(low + share * (high - low), response, np.log(rates))) for share in (0.1, 0.9))
    return 10 * np.log10(r_90 / r_10)


fig, (curves, ranges) = plt.subplots(1, 2, figsize=(10, 4))
for sigma in (0.6, 1.0, 1.4):
    fired = np.array(responses[sigma]) > 0
    curves.loglog(rates[fired], np.array(responses[sigma])[fired], 'o-', markersize=3, label=f'sigma = {sigma}')
curves.set_xlabel('stimulus rate r (per step)')
curves.set_ylabel('response F (excited fraction per step)')
curves.set_title('Response curves')
curves.legend()
ranges.plot(sigmas, [dynamic_range(responses[sigma]) for sigma in sigmas], 'o-')
ranges.axvline(1.0, color='gray', linewidth=0.8, linestyle='--')
ranges.set_xlabel('branching ratio sigma')
ranges.set_ylabel('dynamic range (dB)')
ranges.set_title('The dynamic range peaks at sigma = 1')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the activity dies out below a branching ratio of 1 and sustains
# itself above, and the dynamic range of the response peaks at 1.


def _dynamic_range(rates, response):
    """Return the dynamic range in dB of a response curve, `10 log10(r_0.9 / r_0.1)`."""
    response = np.maximum.accumulate(response)
    low, high = response[0], response[-1]
    stimulus = [np.exp(np.interp(low + share * (high - low), response, np.log(rates))) for share in (0.1, 0.9)]
    return 10 * np.log10(stimulus[1] / stimulus[0])


check_system(KinouchiCopelliSystem(graph=graph, sigma=1.0, stimulus=0.002, excited=0.0, random_state=0))

test_graph = nx.gnp_random_graph(2000, 10 / 1999, seed=0)
for sigma, persists in ((0.8, False), (1.5, True)):
    run = (
        KinouchiCopelliSystem(graph=test_graph, sigma=sigma, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(301.0))
    )
    assert (run.get_values('neurons.phase')[-50:] == 1).any() == persists

test_rates = np.logspace(-5, 1, 16)
test_sigmas = (0.5, 0.75, 1.0, 1.25, 1.5)
test_ranges = []
for sigma in test_sigmas:
    response = []
    for rate in test_rates:
        system = KinouchiCopelliSystem(graph=test_graph, sigma=sigma, stimulus=rate, random_state=0).prepare().system_
        run = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(1001.0))
        response.append((run.get_values('neurons.phase')[200:] == 1).mean())
    test_ranges.append(_dynamic_range(test_rates, np.array(response)))
assert test_sigmas[int(np.argmax(test_ranges))] == 1.0
assert min(test_ranges[2] - test_ranges[1], test_ranges[2] - test_ranges[3]) > 1.0
