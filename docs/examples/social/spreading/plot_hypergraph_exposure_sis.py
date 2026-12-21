"""
# SIS on hypergraphs with heterogeneous exposure

Participants meet in environments, the hyperedges of a random hypergraph, and an environment gives a susceptible member
a dose that grows with the square of the share of its infected members. With this supralinear kernel the healthy state
stays stable, so a small seed dies out while a large one settles at a high prevalence.
"""

# %%
# A thousand participants share environments of 10, 20, and 30 members, five per participant on average. The run starts
# from 30% infected participants, above the unstable prevalence, and the default blueprint shows the prevalence.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import xgi
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw, hyperedges, reduction, where
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class ParticipantElement(Element):
    """Participant in the environments of a contagion.

    It is susceptible at 0 and infected at 1. The infection and the recovery are an `ExposureInteraction` of the
    hypergraph, which `HypergraphExposureSisSystem` adds.

    Args:
        label:
            The label of the participant or the group.

        infected:
            The initial state, 0 or 1, one per participant or shared.

        space:
            The network with one participant per node, or `None` for one participant.
    """

    _visual = ('sites', {'states': ['infected'], 'low': 0.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        infected: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.infected = infected


class ExposureInteraction(Interaction):
    """Infection of participants by the doses of their environments, and recovery.

    The infected participants are susceptible, and the time is discrete. An environment, a hyperedge, gives each
    susceptible member the dose `rate * rho ** exponent`, where `rho` is the share of the other members that are
    infected, and the doses of the environments of a participant add up to `D`. In every step a susceptible participant
    is infected with probability `1 - exp(-D)`, and an infected one recovers with probability `recovery`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the participants on the network.

        rate:
            The dose of an environment whose other members are all infected.

        exponent:
            The exponent of the infection kernel, sublinear below 1 and supralinear above.

        recovery:
            The probability that an infected participant recovers in a step.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        rate: Annotated[float, RealSet.closed_open(0, oo)] = 0.06,
        exponent: Annotated[float, RealSet.open(0, oo)] = 2.0,
        recovery: Annotated[float, RealSet.closed(0, 1)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate
        self.exponent = exponent
        self.recovery = recovery

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next state of every participant, from the sum of the doses of its environments, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        member = context.target
        others = reduction(member.members.infected, over=member.members) - member.infected
        share = others / (reduction(1, kind='count', over=member.members) - 1)
        dose = hyperedges(context.rate * share**context.exponent)
        exposure = draw('exposure', 'uniform')
        infection = where(exposure < 1 - exp(-dose), 1, 0)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(
                member.infected,
                where(member.infected == 1, where(exposure < context.recovery, 0, 1), infection),
            ),
        ]


class HypergraphExposureSisSystem(BaseSystem):
    """The SIS contagion of St-Onge et al. in the environments of a hypergraph.

    Its kernel is nonlinear. Participants meet in environments, the hyperedges of a random hypergraph. In every step an
    environment gives a susceptible member the dose `rate * rho ** exponent` from the share `rho` of its other members
    that are infected, the member is infected with probability `1 - exp(-D)` of the sum `D` of its doses, and an
    infected participant recovers with probability `recovery`. Heterogeneous exposure times give the power law
    `rho ** exponent` to the infection kernel. With a sublinear or linear kernel the epidemic sets in continuously, and
    with a supralinear kernel, `exponent > 1`, the healthy state stays stable: an endemic state coexists with it above a
    critical rate, so a small seed dies out and a large one persists. In mean field the prevalence `I` is endemic where
    `k rate I ** (exponent - 1) (1 - I) = recovery` for `k` environments per participant.

    The system has the states `participants.infected` and the prevalence `prevalence`.

    Args:
        n_nodes:
            The number of participants.

        sizes:
            The sizes of the environments.

        hyperdegree:
            The mean number of environments of a participant, split evenly over the sizes, whose members are drawn at
            random.

        rate:
            The dose of an environment whose other members are all infected.

        exponent:
            The exponent of the infection kernel.

        recovery:
            The probability of recovery in a step.

        share:
            The share of infected participants at the start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - St-Onge et al. 2021
        - Majhi et al. 2022
    """

    _topics = ('contagion', 'hypergraph', 'exposure', 'bistability')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        sizes: Sequence[int] = (10, 20, 30),
        hyperdegree: float = 5.0,
        rate: float = 0.06,
        exponent: float = 2.0,
        recovery: float = 0.05,
        share: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('prevalence', group='participants', variable='infected'),),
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
        self.n_nodes = n_nodes
        self.sizes = sizes
        self.hyperdegree = hyperdegree
        self.rate = rate
        self.exponent = exponent
        self.recovery = recovery
        self.share = share

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        hypergraph = xgi.Hypergraph()
        hypergraph.add_nodes_from(range(self.n_nodes))
        for size in self.sizes:
            number = round(self.n_nodes * self.hyperdegree / (len(self.sizes) * size))
            hypergraph.add_edges_from(rng.choice(self.n_nodes, size, replace=False).tolist() for _ in range(number))
        infected = (rng.permutation(self.n_nodes) < round(self.share * self.n_nodes)).astype(float)
        participants = ParticipantElement(
            'participants',
            infected=infected,
            space=NetworkSpace(xgi.to_graph(hypergraph), hyperedges=hypergraph),
        )
        exposure = ExposureInteraction(
            'exposure',
            target='participants',
            rate=self.rate,
            exponent=self.exponent,
            recovery=self.recovery,
        )
        return System(self.label, elements=[participants], interactions=[exposure])


SYSTEM = 'hypergraph_exposure_sis'
HYPERDEGREE, RATE, RECOVERY = 5.0, 0.06, 0.05

system = HypergraphExposureSisSystem(share=0.3, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=200)

# %%
# Two stable prevalences
# ----------------------
# In mean field the prevalence `I` is endemic where `k rate I (1 - I) = recovery`, for `k` environments per participant.
# With these parameters the equation has two roots: the higher is stable and the lower separates the runs that die out
# from those that persist.


def prevalence(share):
    """Return the share of infected participants after every step of a run."""
    run = HypergraphExposureSisSystem(share=share, random_state=0).prepare().simulate(horizon=np.arange(201))
    infected = run.get_values('participants.infected')
    return infected.reshape(len(infected), -1).mean(axis=1)


roots = np.roots([1.0, -1.0, RECOVERY / (HYPERDEGREE * RATE)]).real
fig, ax = plt.subplots(figsize=(6, 4))
for share in (0.05, 0.1, 0.3, 0.6):
    ax.plot(prevalence(share), label=f'from {share:.0%} infected')
ax.axhline(roots.max(), color='black', label='stable mean-field root')
ax.axhline(roots.min(), color='black', linestyle=':', label='unstable mean-field root')
ax.set_xlabel('step')
ax.set_ylabel('prevalence')
ax.set_title('A supralinear kernel makes the epidemic bistable')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must. A participant is infected after one step with the
# probability of its doses, with either backend. With the supralinear kernel the epidemic dies out from a small seed
# and persists from a large one, and with a linear kernel both seeds reach one endemic state.


def _configured(system: BaseSystem, **settings: object) -> BaseSystem:
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted and value is not None and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _horizon(until: float, dt: float | None = None) -> float | npt.NDArray[np.float64]:
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system: BaseSystem, until: float, *, dt: float | None = None) -> TrajectoryResult:
    """Return the trajectory of a system prepared and run with a fixed random state."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory: TrajectoryResult, group: str, name: str, frame: int = -1) -> npt.NDArray[np.float64]:
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _prevalence(**settings: object) -> npt.NDArray[np.float64]:
    """Return the share of infected participants at every frame of a run of 400 steps."""
    return (
        _run(HypergraphExposureSisSystem(**settings, random_state=0), 400, dt=1)
        .get_values('participants.infected')
        .mean(axis=1)
    )


check_system(HypergraphExposureSisSystem(share=0.3, random_state=0))

runs = 50
for backend in (NumpyBackend(), NumbaBackend()):
    drawn = HypergraphExposureSisSystem(
        n_nodes=60,
        share=0.4,
        rate=0.3,
        exponent=1.5,
        random_state=2,
        backend=backend,
    ).prepare()
    participants = drawn.system_.elements[0]
    infected = participants.infected
    doses = np.zeros(60)
    for hyperedge in participants.space.prepare().hyperedges_:
        members = list(hyperedge)
        doses[members] += 0.3 * ((infected[members].sum() - infected[members]) / (len(members) - 1)) ** 1.5
    expected = np.where(infected == 1, 0.95, 1 - np.exp(-doses))
    hits = np.zeros(60)
    composed = drawn.system_
    for seed in range(runs):
        hits += (
            composed.set_params(random_state=seed)
            .prepare()
            .simulate(horizon=np.arange(2.0))
            .get_values('participants.infected')[1]
        )
    error = np.sqrt(np.maximum(expected * (1 - expected), 0.01) / runs)
    assert np.all(np.abs(hits / runs - expected) < 4 * error), type(backend).__name__

assert _prevalence(share=0.01)[-1] == 0
assert _prevalence(share=0.5)[-50:].mean() > 0.5
small = _prevalence(share=0.01, exponent=1.0, rate=0.03, sizes=(5, 10, 15))
large = _prevalence(share=0.5, exponent=1.0, rate=0.03, sizes=(5, 10, 15))
assert small[-50:].mean() > 0.4
assert abs(small[-50:].mean() - large[-50:].mean()) < 0.05
