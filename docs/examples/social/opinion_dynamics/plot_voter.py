"""
# Voter

Starting from random opinions on a square lattice, each voter copies the opinion of a random neighbour. Agreement
spreads locally, so the opinions coarsen into growing domains of purple and yellow voters. Contrarians keep the vote
contested, and a network whose disagreeing edges rewire splits into groups of one opinion.
"""

# %%
# The voters sit on the nodes of a 20 by 20 lattice. The nodes keep their lattice coordinates as their `pos`
# attribute, so the graph view draws them on the lattice. The blueprint gives the graph view a grey background, on
# which both opinions show.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system, expect_error
from shared.social.opinion_dynamics import ACTIVITY, REWIRING, SMALLEST_DEGREE, CoevolvingVoterElement, get_coevolving
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw, neighbors, where
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state

UPDATES = ('random-sequential', 'single')
NETWORKS = ('fixed', 'coevolving')


class VoterView(AgentViewProtocol, Protocol):
    """View of a voter of the voter system.

    Its states are attributes.
    """

    opinion: float


class VoterElement(Element):
    """Voter of the voter system on a network.

    It holds a binary opinion, and the voting holds whether it is a contrarian.

    Args:
        label:
            The label of the voter or group.

        opinion:
            The initial opinion, 0 or 1.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class VotingInteraction(Interaction):
    """Voting of the voter system on a network.

    With a threshold of 0 a voter adopts the opinion of a random neighbour. With a positive threshold it adopts the
    opinion opposite to its own when the share of neighbours that hold it exceeds the threshold, so a threshold of 0.5
    gives the majority rule. A contrarian adopts the opposite of what it would otherwise adopt. Under the update
    `'random-sequential'` every voter updates once per step, one after the other in a new random order, each reading the
    opinions the voters before it set. Under `'single'` one voter drawn uniformly updates per step, so a step is one
    update. A voter without a neighbouring voter keeps its opinion.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of voters.

        threshold:
            The share of disagreeing neighbours above which a voter changes its opinion, or 0 to copy a random
            neighbour.

        update:
            `'random-sequential'` for a sweep of every voter per step, or `'single'` for one voter drawn per step.

        contrarian:
            Whether every voter is a contrarian, 1, or not, 0.

    Raises:
        ValidationError:
            The update is unknown or the threshold is negative.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        threshold: float = 0.0,
        update: str = 'random-sequential',
        contrarian: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.threshold = threshold
        self.update = update
        self.contrarian = contrarian

    def _check(self) -> None:
        """Raise an error for an unknown update or a negative threshold.

        Raises:
            ValidationError:
                The update is neither `'random-sequential'` nor `'single'`, or the threshold is negative.
        """
        super()._check()
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r} of {self.label}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)
        if self.threshold < 0:
            error_msg = f'The threshold of {self.label} must not be negative, not {self.threshold!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of the voters, by the update, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._update)]

    def _update(self, system: SystemView) -> None:
        """Set the opinion of one uniformly drawn voter, or of every voter in turn.

        Every voter is updated one after the other in a new random order.
        """
        agents = cast(list[VoterView], system.get_agents('target'))
        if self.update == 'single':
            agent = agents[int(system.random_state.integers(len(agents)))]
            agent.opinion = float(self._get_opinion(agent, system))
            return
        for index in system.random_state.permutation(len(agents)):
            agent = agents[int(index)]
            if agent.alive:
                agent.opinion = float(self._get_opinion(agent, system))

    def _get_choice(self, agent: VoterView, neighbors: list[VoterView], system: SystemViewProtocol) -> float:
        """Return the opinion a voter that conforms would take."""
        if self.threshold <= 0:
            return float(neighbors[int(system.random_state.integers(len(neighbors)))].opinion)
        disagreeing = sum(neighbor.opinion != agent.opinion for neighbor in neighbors) / len(neighbors)
        return float(1 - agent.opinion) if disagreeing > self.threshold else float(agent.opinion)

    def _get_opinion(self, agent: VoterView, system: SystemViewProtocol) -> float:
        """Return the opinion the voter adopts, inverted for a contrarian.

        Without a neighbouring voter, it is the voter's own.
        """
        neighbors = cast(list[VoterView], [item for item in agent.get_neighbors() if item.group == agent.group])
        if not neighbors:
            return float(agent.opinion)
        choice = self._get_choice(agent, neighbors, system)
        return 1 - choice if system.get_parameter('contrarian', agent) else choice


class VoterSystem(BaseSystem):
    """A voter system with one voter per node of a network.

    On a fixed network, `network='fixed'`, every voter adopts the opinion of a random neighbour once per step under the
    default update `'random-sequential'`, in a new random order. Under `'single'` one voter drawn uniformly adopts it
    per step, so a step is one update and the magnetisation weighted by degree is a martingale, which makes the chance
    of consensus at opinion 1 equal to its initial value. A positive `threshold` makes threshold voters, which change
    their opinion when the share of disagreeing neighbours exceeds it, 0.5 for the majority rule, and `contrarians` is
    the share of voters that adopt the opposite of what they would otherwise adopt.

    On a coevolving network, `network='coevolving'`, every voter is active with probability `activity` per step and
    picks a random neighbour. When the neighbour disagrees, the voter copies its opinion with probability
    `1 - rewiring`, and otherwise moves the edge to a random voter who agrees with it. Below a critical rewiring
    probability, near 0.38 for mean degree 4, the network stays connected and discordant edges survive for long times,
    and above it the network splits into components of one opinion. The system then also has the group `ties` and the
    interactions `separation_*`.

    The system has the group `voters`, whose opinions are the state `voters.opinion` in node order, so
    the start data `prepare({'voters.opinion': x0})` starts them from chosen opinions in place of the drawn ones.

    Args:
        graph:
            The NetworkX graph, or `None` for an Erdős-Rényi graph of `n_voters` nodes and mean degree `mean_degree`.

        n_voters:
            The number of voters of the graph built when `graph` is `None`.

        mean_degree:
            The mean degree of the graph built when `graph` is `None`.

        share:
            The share of voters with opinion 1.

        network:
            `'fixed'` for a network that never changes, or `'coevolving'` for one whose discordant edges rewire.

        threshold:
            The share of disagreeing neighbours above which a voter changes its opinion, or 0 to copy a random
            neighbour. Only a fixed network takes a positive one.

        contrarians:
            The share of voters that are contrarians. Only a fixed network takes a positive one.

        update:
            `'random-sequential'` for a sweep of every voter per step, or `'single'` for one voter drawn per step. Only
            a fixed network takes `'single'`.

        rewiring:
            The probability that an active voter with a discordant neighbour rewires instead of copying, or `None` for
            0.3. Only a coevolving network takes one.

        activity:
            The probability that a voter acts in a step, or `None` for 0.5. Only a coevolving network takes one.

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

    Raises:
        ValidationError:
            The network or the update is unknown, a share or a probability lies outside `[0, 1]`, or a setting does not
            apply to the network.

    References:
        - Holley and Liggett 1975
        - Galam 2004
        - Holme and Newman 2006
        - Vazquez, Eguíluz, and San Miguel 2008
        - Thurner, Hanel, and Klimek 2018
    """

    _topics = ('opinion', 'agents', 'network', 'voting', 'contrarians', 'adaptive network', 'rewiring')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        n_voters: int = 50,
        mean_degree: float = 4.0,
        share: float = 0.5,
        network: str = 'fixed',
        threshold: float = 0.0,
        contrarians: float = 0.0,
        update: str = 'random-sequential',
        rewiring: float | None = None,
        activity: float | None = None,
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
        self.graph = graph
        self.n_voters = n_voters
        self.mean_degree = mean_degree
        self.share = share
        self.network = network
        self.threshold = threshold
        self.contrarians = contrarians
        self.update = update
        self.rewiring = rewiring
        self.activity = activity

    def _check(self) -> None:
        """Raise an error for an unknown option, a share out of range, or a setting the network does not take.

        Raises:
            ValidationError:
                The network or the update is unknown, a share or a probability lies outside `[0, 1]`, the threshold is
                negative, or a setting does not apply to the network.
        """
        super()._check()
        name = type(self).__name__
        for option, value, allowed in (('network', self.network, NETWORKS), ('update', self.update, UPDATES)):
            if value not in allowed:
                error_msg = f'Unknown {option} {value!r} of {name}. Use one of {", ".join(allowed)}.'
                raise ValidationError(error_msg)
        shares = (
            ('share', self.share),
            ('contrarians', self.contrarians),
            ('rewiring', self.rewiring),
            ('activity', self.activity),
        )
        for parameter, share in shares:
            if share is not None and not 0 <= share <= 1:
                error_msg = f'The {parameter} of {name} must lie in [0, 1], not {share!r}.'
                raise ValidationError(error_msg)
        if self.threshold < 0:
            error_msg = f'The threshold of {name} must not be negative, not {self.threshold!r}.'
            raise ValidationError(error_msg)
        if self.network == 'fixed' and (self.rewiring is not None or self.activity is not None):
            error_msg = f"The rewiring and the activity of {name} need a coevolving network. Give network='coevolving'."
            raise ValidationError(error_msg)
        if self.network == 'coevolving' and (self.threshold or self.contrarians or self.update != UPDATES[0]):
            error_msg = (
                f'The threshold, the contrarians and the update of {name} need a fixed network. '
                "Give network='fixed'."
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _copy_discordant(namespace: SimpleNamespace) -> object:
        """Return the opinion of a voter after it copies a random discordant neighbour.

        It copies with its probability.
        """
        voter = namespace.target
        discordant = neighbors(abs(voter.other.opinion - voter.opinion))
        copying = namespace.activity * (1 - namespace.rewiring) * discordant / (neighbors(1) + SMALLEST_DEGREE)
        return where(draw('u', 'uniform') < copying, 1 - voter.opinion, voter.opinion)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        graph = self.graph
        if graph is None:
            graph = nx.gnp_random_graph(self.n_voters, self.mean_degree / (self.n_voters - 1), seed=rng)
        size = nx.number_of_nodes(graph)
        opinions = (rng.random(size) < self.share).astype(float)
        if self.network == 'coevolving':
            rewiring = REWIRING if self.rewiring is None else self.rewiring
            activity = ACTIVITY if self.activity is None else self.activity
            copying = Interaction(
                'copying',
                roles={'target': 'voters'},
                params={'activity': activity, 'rewiring': rewiring},
                laws=lambda s: [UpdateLaw(s.target.opinion, self._copy_discordant(s))],
            )
            return get_coevolving(
                self.label,
                CoevolvingVoterElement,
                NetworkSpace(graph),
                opinions,
                copying,
                activity=activity,
                rewiring=rewiring,
            )
        voters = VoterElement('voters', opinion=opinions, n_members=size)
        voting = VotingInteraction(
            'voting',
            target='voters',
            threshold=self.threshold,
            update=self.update,
            contrarian=(rng.random(size) < self.contrarians).astype(float),
        )
        return System(self.label, elements=[voters], interactions=[voting], space=NetworkSpace(graph))


SYSTEM = 'voter'
STEPS = 100

lattice = nx.convert_node_labels_to_integers(nx.grid_2d_graph(20, 20), label_attribute='pos')
system = VoterSystem(graph=lattice, random_state=0)
blueprint = rrb.Blueprint(
    rrb.GraphView(origin='/voters', name='voters', background=rrb.archetypes.GraphBackground(color=[110, 110, 110])),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(observers=[observer], horizon=60)

# %%
# Magnetization and interface density
# -----------------------------------
# The voter system conserves the mean opinion on average, so the fraction of voters with opinion 1 should wander
# around its initial value. On a square lattice the share of edges joining voters who disagree, the interface
# density, should decay slowly as the domains coarsen.

edges = np.array(lattice.edges)
fractions, interfaces = [], []
for frame in range(len(trajectory.times)):
    voters = trajectory.get_agents('voters', frame)
    opinion = np.empty(len(voters.ids))
    opinion[np.ravel(voters.locations).astype(int)] = voters.values['opinion']
    fractions.append(opinion.mean())
    interfaces.append(np.mean(opinion[edges[:, 0]] != opinion[edges[:, 1]]))
fig, (share, interface) = plt.subplots(1, 2, figsize=(10, 4))
share.plot(trajectory.times, fractions)
share.set_ylim(0, 1)
share.set_xlabel('step')
share.set_ylabel('fraction with opinion 1')
share.set_title('The mean opinion is conserved on average')
interface.loglog(trajectory.times[1:], interfaces[1:])
interface.set_xlabel('step')
interface.set_ylabel('interface density')
interface.set_title('Domains coarsen')
fig.tight_layout()
plt.show()

# %%
# Threshold voters and contrarians
# --------------------------------
# Threshold voters follow a large enough opposing share of their neighbours, and contrarians do the opposite of what
# the others would do. Two hundred voters sit on a random network with eight neighbours on average, 60 percent of
# them start with opinion 1, and they follow the majority rule, `threshold = 0.5`. The magnetization `m = 2 x - 1`,
# with `x` the share of opinion 1, measures the majority. Without contrarians the majority rule should drive `|m|` to 1
# within a few steps. Contrarians should keep it below 1, and as their share grows the stationary `|m|` should fall
# towards the small value of a disordered vote, so that the vote ends contested whatever the initial majority.

graph = nx.gnp_random_graph(200, 8 / 199, seed=0)


def magnetization(contrarians, seed, steps=STEPS):
    """Return the magnetization after every step of a run."""
    system = VoterSystem(graph=graph, threshold=0.5, contrarians=contrarians, share=0.6, random_state=seed)
    trajectory = system.prepare().simulate(horizon=steps)
    return np.array(
        [2 * trajectory.get_agents('voters', frame).values['opinion'].mean() - 1 for frame in range(steps + 1)],
    )


shares = np.linspace(0.0, 0.5, 11)
fig, (series, sweep) = plt.subplots(1, 2, figsize=(10, 4))
for index, contrarians in enumerate((0.0, 0.1, 0.3)):
    series.plot(magnetization(contrarians, 0), color=f'C{index}', label=f'{contrarians:.0%} contrarians')
series.set_xlabel('step')
series.set_ylabel('magnetization m')
series.set_title('Consensus or a contested vote')
series.legend()
stationary = [np.mean([np.abs(magnetization(share, seed)[50:]).mean() for seed in range(3)]) for share in shares]
sweep.plot(shares, stationary, 'o-')
sweep.axhline(1 / np.sqrt(200), color='grey', linestyle=':', label='random opinions')
sweep.set_xlabel('share of contrarians')
sweep.set_ylabel('stationary |m|')
sweep.set_title('Contrarians destroy the majority')
sweep.legend()
fig.tight_layout()
plt.show()

# %%
# Coevolving networks
# -------------------
# On a coevolving network a voter either copies a disagreeing neighbour or moves the edge to a voter who agrees. The
# voters start on an Erdős-Rényi graph of mean degree 4. Below a rewiring probability near 0.38 the density of
# disagreeing edges should stay on a plateau for a long time before a finite network reaches consensus, and above it
# the density should fall to zero within a few steps, as the network splits into groups of one opinion.


def discordant(trajectory, frame):
    """Return the share of the edges of a frame whose ends disagree."""
    snapshot = trajectory.get_network(frame)
    opinions = trajectory.get_values('voters.opinion')[frame]
    return float(np.mean(opinions[snapshot.sources] != opinions[snapshot.targets]))


fig, axis = plt.subplots(figsize=(6, 4))
for rewiring in (0.1, 0.3, 0.6, 0.9):
    system = VoterSystem(n_voters=400, network='coevolving', rewiring=rewiring, random_state=1)
    trajectory = system.prepare().simulate(horizon=np.arange(61) * 5.0)
    axis.plot(
        trajectory.times,
        [discordant(trajectory, frame) for frame in range(len(trajectory.times))],
        label=f'{rewiring}',
    )
axis.set_xlabel('step')
axis.set_ylabel('share of disagreeing edges')
axis.set_title('Fast rewiring fragments the network')
axis.legend(title='rewiring')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the voters reach consensus, contrarians prevent it, and
# fast rewiring splits the network.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _discordant(trajectory, frame):
    """Return the share of the edges of a frame whose ends hold different opinions."""
    snapshot = trajectory.get_network(frame)
    opinions = trajectory.get_values('voters.opinion')[frame]
    return float(np.mean(opinions[snapshot.sources] != opinions[snapshot.targets]))


STAR_OPINIONS = [1.0] * 6 + [0.0] * 5

check_system(VoterSystem(graph=lattice, random_state=0))

# `initial_state` gives the opinions of the first frame, in node order.
system = VoterSystem(graph=nx.star_graph(10), random_state=0).prepare()
trajectory = system.prepare({'voters.opinion': STAR_OPINIONS}).simulate(horizon=1)
assert trajectory.get_agents('voters', 0).values['opinion'].tolist() == STAR_OPINIONS

# Opinions of the wrong length raise an error that names the state and the 11 voters.
system = VoterSystem(graph=nx.star_graph(10), random_state=0).prepare()
with expect_error(ValidationError, r'voters\.opinion has 2 entries.*11 agents'):
    system.prepare({'voters.opinion': [1.0, 0.0]}).simulate(horizon=1)

# One update per step on a star reaches consensus at 1 with the weighted start `(10 + 5) / 20`, in 500 runs.
system = VoterSystem(graph=nx.star_graph(10), update='single', random_state=np.random.default_rng(0)).prepare()
initial_state = {'voters.opinion': STAR_OPINIONS}
ends = np.array(
    [
        system.prepare(initial_state)
        .simulate(horizon=_horizon(400, 400))
        .get_agents('voters', -1)
        .values['opinion']
        .mean()
        for seed in range(500)
    ],
)
assert np.isin(ends, [0.0, 1.0]).all()
assert abs(ends.mean() - 0.75) <= 0.085

# An unknown update raises an error that names the interaction and lists the updates.
voting = VotingInteraction('voting', target='voters', update='parallel')
system = System(
    elements=[VoterElement('voters', n_members=3)],
    interactions=[voting],
    space=NetworkSpace(nx.path_graph(3)),
)
with expect_error(ValidationError, r"update 'parallel' of voting.*random-sequential, single"):
    system.prepare()

# An unknown update raises an error that names the system and lists the updates.
with expect_error(ValidationError, r"update 'parallel' of VoterSystem.*random-sequential, single"):
    VoterSystem(graph=nx.star_graph(3), update='parallel', random_state=0).prepare()

# 20 voters on a connected network end with one opinion.
graph = nx.connected_watts_strogatz_graph(20, 4, 0.2, seed=0)
trajectory = VoterSystem(graph=graph, random_state=0).prepare().simulate(horizon=500)
assert len(set(trajectory.get_agents('voters', 500).values['opinion'].tolist())) == 1

# Majority voters reach consensus, and contrarians keep a mixed state.
graph = nx.complete_graph(30)
majority = _run(VoterSystem(graph=graph, threshold=0.5, random_state=0), 50)
assert len(set(_values(majority, 'voters', 'opinion').tolist())) == 1
mixed = _run(VoterSystem(graph=graph, threshold=0.5, contrarians=0.2, random_state=0), 50)
assert len(set(_values(mixed, 'voters', 'opinion').tolist())) == 2

# Contrarians set on the voting keep the voters of a complete graph from consensus.
system = VoterSystem(graph=nx.complete_graph(30), threshold=0.5, random_state=0).prepare().system_
assert np.shape(system.get_params()['voting__contrarian']) == (30,)
contrarian = (np.arange(30) < 6).astype(float)
mixed = _run(system.set_params(voting__contrarian=contrarian), 50)
assert len(set(_values(mixed, 'voters', 'opinion').tolist())) == 2

# Fast rewiring removes discordant edges at once and splits opinions, while slow rewiring keeps them.
slow, fast = (
    VoterSystem(n_voters=200, network='coevolving', rewiring=rewiring, random_state=0)
    .prepare()
    .simulate(horizon=_horizon(200, 20))
    for rewiring in (0.1, 0.8)
)
assert _discordant(slow, 2) > 0.15
assert _discordant(fast, 2) < 0.02
graph = fast.get_network(-1).get_graph()
opinions = fast.get_values('voters.opinion')[-1]
assert nx.number_connected_components(graph) >= 2
assert 0 < opinions.mean() < 1
for component in nx.connected_components(graph):
    assert len({opinions[node] for node in component}) == 1

# Rewiring moves edges without creating or destroying them.
trajectory = (
    VoterSystem(n_voters=100, network='coevolving', rewiring=0.5, random_state=1)
    .prepare()
    .simulate(horizon=_horizon(50, 10))
)
sizes = {trajectory.get_network(frame).sources.size for frame in range(len(trajectory.times))}
assert len(sizes) == 1

# The coevolving network builds its components with its default parameters.
assert VoterSystem(network='coevolving').prepare().system_.elements

# An unknown network, a share out of range, and a setting of the other network raise errors.
for settings, message in [
    ({'network': 'adaptive'}, r"network 'adaptive' of VoterSystem.*fixed, coevolving"),
    ({'share': 1.5}, r'share of VoterSystem must lie in \[0, 1\]'),
    ({'rewiring': 0.5}, r'rewiring and the activity of VoterSystem need a coevolving network'),
    ({'network': 'coevolving', 'threshold': 0.5}, r'threshold.*of VoterSystem need a fixed network'),
]:
    with expect_error(ValidationError, message):
        VoterSystem(**settings).prepare()

# The first frame holds the degrees of the initial network, twice its number of edges in sum.
system = VoterSystem(n_voters=200, mean_degree=4, network='coevolving', rewiring=0.6, random_state=0).prepare()
degrees = system.simulate(horizon=3).get_values('voters.degree')
edges = system.system_.elements[0].space.graph.number_of_edges()
assert float(np.sum(degrees[0])) == 2 * edges

# The activity and the rewiring are parameters of the copying and of every separation.
built = VoterSystem(network='coevolving', n_voters=20, rewiring=0.4, random_state=0).prepare().system_
params = built.get_params()
assert (params['copying__activity'], params['copying__rewiring']) == (0.5, 0.4)
assert params['separation_source_1__rewiring'] == 0.4
assert 'voters__rewiring' not in params
