"""
# Join-a-club spins

Agents decide to be in a club (yellow) or out of it (purple) by a heat bath in the field of their acquaintances,
while acquaintances across the club boundary dissolve and reform on one side. At coupling 0.5 the members and the
outsiders end in separate communities with few acquaintances between them.
"""

# %%
# The 200 agents start on an Erdős-Rényi graph of mean degree 6 at inverse temperature 0.5, reconsider their choice
# with probability 0.1 per step, and rewire acquaintances faster. The graph view places the agents with its force
# layout and colors them by their choice.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import exp

from shared.checks import check_system
from shared.social.opinion_dynamics import ACTIVITY, ClubMemberElement, get_coevolving
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import draw, neighbors, where
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

FIRST_OPINION_SHARE = 0.5
DECIDING = 0.1


class JoinAClubSystem(BaseSystem):
    """Join-a-club spins.

    Agents join a club with their acquaintances while acquaintances follow the club. Agents of an Erdős-Rényi graph are
    in or out of a club, a spin, and choose by a heat bath with the inverse temperature `beta` in the field of their
    acquaintances and of the appeal of the club. Acquaintances across the club boundary dissolve and reform among agents
    on the same side. Without coupling the choices stay random and many acquaintances cross the boundary, and with
    strong coupling the members and the outsiders separate into communities with few acquaintances between them. The
    system has the groups `voters` and `ties`, the choice `choice` with the probability `deciding` that an agent
    reconsiders in a step, and the interaction `separation`.

    Args:
        n_agents:
            The number of agents.

        mean_degree:
            The mean number of acquaintances.

        beta:
            The inverse temperature of the heat bath.

        appeal:
            The field of the club on every agent.

        rewiring:
            The probability that a reconsidered acquaintance across the club boundary reforms on one side.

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
        - Thurner et al. 2018
        - Biely, Hanel, and Thurner 2009
    """

    _topics = ('opinion', 'spins', 'clubs', 'adaptive network', 'heat bath')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        mean_degree: float = 6.0,
        beta: float = 0.5,
        appeal: float = 0.0,
        rewiring: float = 0.5,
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
        self.n_agents = n_agents
        self.mean_degree = mean_degree
        self.beta = beta
        self.appeal = appeal
        self.rewiring = rewiring

    @staticmethod
    def _choose_club(namespace: SimpleNamespace) -> object:
        """Return the choice of an agent that reconsiders.

        It joins by a heat bath in the field of its acquaintances.
        """
        agent = namespace.target
        field = neighbors(2 * agent.other.opinion - 1) + namespace.appeal
        joining = 1 / (1 + exp(-2 * namespace.beta * field))
        choice = where(draw('u', 'uniform') < joining, 1, 0)
        return where(draw('d', 'uniform') < namespace.deciding, choice, agent.opinion)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        space = NetworkSpace(nx.gnp_random_graph(self.n_agents, self.mean_degree / (self.n_agents - 1), seed=rng))
        opinions = (rng.random(self.n_agents) < FIRST_OPINION_SHARE).astype(float)
        choice = Interaction(
            'choice',
            roles={'target': 'voters'},
            params={'beta': self.beta, 'appeal': self.appeal, 'deciding': DECIDING},
            laws=lambda s: [UpdateLaw(s.target.opinion, self._choose_club(s))],
        )
        return get_coevolving(
            self.label,
            ClubMemberElement,
            space,
            opinions,
            choice,
            activity=ACTIVITY,
            rewiring=self.rewiring,
        )


SYSTEM = 'join_a_club'

system = JoinAClubSystem(random_state=0)
# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/voters/opinion',
        name='opinion',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=40.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-60.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=150, observers=[observer])

# %%
# Order against coupling
# ----------------------
# Without coupling the share of edges across the club boundary should stay near its value `2 m (1 - m)` for random
# acquaintances, lowered by the rewiring, and it should fall to zero as the coupling grows, when the network splits
# into a club and its outsiders, while the share of members stays near its initial value.

betas = np.linspace(0.0, 0.6, 7)
order, crossing, mixed = [], [], []
for beta in betas:
    run = JoinAClubSystem(beta=beta, random_state=2).prepare().simulate(horizon=np.arange(16) * 10.0)
    members = run.get_values('voters.opinion')[-1]
    snapshot = run.get_network(-1)
    order.append(abs(2 * members.mean() - 1))
    crossing.append(np.mean(members[snapshot.sources] != members[snapshot.targets]))
    mixed.append(2 * members.mean() * (1 - members.mean()))
fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(betas, order, 'o-', label='imbalance |2 m - 1|')
axis.plot(betas, crossing, 's-', label='edges across the boundary')
axis.plot(betas, mixed, 'k--', label='2 m (1 - m) for random edges')
axis.set_xlabel('inverse temperature β')
axis.set_title('Coupling separates the club from its outsiders')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and strong coupling cuts the ties across the club boundary.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _discordant(trajectory, frame):
    """Return the share of the edges of a frame whose ends hold different opinions."""
    snapshot = trajectory.get_network(frame)
    opinions = trajectory.get_values('voters.opinion')[frame]
    return float(np.mean(opinions[snapshot.sources] != opinions[snapshot.targets]))


check_system(JoinAClubSystem(random_state=0))

# Strong coupling cuts the acquaintances across the club boundary, and zero coupling keeps many.
strong = JoinAClubSystem(n_agents=200, beta=1.0, random_state=0).prepare().simulate(horizon=_horizon(150, 10))
free = JoinAClubSystem(n_agents=200, beta=0.0, random_state=0).prepare().simulate(horizon=_horizon(150, 10))
assert _discordant(strong, -1) < 0.02
assert _discordant(free, -1) > 0.25
members = strong.get_values('voters.opinion')[-1]
graph = strong.get_network(-1).get_graph()
assert nx.number_connected_components(graph) >= 2
assert 0 < members.mean() < 1

# The coevolving network builds its components with its default parameters.
assert JoinAClubSystem().prepare().system_.elements

# The coupling, the appeal, and the deciding share are parameters of the choice.
club = JoinAClubSystem(n_agents=20, beta=2.0, random_state=0).prepare().system_.get_params()
assert (club['choice__beta'], club['choice__appeal'], club['choice__deciding']) == (2.0, 0.0, 0.1)
