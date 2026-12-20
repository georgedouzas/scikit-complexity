"""
# SIR and SIS on a contact network

One host sits on every node of a given network. A susceptible host is infected at the rate `beta` per infected
neighbour and an infected host recovers at the rate `gamma`, removed for good under SIR and susceptible again under SIS.
"""

# %%
# The example runs `ContactNetworkEpidemicSystem` on Zachary's karate club, started from one infected member chosen
# through `initial_state`. The observer saves every frame with the default blueprint, whose primary view is the network
# drawn by its force layout and colored by the compartment of every host.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.biology.epidemiology_adaptive import get_random_network
from shared.biology.networks import SpreadingInteraction
from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

COMPARTMENTS = ('sir', 'sis')


REMOVED = 2.0


DEFAULT_HOSTS = 200


DEFAULT_DEGREE = 6.0


class ContactHostElement(Element):
    """Host on a node of a contact network, susceptible, infected, or removed.

    The host is susceptible at `state = 0`, infected at `state = 1`, and removed at `state = 2`.

    Args:
        label:
            The label of the host or of the group of hosts.

        state:
            The compartment of the host, one per host or shared.

        space:
            The network whose nodes hold one host each, or `None` for one host.
    """

    _visual = ('sites', {'states': ['state'], 'low': 0, 'high': 2})

    def __init__(
        self,
        label: str,
        *,
        state: Annotated[float | Array, RealSet.closed(0, 2)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.state = state


class ContactNetworkEpidemicSystem(BaseSystem):
    """The SIR or SIS epidemic of one host per node of a given network.

    A susceptible host is infected at the rate `beta` per infected neighbour, and an infected host recovers at the rate
    `gamma`, removed for good under `'sir'` and susceptible again under `'sis'`. Every infection and recovery is a jump
    at its rate, so the epidemic runs in continuous time, the exact individual process on the network. On a large
    network an SIR outbreak infects the share of the hosts that bond percolation gives for the transmissibility
    `T = beta / (beta + gamma)`, and an SIS epidemic above its threshold settles at an endemic share of infected hosts.
    The system has the states `hosts.state` of the group `hosts` on the nodes, 0 for susceptible, 1 for infected, and
    2 for removed, so the start data `prepare({'hosts.state': x0})` starts it from chosen infected nodes.

    Args:
        graph:
            The NetworkX graph, or `None` for an Erdős-Rényi graph of 200 nodes and mean degree 6.

        compartments:
            `'sir'` for hosts that are removed after they recover, or `'sis'` for hosts that become susceptible again.

        beta:
            The infection rate per infected neighbour.

        gamma:
            The recovery rate.

        infected:
            The share of hosts drawn infected when the system is prepared.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the default graph and of the initial infections.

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
            The compartments are unknown.

    References:
        - Pastor-Satorras et al. 2015
        - Newman 2002
        - Datseris and Parlitz 2022
    """

    _topics = ('network', 'sir', 'sis', 'jumps', 'epidemic threshold')

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        compartments: str = 'sir',
        beta: float = 0.5,
        gamma: float = 1.0,
        infected: float = 0.05,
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
        self.compartments = compartments
        self.beta = beta
        self.gamma = gamma
        self.infected = infected

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.compartments not in COMPARTMENTS:
            error_msg = (
                f'ContactNetworkEpidemicSystem {self.label!r}: unknown compartments {self.compartments!r}. Use one '
                f'of {", ".join(COMPARTMENTS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the epidemic on the network.

        Returns:
            system:
                The system of the epidemic on the network.

        Raises:
            ValidationError:
                The compartments are unknown.
        """
        space = (
            get_random_network(DEFAULT_HOSTS, DEFAULT_DEGREE, self.random_state)
            if self.graph is None
            else NetworkSpace(self.graph)
        )
        size = space.graph.number_of_nodes()
        initial = (check_random_state(self.random_state).random(size) < self.infected).astype(float)
        spreading = SpreadingInteraction(
            'spreading',
            target='hosts',
            state='state',
            beta=self.beta,
            gamma=self.gamma,
            removed=REMOVED if self.compartments == 'sir' else None,
        )
        return System(
            self.label,
            elements=[ContactHostElement('hosts', state=initial, space=space)],
            interactions=[spreading],
        )


SYSTEM = 'contact_network_epidemic'

club = nx.karate_club_graph()
start = np.zeros(club.number_of_nodes())
start[0] = 1.0
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = ContactNetworkEpidemicSystem(graph=club, beta=0.5, gamma=0.5, random_state=0).prepare()
trajectory = system.prepare({'hosts.state': start}).simulate(horizon=np.arange(121) * 0.25, observers=[observer])

# %%
# Final size of SIR outbreaks
# ---------------------------
# On a large Erdős-Rényi graph of mean degree 5, an outbreak that grows past its first hosts should remove the share
# `S` that solves `S = 1 - exp(-5 T S)`, with the transmissibility `T = beta / (beta + gamma)` of bond percolation. The
# small outbreaks die out near the first host.

graph = nx.gnp_random_graph(1000, 5 / 999, seed=0)
outbreaks = ContactNetworkEpidemicSystem(graph=graph, beta=0.5, gamma=1.0, random_state=0).prepare()
seed = np.zeros(1000)
seed[0] = 1.0
shares = []
for run in range(60):
    outbreak = (
        outbreaks.set_params(random_state=run).prepare({'hosts.state': seed}).simulate(horizon=np.arange(241) * 0.25)
    )
    shares.append(float((outbreak.get_values('hosts.state')[-1] == 2).mean()))
transmissibility = 0.5 / 1.5
expected = brentq(lambda share: share - 1 + np.exp(-5 * transmissibility * share), 1e-6, 1.0)

# %%
# Endemic SIS
# -----------
# Under SIS on a random regular graph of degree 6, the share of infected hosts should settle above zero when the
# infection outpaces the recovery, and the epidemic should die out below the threshold.

regular = nx.random_regular_graph(6, 500, seed=0)
fig, (sizes, prevalence) = plt.subplots(1, 2, figsize=(11, 4))
sizes.hist(shares, bins=30, color='tab:blue')
sizes.axvline(expected, color='k', linestyle='--', label=f'S = {expected:.2f}')
sizes.set_xlabel('final share of removed hosts')
sizes.set_ylabel('runs')
sizes.set_title('SIR outbreaks on an Erdős-Rényi graph')
sizes.legend()
for beta in (0.1, 0.5):
    endemic = ContactNetworkEpidemicSystem(
        graph=regular,
        compartments='sis',
        beta=beta,
        infected=0.1,
        random_state=0,
    ).prepare()
    run = endemic.simulate(horizon=np.arange(121) * 0.25)
    prevalence.plot(run.times, (run.get_values('hosts.state') == 1).mean(axis=1), label=f'beta = {beta}')
prevalence.set_xlabel('time')
prevalence.set_ylabel('share of infected hosts')
prevalence.set_title('SIS on a random regular graph')
prevalence.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, an epidemic on a path infects a path of nodes from the first,
# SIR outbreaks remove the share of bond percolation, SIS settles at an endemic state, and unknown compartments are
# rejected.

check_system(ContactNetworkEpidemicSystem(graph=club, beta=0.5, gamma=0.5, random_state=0))
assert '\nReferences:\n' in str(ContactNetworkEpidemicSystem.__doc__)
start = np.zeros(10)
start[0] = 1.0
path = ContactNetworkEpidemicSystem(graph=nx.path_graph(10), compartments='sir', gamma=0.0, random_state=0).prepare()
states = path.prepare({'hosts.state': start}).simulate(horizon=20.0).get_values('hosts.state')
counts = (states == 1).sum(axis=1)
assert counts[-1] > 1
for row, count in zip(states, counts, strict=True):
    assert (row[:count] == 1).all()
    assert (row[count:] == 0).all()

large = ContactNetworkEpidemicSystem(graph=graph, beta=0.5, gamma=1.0, random_state=np.random.default_rng(0))
large.prepare()
final_shares = []
for _ in range(200):
    final = large.prepare({'hosts.state': seed}).simulate(horizon=60.0).get_values('hosts.state')[-1]
    assert not (final == 1).any()
    final_shares.append((final == 2).mean())
final_shares = np.asarray(final_shares)
assert abs(final_shares[final_shares > 0.1].mean() - expected) <= 0.05

sis = ContactNetworkEpidemicSystem(graph=regular, compartments='sis', infected=0.1, random_state=0).prepare()
states = sis.simulate(horizon=30.0).get_values('hosts.state')
assert not (states == 2).any()
assert (states[-20:] == 1).mean() > 0.3

with expect_error(ValidationError, 'Use one of sir, sis'):
    ContactNetworkEpidemicSystem(compartments='seir', random_state=0).prepare()
