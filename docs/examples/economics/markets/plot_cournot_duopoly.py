"""
# Cournot duopoly

Two firms choose their output every period as the best response to what they believe the rival will produce. Without
errors in the beliefs the outputs spiral into the Nash equilibrium, and noisy beliefs keep the total output fluctuating
around it.
"""

# %%
# The inverse demand is `P = a - b Q` with `a = 1500` and `b = 10`, the second firm has a marginal cost of 150, and the
# firms start from zero output. Their beliefs about the rival's last output are off by up to 5 percent. The blueprint
# shows the total output, which overshoots, settles on the Nash total of 95 units, and jitters around it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role

N_FIRMS = 2


class DuopolistView(AgentViewProtocol, Protocol):
    """Duopolist as the market rule sees it, with its `output`."""

    output: float


class DuopolistElement(Element):
    """Firm of a Cournot duopoly.

    It is described by its output, and the market holds its constant marginal cost.

    Args:
        label:
            The label of the agent or group.

        output:
            The initial output.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        output: Annotated[object, RealSet.closed_open(0, oo)] = 50.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.output = output


class CournotAdjustmentInteraction(Interaction):
    """Simultaneous best responses of two firms to their beliefs.

    The beliefs are about the rival's last output. Under the inverse demand `P = a - b Q`, each firm sets
    `q_i = (a - c_i) / (2 b) - belief_j / 2`, where the belief is the rival's last output scaled by a factor drawn
    uniformly from `[1 - error, 1 + error]`. It is a rule of the system that sets every output from the outputs of the
    step before, so both firms respond to them.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of the two firms.

        a:
            The intercept of the inverse demand.

        b:
            The slope of the inverse demand.

        error:
            The largest relative error of a firm's belief about the rival's output.

        cost:
            The marginal cost `c_i` of every firm.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: Annotated[float, RealSet.open(0, oo)] = 1500.0,
        b: Annotated[float, RealSet.open(0, oo)] = 10.0,
        error: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        cost: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.error = error
        self.cost = cost

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the responses of the firms of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._respond)]

    def _respond(self, system: SystemView) -> None:
        """Set the output of every firm to its response to the outputs of the step before.

        Args:
            system:
                The system view of the market.
        """
        firms = cast(list[DuopolistView], system.get_agents('target'))
        responses = [self._get_response(firm, system) for firm in firms]
        for firm, response in zip(firms, responses, strict=True):
            firm.output = response

    def _get_response(self, agent: DuopolistView, system: SystemView) -> float:
        """Return the best response of a firm to its belief.

        The belief is about the last output of its rival.
        """
        a, b, error = (system.get_parameter(name) for name in ('a', 'b', 'error'))
        rival = next(firm for firm in cast(list[DuopolistView], system.get_agents('target')) if firm.id != agent.id)
        belief = rival.output * (1 + error * float(system.random_state.uniform(-1.0, 1.0)))
        return max((a - system.get_parameter('cost', agent)) / (2 * b) - belief / 2, 0.0)


def _get_price(s: SimpleNamespace) -> Expression:
    """Return the market price of the total output.

    It follows the inverse demand of the interaction `market`.
    """
    return s.market.a - s.market.b * s.total


OBSERVABLES = (
    Observable('total', group='firms', kind='sum', variable='output'),
    Observable('price', _get_price),
)


class CournotDuopolySystem(BaseSystem):
    """Two Cournot duopolists that adjust their output to their beliefs.

    The beliefs are about each other. Without errors the outputs converge to the Nash equilibrium,
    `q_i = (a - 2 c_i + c_j) / (3 b)`, which is 50 units each for the defaults. Errors in the beliefs keep the total
    output fluctuating around it. The system has the group `firms`, the total output `total`, and the price `price`.

    Args:
        outputs:
            The initial outputs of the two firms.

        costs:
            The marginal costs of the two firms.

        a:
            The intercept of the inverse demand.

        b:
            The slope of the inverse demand.

        error:
            The largest relative error of a firm's belief about the rival's output.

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
        - Hamill and Gilbert 2016
        - Cournot 1838
    """

    _topics = ('market', 'oligopoly', 'agents')

    def __init__(
        self,
        *,
        outputs: Sequence[float] = (100.0, 100.0),
        costs: Sequence[float] = (0.0, 0.0),
        a: float = 1500.0,
        b: float = 10.0,
        error: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.outputs = outputs
        self.costs = costs
        self.a = a
        self.b = b
        self.error = error

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = DuopolistElement('firms', output=list(self.outputs), n_members=N_FIRMS)
        return System(
            self.label,
            elements=[firms],
            interactions=[
                CournotAdjustmentInteraction(
                    'market',
                    target='firms',
                    a=self.a,
                    b=self.b,
                    error=self.error,
                    cost=list(self.costs),
                ),
            ],
        )


SYSTEM = 'cournot_duopoly'
A, B, COSTS = 1500.0, 10.0, (0.0, 150.0)
NASH = np.array([(A - 2 * COSTS[0] + COSTS[1]) / (3 * B), (A - 2 * COSTS[1] + COSTS[0]) / (3 * B)])

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/total', name='total output Q', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = CournotDuopolySystem(outputs=(0.0, 0.0), costs=COSTS, a=A, b=B, error=0.05, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=60)

# %%
# Reaction curves and convergence
# -------------------------------
# Firm `i` best responds with `q_i = (a - c_i) / (2 b) - q_j / 2`, and the Nash equilibrium
# `q_i = (a - 2 c_i + c_j) / (3 b)` lies where the two reaction curves cross. Every simultaneous best response swaps
# the deviations of the two firms and halves them, so without errors the distance to the equilibrium should fall as
# `2^-t`.


def outputs(trajectory):
    """Return the outputs of the two firms, one row per frame."""
    return np.array([trajectory.get_agents('firms', frame).values['output'] for frame in range(len(trajectory.times))])


exact_system = CournotDuopolySystem(outputs=(100.0, 0.0), costs=COSTS, a=A, b=B, random_state=0)
exact = outputs(
    exact_system.prepare().simulate(horizon=20),
)
noisy = outputs(trajectory)
grid = np.linspace(0.0, 150.0, 2)
fig, (reaction, distance) = plt.subplots(1, 2, figsize=(10, 4))
reaction.plot((A - COSTS[0]) / (2 * B) - grid / 2, grid, color='C0', label='reaction of firm 1')
reaction.plot(grid, (A - COSTS[1]) / (2 * B) - grid / 2, color='C2', label='reaction of firm 2')
reaction.plot(noisy[:, 0], noisy[:, 1], '.', color='grey', ms=3, label='5% belief errors')
reaction.plot(exact[:, 0], exact[:, 1], 'o-', color='C1', ms=3, lw=0.8, label='exact beliefs')
reaction.plot(*NASH, '*', color='black', ms=12, label='Nash equilibrium')
reaction.set_xlim(0, 110)
reaction.set_ylim(-5, 80)
reaction.set_xlabel('output of firm 1')
reaction.set_ylabel('output of firm 2')
reaction.set_title('Best responses meet at the Nash equilibrium')
reaction.legend(fontsize=8)
steps = np.arange(len(exact))
distance.semilogy(steps, np.linalg.norm(exact - NASH, axis=1), 'o', color='C1', label='exact beliefs')
distance.semilogy(steps, np.linalg.norm(exact[0] - NASH) * 0.5**steps, color='black', lw=0.8, label='2^-t')
distance.set_xlabel('period t')
distance.set_ylabel('distance to the Nash equilibrium')
distance.set_title('Best responses halve the deviation')
distance.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, exact best responses converge to the Nash equilibrium and errors keep noise
# about it, and the market holds one cost per firm.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=None, observables=()):
    """Return the run of a system with a fixed seed and the observables given."""
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of the agents of a group at a frame."""
    return trajectory.get_agents(group, frame).values


check_system(CournotDuopolySystem(outputs=(0.0, 0.0), costs=COSTS, a=A, b=B, error=0.05, random_state=0))

observables = CournotDuopolySystem().prepare().observables_
exact = _run(CournotDuopolySystem().prepare().system_, 30, observables=observables)
assert abs(exact.get_values('total')[-1] - 100.0) <= 1e-3
assert abs(exact.get_values('price')[-1] - 500.0) <= 1e-2
assert np.allclose(_agents(exact, 'firms', 30)['output'], 50.0, atol=1e-3)
noisy = _run(CournotDuopolySystem(error=0.1).prepare().system_, 30, observables=observables).get_values('total')[10:]
assert noisy.std() > 0.5
assert np.all(np.abs(noisy - 100.0) < 25.0)

built = CournotDuopolySystem().prepare().system_
assert np.asarray(built.get_params()['market__cost']).tolist() == [0.0, 0.0]
outputs = _agents(_run(built.set_params(market__cost=[0.0, 300.0]), 30), 'firms', 30)['output']
assert np.allclose(outputs, [60.0, 30.0], rtol=0, atol=1e-3)
