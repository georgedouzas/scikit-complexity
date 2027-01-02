"""
# Soil temperature maps

The surface temperature of the soil `x` jumps chaotically from day to day, as a logistic map with `r = 3.8`, while the
deeper soil `y` averages it into small, damped fluctuations.
"""

# %%
# The example builds `SoilTemperatureSystem` with `r = 3.8` and the coupling `epsilon = 0.1`, and iterates it for 200
# steps. The default blueprint shows both temperatures in one time series view.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system, expect_error
from shared.general.dynamics import DynamicalSystem, NetworkDynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.experiments import orbit_diagram
from skcomplex.types import Observable


class SoilTemperatureSystem(DynamicalSystem):
    """The coupled maps of the surface and deeper temperatures of the soil.

    The dimensionless surface temperature `x` follows the energy balance of the ground, reduced to a logistic map, and
    the deeper soil temperature `y` relaxes towards it: `x_{n+1} = r x_n (1 - x_n) + epsilon y_n` and `y_{n+1} = epsilon
    (x_n + y_n)`. Apart from the origin, the fixed point is `x* = (r + epsilon^2 / (1 - epsilon) - 1) / r` and `y* =
    epsilon x* / (1 - epsilon)`. The system has the temperatures `soil.x` and `soil.y`.

    Args:
        x:
            The initial dimensionless surface temperature.

        y:
            The initial dimensionless deeper soil temperature.

        r:
            The logistic constant of the surface energy balance.

        epsilon:
            The coupling between the surface and the deeper soil.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Mimić, Mihailović, and Budinčević 2013
        - Mihailović et al. 2023
    """

    _topics = ('discrete map', 'coupled maps', 'chaos', 'land surface')

    def __init__(
        self,
        *,
        x: float = 0.3,
        y: float = 0.1,
        r: float = 3.8,
        epsilon: float = 0.1,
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
            element='soil',
            time='discrete',
            label=label,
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
        self.x = x
        self.y = y
        self.r = r
        self.epsilon = epsilon

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state."""
        return {
            'x': self.x,
            'y': self.y,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the constants of the equations."""
        return {
            'r': self.r,
            'epsilon': self.epsilon,
        }

    def _get_equations(self) -> Equations:
        """Return the coupled maps of the surface and deeper temperatures of the soil."""
        label = self._get_element_label()
        return {
            'x': lambda s: s.get_value('r') * s.get_value(f'{label}.x') * (1 - s.get_value(f'{label}.x'))
            + s.get_value('epsilon') * s.get_value(f'{label}.y'),
            'y': lambda s: s.get_value('epsilon') * (s.get_value(f'{label}.x') + s.get_value(f'{label}.y')),
        }


SYSTEM = 'soil_temperature'

system = SoilTemperatureSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Route to chaos
# --------------
# As for the logistic map, the surface temperature should settle on the fixed point
# `x* = (r + epsilon^2 / (1 - epsilon) - 1) / r` for small `r`, then double its period repeatedly and turn chaotic as
# `r` grows towards 4, with the coupled run above in the chaotic range.

epsilon = 0.1
swept = np.linspace(2.5, 3.95, 300)
diagram = orbit_diagram(SoilTemperatureSystem(), 'r', swept, 'soil.x', transient=300, keep=80)
rates = np.linspace(2.5, 3.0, 50)
fig, ax = plt.subplots(figsize=(7, 5))
for rate, points in zip(swept, diagram.points, strict=True):
    ax.plot(np.full(len(points), rate), points, ',', color='C0', alpha=0.5)
ax.plot(rates, (rates + epsilon**2 / (1 - epsilon) - 1) / rates, color='black', label='fixed point x*')
ax.axvline(3.8, color='C3', linestyle='--', label='r of the run above')
ax.set_xlabel('r')
ax.set_ylabel('surface temperature x')
ax.set_title('Orbit diagram of the surface temperature')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the coupled soil maps settle on their nontrivial
# fixed point for a moderate logistic constant. The checks of `NetworkDynamicalSystem` of
# `shared.general.dynamics` follow.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(SoilTemperatureSystem())
settled = _run_default(SoilTemperatureSystem(r=2.5, epsilon=0.2), until=200, dt=1)
fixed = (2.5 + 0.2**2 / 0.8 - 1) / 2.5
assert np.isclose(settled.get_values('soil.x')[-1], fixed)
assert np.isclose(settled.get_values('soil.y')[-1], 0.2 * fixed / 0.8)


def diffusion(states: dict[str, object]) -> NetworkDynamicalSystem:
    """Return diffusion on a path of three nodes with the given initial values."""
    return NetworkDynamicalSystem(
        graph=nx.path_graph(3),
        states=states,
        coupling={'u': lambda s: s.get_value('D') * (s.get_value('nodes.other').u - s.get_value('nodes.u'))},
        constants={'D': 1.0},
    )


def test_network_dynamical_system_diffuses_on_a_path() -> None:
    """Test that diffusion on a path spreads to `1/3` on every node and keeps the total."""
    trajectory = diffusion({'u': [1.0, 0.0, 0.0]}).prepare().simulate(horizon=np.arange(31.0))
    values = trajectory.get_values('nodes.u')
    np.testing.assert_allclose(values.sum(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(values[-1], 1 / 3, atol=1e-4)


def test_network_dynamical_system_asks_for_a_graph() -> None:
    """Test that preparing without a graph asks for one."""
    system = NetworkDynamicalSystem(
        states={'u': 0.0},
        coupling={'u': lambda s: s.get_value('nodes.other').u - s.get_value('nodes.u')},
    )
    with expect_error(ValidationError, 'graph'):
        system.prepare()


def test_network_dynamical_system_broadcasts_a_number_to_every_node() -> None:
    """Test that a number is the initial value of every node and an array gives one value per node."""
    broadcast = diffusion({'u': 0.5}).prepare().simulate(horizon=np.arange(2.0)).get_values('nodes.u')
    np.testing.assert_allclose(broadcast, 0.5)
    per_node = diffusion({'u': [0.0, 1.0, 2.0]}).prepare().simulate(horizon=np.arange(1.0)).get_values('nodes.u')
    np.testing.assert_allclose(per_node[0], [0.0, 1.0, 2.0])


def test_network_dynamical_system_rejects_the_coupling_of_an_unknown_state() -> None:
    """Test that a coupling of an undeclared state names it."""
    system = NetworkDynamicalSystem(graph=nx.path_graph(2), states={'u': 0.0}, coupling={'v': lambda s: 0.0})
    with expect_error(ValidationError, "'v'"):
        system.prepare()


def test_network_dynamical_system_tags() -> None:
    """Test that the tags name a rate on a network in continuous time."""
    tags = diffusion({'u': 0.0}).prepare().get_tags().system_tags
    assert 'rate' in tags.laws
    assert tags.time == frozenset({'continuous'})
    assert tags.randomness == 'deterministic'


test_network_dynamical_system_diffuses_on_a_path()
test_network_dynamical_system_asks_for_a_graph()
test_network_dynamical_system_broadcasts_a_number_to_every_node()
test_network_dynamical_system_rejects_the_coupling_of_an_unknown_state()
test_network_dynamical_system_tags()
