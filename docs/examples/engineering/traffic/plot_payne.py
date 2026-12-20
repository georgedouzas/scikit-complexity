"""
# Payne traffic system

A bump of density on a ring road of uniform traffic splits and travels, while the relaxation of the speed towards the
Greenshields law and the anticipation of drivers smooth it out, so the road returns towards uniform flow.
"""

# %%
# The example builds `PayneSystem` on a ring of 200 cells at density 0.3 with a bump of 0.2, the
# relaxation time `tau = 0.5`, and is integrated with SSPRK for one time unit. The default blueprint puts the history of
# the density first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import CompartmentElement, MichaelisMentenInteraction
from shared.checks import check_system, expect_error
from shared.engineering.traffic import CarElement, SpeedAdaptationInteraction
from shared.engineering.traffic_rings import get_density_bump
from shared.general.dynamics import RelaxationInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import divergence
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

PAYNE_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class PayneElement(Element):
    """Cell of a road with the density `rho` and the flow `q` of the Payne system.

    The density and the flow are conserved by conservation laws, and the flow relaxes to the Greenshields flow by a
    relaxation interaction. The interactions of `PayneSystem` hold the speed, density, and time of the road.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.closed_open(0, oo)] = 0.3,
        q: object = 0.21,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.q = q


class PayneSystem(BaseSystem):
    """The Payne system, where the speed of traffic relaxes to the Greenshields speed.

    The speed also anticipates density. The density and the flow `q = rho v` on a ring road of length 1 follow
    `rho_t + q_x = 0` and `q_t + (q^2 / rho + P(rho))_x = (rho V(rho) - q) / τ`, with
    `V(rho) = vmax (1 - rho / rho_max)` and the anticipation pressure `P(rho) = vmax rho / (2 τ rho_max)`. This is the
    speed equation `v_t + v v_x = (V - v) / τ + V'(rho) rho_x / (2 τ rho)` in conservation form. The flow starts in
    equilibrium with a bump of density. The system has the density `road.rho` and the flow `road.q`.

    Args:
        n_cells:
            The number of cells.

        density:
            The mean density.

        bump:
            The relative height of the density bump.

        vmax:
            The speed on an empty road.

        rho_max:
            The jam density.

        tau:
            The relaxation time of the speed.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Payne 1971
        - Chowdhury, Santen, and Schadschneider 2000
    """

    _topics = ('traffic', 'field', 'conservation law', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        density: float = 0.3,
        bump: float = 0.2,
        vmax: float = 1.0,
        rho_max: float = 1.0,
        tau: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = PAYNE_SOLVER,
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
        self.n_cells = n_cells
        self.density = density
        self.bump = bump
        self.vmax = vmax
        self.rho_max = rho_max
        self.tau = tau

    @staticmethod
    def _get_equilibrium_flow(s: SimpleNamespace) -> Expression:
        """Return the equilibrium flow `rho vmax (1 - rho / rho_max)`, with the parameters of the flow."""
        return s.target.rho * s.flow.vmax * (1 - s.target.rho / s.flow.rho_max)

    @staticmethod
    def _get_relaxation_time(s: SimpleNamespace) -> Expression:
        """Return the relaxation time `tau` of the flow."""
        return s.flow.tau

    @staticmethod
    def _get_payne_flux(s: SimpleNamespace) -> Expression:
        """Return the flux `q^2 / rho + P(rho)` of the flow with the anticipation pressure."""
        road = s.target
        return road.q**2 / road.rho + s.vmax * road.rho / (2 * s.tau * s.rho_max)

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        density = self.density
        rho = get_density_bump(self.n_cells, density, self.bump)
        road = PayneElement(
            'road',
            rho=rho,
            q=rho * self.vmax * (1 - rho / self.rho_max),
            space=LatticeSpace(self.n_cells, spacing=1 / self.n_cells, discretization='finite-volume'),
        )
        density = Interaction(
            'density',
            roles={'target': 'road'},
            laws=lambda s: [RateLaw(s.target.rho, -divergence([s.target.q]))],
        )
        flow = Interaction(
            'flow',
            roles={'target': 'road'},
            params={'vmax': self.vmax, 'rho_max': self.rho_max, 'tau': self.tau},
            laws=lambda s: [RateLaw(s.target.q, -divergence([self._get_payne_flux(s)]))],
        )
        relaxation = SpeedAdaptationInteraction(
            'relaxation',
            target='road',
            state='q',
            goal=PayneSystem._get_equilibrium_flow,
            time=PayneSystem._get_relaxation_time,
        )
        return System(
            self.label,
            elements=[road],
            interactions=[density, flow, relaxation],
        )


SYSTEM = 'payne'

system = PayneSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(101) * 0.01, observers=[observer])

# %%
# Conservation and smoothing
# --------------------------
# The density obeys a conservation law on a ring, so the number of cars should stay exactly constant, while the peak of
# the bump should fall as it spreads.

rho = trajectory.get_lattice('road.rho')
x = (np.arange(rho.shape[1]) + 0.5) / rho.shape[1]
cars = rho.sum(axis=1) / rho.shape[1]
fig, (profiles, totals) = plt.subplots(1, 2, figsize=(10, 4))
for index in range(0, len(rho), 25):
    profiles.plot(x, rho[index], label=f't = {trajectory.times[index]:.2f}')
profiles.set_xlabel('position on the ring')
profiles.set_ylabel('density')
profiles.set_title('The bump travels and spreads')
profiles.legend()
totals.plot(trajectory.times, (cars - cars[0]) / cars[0], label='relative change of the number of cars')
totals.plot(trajectory.times, rho.max(axis=1) - 0.3, label='height of the bump above 0.3')
totals.set_xlabel('time')
totals.set_ylabel('value')
totals.set_title('Cars are conserved while the bump decays')
totals.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, it conserves the cars and keeps uniform flow at the
# equilibrium speed, and its speed, density, and time are parameters of its interactions. The speed adaptation of
# its flow, the relaxation of `shared.general.dynamics` under the name of traffic, relaxes a speed towards a goal.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


FIELD_CLASSES = (SpeedAdaptationInteraction,)


def _stock(interaction):
    """Return a system of one stock at 0 that the interaction relaxes."""
    return System(elements=[Element('stock', values={'x': 0.0})], interactions=[interaction])


def test_relaxation_follows_the_exponential_approach() -> None:
    """Test that a constant goal and time give `goal (1 - exp(-t / time))`."""
    trajectory = (
        _stock(RelaxationInteraction('relax', target='stock', goal=2.0, time=0.5)).prepare().simulate(_horizon(1, 0.5))
    )
    np.testing.assert_allclose(trajectory.get_values('stock.x'), 2.0 * (1 - np.exp(-trajectory.times / 0.5)), rtol=1e-5)


def test_relaxation_reads_a_number_goal_as_its_parameter() -> None:
    """Test that a sweep of the dotted path of a number goal changes the run, as `set_params` does."""
    for interaction_class in [RelaxationInteraction, *FIELD_CLASSES]:
        system = _stock(interaction_class('relax', target='stock', goal=2.0, time=1.0))
        dotted = sweep(system, [{'relax.goal': 2.0}, {'relax.goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
        nested = sweep(system, [{'relax__goal': 2.0}, {'relax__goal': 4.0}], horizon=np.arange(3) * 0.5)[
            'score_stock.x'
        ]
        np.testing.assert_allclose(dotted, nested)
        assert np.allclose(dotted[1], 2 * dotted[0], rtol=1e-6, atol=1e-12)


def test_michaelis_menten_reads_a_number_vmax_as_its_parameter() -> None:
    """Test that a sweep of the dotted path of a number `vmax` changes the run, as `set_params` does."""
    uptake = MichaelisMentenInteraction('uptake', target='cell', reactants={'x': 1}, vmax=1.0, km=10.0)
    system = System(elements=[CompartmentElement('cell', x=50.0)], interactions=[uptake])
    dotted = sweep(system, [{'uptake.vmax': 1.0}, {'uptake.vmax': 2.0}], horizon=np.arange(3) * 0.5)['score_cell.x']
    nested = sweep(system, [{'uptake__vmax': 1.0}, {'uptake__vmax': 2.0}], horizon=np.arange(3) * 0.5)['score_cell.x']
    np.testing.assert_allclose(dotted, nested)
    assert not np.allclose(dotted[0], dotted[1], rtol=1e-6, atol=1e-12)


def test_field_relaxations_are_the_general_one() -> None:
    """Test that every field relaxation is the general relaxation under the name of its field."""
    for interaction_class in FIELD_CLASSES:
        assert issubclass(interaction_class, RelaxationInteraction)


def test_relaxation_rejects_a_goal_that_is_no_function_or_number() -> None:
    """Test that a goal of a string raises an error that names the goal."""
    with expect_error(ValidationError, 'goal'):
        _stock(RelaxationInteraction('relax', target='stock', goal='high')).prepare()


check_system(PayneSystem())

# Check that the Payne system conserves the cars and keeps uniform flow at the equilibrium speed.
trajectory = PayneSystem(n_cells=50).prepare().simulate(horizon=_horizon(0.5, 0.1))
np.testing.assert_allclose(
    trajectory.get_values('road.rho').sum(axis=1),
    np.full(6, trajectory.get_values('road.rho')[0].sum()),
    rtol=1e-6,
)
uniform = PayneSystem(n_cells=50, bump=0.0).prepare().simulate(horizon=_horizon(0.5, 0.1))
assert np.ptp(uniform.get_values('road.q')[-1]) < 1e-12

# Check that the speed, density, and time are parameters of the interactions, set by nested name.
payne = PayneSystem(n_cells=20, tau=0.25).prepare().system_.get_params()
assert (payne['flow__tau'], payne['flow__rho_max']) == (0.25, 1.0)

# Check that adapting towards the desired speed `t` follows `t - time (1 - exp(-t / time))`.
system = System(
    elements=[Element('car', values={'x': 0.0})],
    interactions=[SpeedAdaptationInteraction('adaptation', target='car', goal=lambda s: s.t, time=2.0)],
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
trajectory = system.prepare().simulate(horizon=_horizon(3, 0.5))
expected = trajectory.times - 2.0 * (1 - np.exp(-trajectory.times / 2.0))
np.testing.assert_allclose(trajectory.get_values('car.x'), expected, rtol=1e-7, atol=1e-9)

# Check that the speed `x'` of a car relaxes to the goal and its position advances at that speed.
adaptation = SpeedAdaptationInteraction('adaptation', target='car', state="x'", goal=1.0, time=0.5)
system = System(elements=[CarElement('car')], interactions=[adaptation]).prepare()
trajectory = system.simulate(horizon=np.arange(11.0))
assert system.states_ == ('car.x', "car.x'")
assert math.isclose(trajectory.get_values("car.x'")[-1], 1.0, abs_tol=1e-6)
assert math.isclose(trajectory.get_values('car.x')[-1], 10.0 - 0.5, abs_tol=1e-4)

# Check that `prepare` rejects an adaptation time that is neither callable nor a number.
with expect_error(ValidationError, 'time'):
    SpeedAdaptationInteraction('adaptation', target='car', time='slow').prepare()

# Check the general relaxation, which the speed adaptation of traffic is.
test_relaxation_follows_the_exponential_approach()
test_relaxation_reads_a_number_goal_as_its_parameter()
test_michaelis_menten_reads_a_number_vmax_as_its_parameter()
test_field_relaxations_are_the_general_one()
test_relaxation_rejects_a_goal_that_is_no_function_or_number()
