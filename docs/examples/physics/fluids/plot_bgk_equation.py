"""
# BGK shock tube

The Bhatnagar-Gross-Krook equation replaces binary collisions by a relaxation towards the Maxwellian with the same
density, momentum, and energy. A gas starts from the two states of the Sod shock tube, on either side of the middle of
a unit interval, and a rarefaction, a contact discontinuity, and a shock emerge. The image shows the density over
position and velocity, and the chart shows the density over position.
"""

# %%
# The example builds `BGKEquationSystem` with its default Knudsen number of 0.01, 100 positions, and 32
# velocities. The registered stepper splits the streaming, advanced by a strong-stability-preserving Runge-Kutta method,
# from the relaxation, and the observer saves every frame of 0.005 up to `t = 0.2`, with the default blueprint.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression
from scipy.optimize import brentq

from shared.checks import check_system, expect_error
from shared.general.dynamics import RelaxationInteraction
from shared.physics.fields import AdvectionInteraction, PhaseSpaceDensityElement
from shared.physics.kinetic_equations import GasDensityElement
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import coordinate, divergence, maximum_entropy
from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver, ScipyODESolver, SDESolver, StrangSplittingSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

BGK_EQUATION_SOLVER = StrangSplittingSolver(
    RungeKuttaSolver(method='ssprk', dt=0.01),
    RungeKuttaSolver(dt=0.005),
    0.005,
)


class RelaxationTimeInteraction(RelaxationInteraction):
    """Relaxation of a state towards a goal over a relaxation time.

    The state follows `x' = (goal - x) / time`, with the noise `noise dW` when one is given. With a constant goal and
    time this is the Ornstein-Uhlenbeck process, whose stationary variance is `noise**2 time / 2`. It is Newton
    cooling, a belief adapting to news, or the BGK collision term of a gas. The goal, the time, and the noise are
    numbers or functions of the namespace of the interaction, and a goal that is a number applies to every component
    of a vector state.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state relaxes.

        state:
            The name of the state of the target that relaxes.

        goal:
            A function of the namespace that returns the goal, or a number.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.

        noise:
            A function of the namespace that returns the amplitude of the noise, a number, or `None` for no noise.

    Raises:
        ValidationError:
            A goal, a time, or a noise is neither callable nor a number.
    """


class BhatnagarGrossKrookInteraction(RelaxationTimeInteraction):
    """Relaxation of Bhatnagar, Gross, and Krook of a density.

    The density relaxes towards the maximum-entropy density with its moments.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field on a phase space.

        state:
            The name of the state of the density.

        axes:
            The names of the velocity axes.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        axes: Sequence[str] = ('v',),
        time: Callable[[SimpleNamespace], object] | float = 1.0,
    ) -> None:
        super().__init__(label, target=target, state=state, goal=0.0, time=time)
        self.axes = axes

    def _get_goal(self, namespace: SimpleNamespace) -> object:
        """Return the maximum-entropy density with the moments of the state of the target."""
        return maximum_entropy(getattr(namespace.target, self.state), axes=self.axes)


class BGKEquationSystem(BaseSystem):
    """The BGK equation of the Sod shock tube over one position and one velocity axis.

    The density relaxes at every position towards the maximum-entropy density with its density, momentum, and energy,
    and the gas starts from the two states of the shock tube of Sod on either side of the middle of a unit interval. As
    the Knudsen number falls the density moment tends to the Euler solution with the adiabatic index 3 of one velocity
    dimension. The system has the density `gas.x`.

    Args:
        positions:
            The number of positions.

        velocities:
            The number of points of the velocity axis.

        knudsen:
            The Knudsen number, the relaxation time.

        half_width:
            The half-width of the velocity axis.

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
            The solver of the problem: `'auto'` for the steps the system chooses, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bhatnagar, Gross, and Krook 1954
        - Mieussens 2000
        - Sod 1978
    """

    _topics = ('field', 'kinetic', 'phase space', 'shocks', 'pde')

    def __init__(
        self,
        *,
        positions: int = 100,
        velocities: int = 32,
        knudsen: float = 0.01,
        half_width: float = 6.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BGK_EQUATION_SOLVER,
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
        self.positions = positions
        self.velocities = velocities
        self.knudsen = knudsen
        self.half_width = half_width

    @staticmethod
    def _get_maxwellian(
        density: npt.NDArray[np.float64],
        mean: npt.NDArray[np.float64],
        temperature: npt.NDArray[np.float64],
        speeds: npt.NDArray[np.floating],
    ) -> npt.NDArray[np.float64]:
        """Return the Maxwellian of densities, mean velocities, and temperatures.

        The Maxwellian is over a velocity axis, a row each.
        """
        rows = (speeds[None, :] - mean[:, None]) ** 2 / (2 * temperature[:, None])
        return density[:, None] * np.exp(-rows) / np.sqrt(2 * np.pi * temperature[:, None])

    @staticmethod
    def _get_streaming(_: SimpleNamespace) -> list[Expression]:
        """Return the drift of free streaming over one position and one velocity axis."""
        return [coordinate('v'), 0]

    def _build_system(self) -> System:
        """Return the system of the Sod shock tube over one position and one velocity axis."""
        position = LatticeSpace(
            (self.positions,),
            spacing=1.0 / self.positions,
            boundary='reflecting',
            discretization='finite-volume',
        )
        space = PhaseSpace(position, [('v', self.velocities, -self.half_width, self.half_width, False)]).prepare()
        left = np.arange(self.positions) < self.positions // 2
        density = np.where(left, 1.0, 0.125)
        temperature = np.where(left, 1.0, 0.8)
        values = self._get_maxwellian(density, np.zeros(self.positions), temperature, space.coordinates_['v'])
        gas = GasDensityElement('gas', x=values.ravel(), space=space)
        stream = AdvectionInteraction('stream', target='gas', state='x', drift=self._get_streaming)
        relax = BhatnagarGrossKrookInteraction('relax', target='gas', axes=('v',), time=self.knudsen)
        return System(
            self.label,
            elements=[gas],
            interactions=[stream, relax],
        )


SYSTEM = 'bgk_equation'

system = BGKEquationSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = StrangSplittingSolver(RungeKuttaSolver(method='ssprk', dt=0.01), RungeKuttaSolver(dt=0.005), 0.005)
simulation = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(41) * 0.005, observers=[observer])

# %%
# The fluid limit
# ---------------
# As the Knudsen number falls, collisions keep the gas closer to a local Maxwellian, so the density moment should tend
# to the exact solution of the Euler equations with the adiabatic index 3 of one velocity dimension, with the sharp
# edges of its contact and its shock, though the finite-volume streaming still rounds them. At a large Knudsen number
# the gas barely collides, and free streaming alone should smear the two states into a ramp, with small steps from the
# discrete velocities.


def euler_density(points, time, gamma):
    """Return the density of the exact Euler solution of the Sod shock tube, with the discontinuity at zero."""
    left, right = (1.0, 1.0), (0.125, 0.1)
    sound_left = np.sqrt(gamma * left[1] / left[0])
    ratio = (gamma - 1) / (gamma + 1)

    def speed_mismatch(pressure):
        fan = 2 * sound_left / (gamma - 1) * ((pressure / left[1]) ** ((gamma - 1) / (2 * gamma)) - 1)
        return fan + (pressure - right[1]) * np.sqrt((1 - ratio) / right[0] / (pressure + ratio * right[1]))

    star = brentq(speed_mismatch, 1e-6, 1.0)
    speed = 2 * sound_left / (gamma - 1) * (1 - (star / left[1]) ** ((gamma - 1) / (2 * gamma)))
    density_left = left[0] * (star / left[1]) ** (1 / gamma)
    density_right = right[0] * (star / right[1] + ratio) / (star / right[1] * ratio + 1)
    shock = density_right * speed / (density_right - right[0])
    tail = speed - np.sqrt(gamma * star / density_left)
    rays = points / time
    fan = left[0] * (2 / (gamma + 1) - ratio / sound_left * rays) ** (2 / (gamma - 1))
    return np.select(
        [rays < -sound_left, rays < tail, rays < speed, rays < shock],
        [left[0], fan, density_left, density_right],
        right[0],
    )


positions, velocities = 200, 48
centres = (np.arange(positions) + 0.5) / positions
fig, axis = plt.subplots(figsize=(7, 4))
for knudsen, step in ((1.0, 2e-3), (1e-2, 2e-3), (1e-4, 2e-4)):
    fine = BGKEquationSystem(positions=positions, velocities=velocities, knudsen=knudsen)
    stepper = StrangSplittingSolver(RungeKuttaSolver(method='ssprk', dt=0.001), RungeKuttaSolver(dt=step), dt=0.001)
    trajectory = fine.set_params(solver=stepper).prepare().simulate(horizon=np.arange(2) * 0.2)
    density = trajectory.get_values('gas.x')[-1].reshape(positions, velocities).sum(axis=1) * 12.0 / velocities
    axis.plot(centres, density, label=f'Knudsen {knudsen:g}')
axis.plot(centres, euler_density(centres - 0.5, 0.2, gamma=3.0), 'k--', label='exact Euler solution')
axis.set_xlabel('position')
axis.set_ylabel('density at t = 0.2')
axis.set_title('The density tends to the Euler solution as collisions speed up')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and near the fluid limit it matches the exact Euler
# solution of the Sod shock tube within 2 percent. `RelaxationTimeInteraction` is the general relaxation of
# `shared.general.dynamics` under its physics name, reaching the Ornstein-Uhlenbeck variance and following a
# moving goal. The advection and the phase-space density of `shared.physics.fields` are checked last.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def sod_density(points, time, gamma):
    """Return the density of the exact Euler solution of the Sod shock tube at points around the discontinuity."""
    left, right = (1.0, 1.0), (0.125, 0.1)
    sound = [np.sqrt(gamma * pressure / density) for density, pressure in (left, right)]

    def right_jump(pressure):
        factor = np.sqrt((2 / ((gamma + 1) * right[0])) / (pressure + (gamma - 1) / (gamma + 1) * right[1]))
        return (pressure - right[1]) * factor

    def left_fan(pressure):
        return 2 * sound[0] / (gamma - 1) * ((pressure / left[1]) ** ((gamma - 1) / (2 * gamma)) - 1)

    star = brentq(lambda pressure: left_fan(pressure) + right_jump(pressure), 1e-6, 1.0)
    speed = -left_fan(star)
    ratio = (gamma - 1) / (gamma + 1)
    density_left = left[0] * (star / left[1]) ** (1 / gamma)
    density_right = right[0] * (star / right[1] + ratio) / (star / right[1] * ratio + 1)
    shock = (density_right * speed) / (density_right - right[0])
    tail = speed - np.sqrt(gamma * star / density_left)
    head = -sound[0]
    rays = points / time
    fan = left[0] * (2 / (gamma + 1) - (gamma - 1) / ((gamma + 1) * sound[0]) * rays) ** (2 / (gamma - 1))
    return np.select(
        [rays < head, rays < tail, rays < speed, rays < shock],
        [left[0], fan, density_left, density_right],
        right[0],
    )


CELLS = 64


def _advect(*interactions, discretization='finite-volume', label='tube'):
    """Return the tracer of a periodic field that starts from a bump."""
    spacing = 1 / CELLS
    centers = (np.arange(CELLS) + 0.5) * spacing
    values = {'u': np.exp(-(((centers - 0.5) / 0.1) ** 2)), 'v': 1.0 + 0.5 * np.sin(2 * np.pi * centers)}
    space = LatticeSpace((CELLS,), spacing=spacing, boundary='periodic', discretization=discretization)
    field = Element(label, values=values, space=space)
    system = System(elements=[field], interactions=list(interactions)).prepare()
    return system.simulate(horizon=_horizon(0.2, 0.05)).get_values(f'{label}.u')


check_system(BGKEquationSystem())
positions, velocities = 200, 48
shock_tube = BGKEquationSystem(positions=positions, velocities=velocities, knudsen=1e-4)
splitting = StrangSplittingSolver(RungeKuttaSolver(method='ssprk', dt=0.001), RungeKuttaSolver(dt=2e-4), dt=0.001)
shocked = shock_tube.set_params(solver=splitting).prepare().simulate(_horizon(0.2, 0.2))
values = shocked.get_values('gas.x')[-1].reshape(positions, velocities)
density = values.sum(axis=1) * 12.0 / velocities
exact = sod_density((np.arange(positions) + 0.5) / positions - 0.5, 0.2, gamma=3.0)
assert np.abs(density - exact).sum() / np.abs(exact).sum() < 0.02

assert issubclass(RelaxationTimeInteraction, RelaxationInteraction)
theta, sigma = 2.0, 0.6
process = RelaxationTimeInteraction('ou', target='walkers', state='n', goal=0.0, time=1 / theta, noise=sigma)
walkers = System(
    elements=[Element('walkers', values={'n': np.zeros(20_000)}, n_members=20_000)],
    interactions=[process],
    solver=SDESolver(dt=0.005),
    random_state=0,
)
values = walkers.prepare().simulate(horizon=_horizon(6, 0.5)).get_values('walkers.n')[-4:]
assert math.isclose(values.var(axis=1).mean(), sigma**2 / (2 * theta), rel_tol=0.05)
assert abs(values.mean()) <= 0.01
belief = System(
    elements=[Element('belief', values={'x': 0.0})],
    interactions=[RelaxationTimeInteraction('adaptation', target='belief', goal=lambda s: s.t, time=2.0)],
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
adapted = belief.prepare().simulate(horizon=_horizon(3, 0.5))
expected = adapted.times - 2.0 * (1 - np.exp(-adapted.times / 2.0))
np.testing.assert_allclose(adapted.get_values('belief.x'), expected, rtol=1e-7, atol=1e-9)
point = System(
    elements=[Element('point', values={'x': np.array([0.0, 2.0])})],
    interactions=[RelaxationTimeInteraction('relaxation', target='point', goal=1.0, time=0.1)],
)
np.testing.assert_allclose(
    point.prepare().simulate(horizon=_horizon(5, 5)).get_values('point.x')[-1],
    [1.0, 1.0],
    rtol=1e-6,
)
with expect_error(ValidationError, 'goal'):
    RelaxationTimeInteraction('ou', target='walkers', goal='zero').prepare()

advection = AdvectionInteraction('drift', target='tube', state='u', drift=lambda s: s.target.v)
flux = Interaction(
    'drift',
    roles={'target': 'tube'},
    laws=lambda s: [RateLaw(s.target.u, -divergence([s.target.v * s.target.u]))],
)
values = _advect(advection)
np.testing.assert_allclose(values, _advect(flux), atol=1e-12)
np.testing.assert_allclose(values.sum(axis=1), values[0].sum(), rtol=1e-12)
values = _advect(
    AdvectionInteraction('drift', target='tube', state='u', drift=lambda s: [1.0]),
    discretization='spectral',
)
assert math.isclose(values[-1].sum(), values[0].sum(), rel_tol=1e-9)
assert not np.allclose(values[-1], values[0])
with expect_error(ValidationError, 'drift'):
    AdvectionInteraction('drift', target='tube', drift=1.0).prepare()
renamed = AdvectionInteraction('drift', target='pipe', state='u', drift=lambda s: s.target.v)
np.testing.assert_allclose(_advect(renamed, label='pipe'), _advect(advection))

phase_space = PhaseSpace(LatticeSpace(4, discretization='finite-volume'), [('v', 3, -1.0, 1.0, False)])
density = np.linspace(0.1, 1.2, 12)
held = System(elements=[PhaseSpaceDensityElement('gas', x=density, space=phase_space)]).prepare()
np.testing.assert_allclose(held.simulate(horizon=np.arange(2.0)).get_values('gas.x')[-1], density)
with expect_error(ValidationError):
    System(elements=[PhaseSpaceDensityElement('a', x=-1.0)]).prepare()
