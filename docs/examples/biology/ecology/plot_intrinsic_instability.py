"""
# Intrinsic instability

The resident population fluctuates about 1 until a rare mutation seeds an invader. The invader grows exponentially and
drives the resident population to collapse, although no constant of the system changes.
"""

# %%
# The populations start at `(1.1, 0)` with the constants of Jensen's Figure 13.2, `eta = 0.1`,
# `alpha = beta = nu = 0.01`, and a mutation probability of 0.001 per step, and evolve for 2000 steps. The blueprint
# shows the resident population above the invader.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import exp, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, draw, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class UnstablePopulationsElement(Element):
    """Resident population `x` and invading population `y`.

    Args:
        label:
            The label of the populations.

        x:
            The initial resident population.

        y:
            The initial invading population.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 1.1,
        y: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y


class ResidentMapInteraction(Interaction):
    """Jensen's map of a resident population damped by an invader, equation (13.3).

    At every step `x ← [x - eta (x - X)] exp(-alpha y) + √x sigma chi`, an Ornstein-Uhlenbeck step damped by the
    invader `y`. The noise `chi` is a standard normal value, scaled by the square root of the population size as in
    birth and death processes, and the size is cut at 0.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the populations, with the resident `x` and the invader `y`.

        eta:
            The restoring rate `eta` of the resident population.

        mean:
            The level `X` the resident population returns to.

        alpha:
            The suppression `alpha` of the resident population by the invader.

        sigma:
            The amplitude `sigma` of the noise.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        mean: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta
        self.mean = mean
        self.alpha = alpha
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of the resident population.

        Args:
            context:
                The namespace of the populations, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        x, y = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.y')
        resident = (x - s.get_value('eta') * (x - s.get_value('mean'))) * exp(-s.get_value('alpha') * y) + sqrt(
            x,
        ) * s.get_value('sigma') * draw('chi_x', 'norm')
        self.laws_ = [DynamicLaw(target=x, update=clip(resident, low=0))]


class InvaderMapInteraction(Interaction):
    """Jensen's map of an invading population fed by mutations of a resident, equation (13.4).

    With probability `p` a mutation from the resident `x` adds `nu x` to the invader `y`, and otherwise
    `y ← y (1 + beta) + √y sigma chi'`. The noise `chi'` is a standard normal value, scaled by the square root of the
    population size, and the size is cut at 0.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the populations, with the resident `x` and the invader `y`.

        beta:
            The growth rate `beta` of the invader.

        nu:
            The share `nu` of the resident population that a mutation moves to the invader.

        p:
            The probability of a mutation per step.

        sigma:
            The amplitude `sigma` of the noise.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        nu: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.nu = nu
        self.p = p
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of the invading population.

        Args:
            context:
                The namespace of the populations, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        x, y = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.y')
        grown = y * (1 + s.get_value('beta')) + sqrt(y) * s.get_value('sigma') * draw('chi_y', 'norm')
        self.laws_ = [
            DynamicLaw(
                target=y,
                update=clip(
                    where(draw('mutation', 'bernoulli', p=s.get_value('p')) > 0, y + s.get_value('nu') * x, grown),
                    low=0,
                ),
            ),
        ]


class IntrinsicInstabilitySystem(BaseSystem):
    """Jensen's coupled populations, whose steady state becomes unstable.

    It becomes unstable without a change of the surroundings.

    The resident population fluctuates about its level `X = 1` until a rare mutation seeds the invader. The invader then
    grows by the factor `1 + beta` per step and suppresses the resident, so the trajectory leaves the fixed point `(X,
    0)` along its unstable direction, with eigenvalue `beta`, and the resident declines although no constant has
    changed. The system has the populations `populations.x` and `populations.y`.

    Args:
        x:
            The initial resident population.

        eta:
            The restoring rate of the resident population.

        alpha:
            The suppression of the resident population by the invader.

        beta:
            The growth rate of the invader.

        nu:
            The share of the resident population that a mutation moves to the invader.

        p:
            The probability of a mutation per step.

        sigma:
            The amplitude of the noise.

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
        - Jensen 2023
    """

    _draws = True

    _topics = ('tipping point', 'stochastic', 'discrete map', 'early warning')

    def __init__(
        self,
        *,
        x: float = 1.1,
        eta: float = 0.1,
        alpha: float = 0.01,
        beta: float = 0.01,
        nu: float = 0.01,
        p: float = 0.001,
        sigma: float = 0.01,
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
        self.x = x
        self.eta = eta
        self.alpha = alpha
        self.beta = beta
        self.nu = nu
        self.p = p
        self.sigma = sigma

    def _build_system(self) -> System:
        """Return the system of Jensen's coupled populations."""
        return System(
            self.label,
            components=[
                UnstablePopulationsElement('populations', x=self.x),
                ResidentMapInteraction(
                    'resident',
                    target='populations',
                    eta=self.eta,
                    alpha=self.alpha,
                    sigma=self.sigma,
                ),
                InvaderMapInteraction(
                    'invader',
                    target='populations',
                    beta=self.beta,
                    nu=self.nu,
                    p=self.p,
                    sigma=self.sigma,
                ),
            ],
        )


SYSTEM = 'intrinsic_instability'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/populations/x', name='resident x', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(origin='/populations/y', name='invader y', axis_x=rrb.TimeAxis(view_range=whole_run)),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    IntrinsicInstabilitySystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 10, observers=[observer])
)

# %%
# Leaving the fixed point along its unstable direction
# ----------------------------------------------------
# The fixed point `(1, 0)` of the deterministic part has the eigenvalues `-eta` along the resident axis and `beta`
# along `(-1, (eta + beta) / (alpha X))`. Once seeded, the invader should grow as `(1 + beta)^t`, a straight line of
# slope `log(1 + beta)` on a log scale, and the trajectory in the `xy`-plane should leave the axis `y = 0` and turn
# towards `x = 0`, as in Jensen's Figure 13.2.

times, x, y = (
    np.asarray(trajectory.times),
    trajectory.get_values('populations.x'),
    trajectory.get_values('populations.y'),
)
seeded = int(np.argmax(y > 0))
growth = y[seeded] * (1 + 0.01) ** (times[seeded:] - times[seeded])
fig, (plane, invader) = plt.subplots(1, 2, figsize=(10, 4))
plane.plot(x[seeded:], y[seeded:])
plane.plot(x[:seeded], np.full(seeded, 1e-3), color='grey', label='before the mutation, y = 0')
plane.set_yscale('log')
plane.set_xlabel('resident x')
plane.set_ylabel('invader y')
plane.set_title('The trajectory leaves the fixed point (1, 0)')
plane.legend()
invader.semilogy(times[seeded:], y[seeded:], label='simulation')
invader.semilogy(times[seeded:], growth, '--', color='black', label='(1 + beta)^t')
invader.set_xlabel('step t')
invader.set_ylabel('invader y')
invader.set_title('Exponential growth of the invader')
invader.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the populations leave their fixed point once the invader
# is seeded.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _series(system, until):
    """Return the trajectory of the composite of a system with frames at every step and its observables."""
    composite = system.prepare().system_
    if composite.get_params(deep=False).get('random_state', 0) is None:
        composite.set_params(random_state=0)
    if system.observables:
        composite.set_params(observables=list(system.observables))
    return composite.prepare().simulate(_horizon(until, 1))


check_system(IntrinsicInstabilitySystem(random_state=0))

# Check that the resident population stays near 1 until the invader grows and then declines.
trajectory = _series(IntrinsicInstabilitySystem(), 4000)
x, y = trajectory.get_values('populations.x'), trajectory.get_values('populations.y')
seeded = int(np.argmax(y > 0))
assert 0 < seeded < 3000
assert np.all(np.abs(x[100:seeded] - 1) < 0.15)
assert x[-1] < 0.5
assert y[-1] > 1
