"""
# Oregonator

The Belousov-Zhabotinsky reaction oscillates by relaxation: bromide `y` builds up in a sharp spike, decays slowly
while bromous acid and the catalyst stay low, and spikes again once it falls below a threshold, at a regular period.
"""

# %%
# The example builds `OregonatorSystem` with the standard parameters and integrates it with its tuned LSODA solver,
# since the small `epsilon` and `delta` make it stiff. The run covers five periods, and the default blueprint shows the
# three concentrations in one time series view, where the spikes of bromide dominate.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.core.analysis import events
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

OREGONATOR_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-9)


class OregonatorElement(Element):
    """Reactor of the scaled Oregonator.

    It holds the scaled concentrations of bromous acid, bromide, and the oxidized catalyst.

    The scaled concentrations follow `epsilon dx/dt = q y - x y + x (1 - x)`, `delta dy/dt = -q y - x y + f z`, and
    `dz/dt = x - z`. The reactions of `OregonatorSystem` change the concentrations, and the interaction `scales` holds
    the time scales `epsilon` and `delta` that divide the stoichiometric coefficients of `x` and `y`.

    Args:
        label:
            The label of the reactor.

        x:
            The initial scaled concentration of bromous acid.

        y:
            The initial scaled concentration of bromide.

        z:
            The initial scaled concentration of the oxidized catalyst.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        y: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        z: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class OregonatorSystem(BaseSystem):
    """The scaled Oregonator of the Belousov-Zhabotinsky reaction.

    It is the reduction of the FKN mechanism of the reaction.

    The scaled concentrations of bromous acid `x`, bromide `y`, and the oxidized catalyst `z` follow
    `epsilon dx/dt = q y - x y + x (1 - x)`, `delta dy/dt = -q y - x y + f z`, and `dz/dt = x - z`. The five reactions
    of the mechanism, bromate with bromide `Y -> X` at `q y`, bromous acid with bromide `X + Y -> 0` at `x y`, the
    autocatalysis `X -> 2X + Z` at `x`, the disproportionation `2X -> 0` at `x^2`, and the reduction of the catalyst
    `Z -> f Y` at `z`, change `x` and `y` by stoichiometric coefficients scaled by `1 / epsilon` and `1 / delta`. With
    the standard parameters the reaction settles on a relaxation limit cycle, and the small `epsilon` and `delta` make
    it stiff. The concentrations are `reactor.x`, `reactor.y`, and `reactor.z`. The interaction `scales` holds
    `epsilon` and `delta`, which every reaction reads, bromate with bromide holds `q`, and the reduction holds `f`.

    Args:
        x:
            The initial scaled concentration of bromous acid.

        y:
            The initial scaled concentration of bromide.

        z:
            The initial scaled concentration of the oxidized catalyst.

        epsilon:
            The ratio of the time scales of bromous acid and the catalyst.

        delta:
            The ratio of the time scales of bromide and the catalyst.

        q:
            The ratio of rate constants that sets the lowest bromous acid concentration.

        f:
            The stoichiometric factor of bromide production from the catalyst.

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
        - Field and Noyes 1974
        - Field, Körös, and Noyes 1972
        - Tyson 1985
        - Trzaska 2023
    """

    _topics = ('ode', 'oscillation', 'relaxation oscillation', 'stiff', 'Belousov-Zhabotinsky')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.1,
        z: float = 0.1,
        epsilon: float = 0.04,
        delta: float = 4e-4,
        q: float = 8e-4,
        f: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = OREGONATOR_SOLVER,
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
        self.y = y
        self.z = z
        self.epsilon = epsilon
        self.delta = delta
        self.q = q
        self.f = f

    @staticmethod
    def _get_x_scale(s: SimpleNamespace) -> Expression:
        """Return the stoichiometric coefficient `1 / epsilon` of the scaled bromous acid."""
        return 1 / s.scales.epsilon

    @staticmethod
    def _get_y_scale(s: SimpleNamespace) -> Expression:
        """Return the stoichiometric coefficient `1 / delta` of the scaled bromide."""
        return 1 / s.scales.delta

    @staticmethod
    def _get_y_yield(s: SimpleNamespace) -> Expression:
        """Return the stoichiometric coefficient `f / delta` of the scaled bromide.

        It is the bromide made from the oxidized catalyst.
        """
        return s.f / s.scales.delta

    @staticmethod
    def _get_bromate_bromide(s: SimpleNamespace) -> Expression:
        """Return the propensity `q y` of the reaction of bromate with bromide."""
        return s.q * s.target.y

    @staticmethod
    def _get_bromous_bromide(s: SimpleNamespace) -> Expression:
        """Return the propensity `x y` of the reaction of bromous acid with bromide."""
        return s.target.x * s.target.y

    @staticmethod
    def _get_disproportionation(s: SimpleNamespace) -> Expression:
        """Return the propensity `x^2` of the disproportionation of bromous acid."""
        return s.target.x**2

    def _build_system(self) -> System:
        """Return the reactor and the five reactions of the Oregonator."""
        reactor = OregonatorElement('reactor', x=self.x, y=self.y, z=self.z)
        return System(
            self.label,
            elements=[reactor],
            interactions=[
                Interaction(
                    'scales',
                    roles={'target': 'reactor'},
                    params={'epsilon': self.epsilon, 'delta': self.delta},
                ),
                ReactionInteraction(
                    'bromate_bromide',
                    target='reactor',
                    reactants={'y': self._get_y_scale},
                    products={'x': self._get_x_scale},
                    propensity=self._get_bromate_bromide,
                    params={'q': self.q},
                ),
                ReactionInteraction(
                    'bromous_bromide',
                    target='reactor',
                    reactants={'x': self._get_x_scale, 'y': self._get_y_scale},
                    propensity=self._get_bromous_bromide,
                ),
                ReactionInteraction(
                    'autocatalysis',
                    target='reactor',
                    products={'x': self._get_x_scale, 'z': 1},
                    modifiers={'x': 1},
                ),
                ReactionInteraction(
                    'disproportionation',
                    target='reactor',
                    reactants={'x': self._get_x_scale},
                    propensity=self._get_disproportionation,
                ),
                ReactionInteraction(
                    'catalyst_reduction',
                    target='reactor',
                    reactants={'z': 1},
                    products={'y': self._get_y_yield},
                    params={'f': self.f},
                ),
            ],
        )


SYSTEM = 'oregonator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = OregonatorSystem().prepare().simulate(horizon=np.arange(601) * 0.05, observers=[observer])

# %%
# Limit cycle and period
# ----------------------
# On the relaxation limit cycle the concentrations span orders of magnitude, so the orbit is drawn on logarithmic
# axes. After the first transient spike, every spike of bromide above ten should start one period after the previous
# one, so the intervals between spikes should be equal.

times, x, y, z = (
    trajectory.times,
    trajectory.get_values('reactor.x'),
    trajectory.get_values('reactor.y'),
    trajectory.get_values('reactor.z'),
)
spikes = events(trajectory, kind_params={'threshold': 10.0}, variables=['reactor.y']).starts
periods = np.diff(spikes[1:])
fig, (orbit, intervals) = plt.subplots(1, 2, figsize=(10, 4))
cycle = times > spikes[1]
orbit.loglog(x[cycle], y[cycle])
orbit.set_xlabel('bromous acid x')
orbit.set_ylabel('bromide y')
orbit.set_title('Relaxation limit cycle')
intervals.plot(np.arange(1, len(periods) + 1), periods, 'o-')
intervals.axhline(periods.mean(), color='black', linestyle='--', label=f'mean period {periods.mean():.2f}')
intervals.set_ylim(0, 1.5 * periods.max())
intervals.set_xlabel('spike')
intervals.set_ylabel('time to the next spike')
intervals.set_title('The spikes repeat at one period')
intervals.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, settles on a relaxation limit cycle of stable period, and
# holds its scales and rates on the reactions.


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


def _run(system, until, dt, *, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def _upward_crossings(times, values, level):
    """Return the interpolated times where a series crosses a level upwards."""
    below, above = values[:-1], values[1:]
    rising = np.flatnonzero((below < level) & (above >= level))
    fractions = (level - below[rising]) / (above[rising] - below[rising])
    return times[rising] + fractions * (times[rising + 1] - times[rising])


check_system(OregonatorSystem())

oscillating = _run(OregonatorSystem(), until=25.0, dt=0.02)
late = oscillating.times > 5.0
bromous = oscillating.get_values('reactor.x')[late]
cycle_periods = np.diff(_upward_crossings(oscillating.times[late], bromous, 0.1))
assert len(cycle_periods) >= 2
assert np.ptp(cycle_periods) < 0.01 * cycle_periods.mean()
assert bromous.max() / bromous.min() > 100

oregonator = OregonatorSystem(epsilon=0.05, f=0.8).prepare().system_.get_params()
assert (oregonator['scales__epsilon'], oregonator['catalyst_reduction__f']) == (0.05, 0.8)
