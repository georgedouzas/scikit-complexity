"""
# Echo state network

Two copies of a reservoir of 200 leaky tanh units, started from different random activities and driven by the same
sine, forget where they started: within a few dozen steps the activity of every unit becomes the same in both copies,
a function of the input history alone. This echo state property is what lets a trained readout use the reservoir.
"""

# %%
# The recurrent weights are sparse and Gaussian with spectral radius 0.9, and every unit leaks with rate 0.3. The
# primary view shows three units in both copies, one colour per unit, whose two lines merge as the copies forget
# their initial activities.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
import scipy.sparse
from sage.all__sagemath_symbolics import sin, tanh
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state


class ReservoirUnitElement(Element):
    """Leaky tanh unit of an echo state network.

    It holds its activity.

    The `ReservoirInteraction` of `EchoStateNetworkSystem` sets `r(t + 1) = (1 - a) r + a tanh(sum_j W_ij r_j + w u(t))`
    with the input `u(t) = A sin(f t)`, and holds the leak `a`, the amplitude `A`, the frequency `f`, and the input
    weight `w` of every unit.

    Args:
        label:
            The label of the unit or the group.

        r:
            The initial activity.

        n_members:
            The number of units, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        r: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.r = r


class ReservoirInteraction(Interaction):
    """Leaky tanh map of the units of an echo state network, driven by a sine input.

    Every unit takes `r(t + 1) = (1 - a) r + a tanh(sum_j W_ij r_j + w u(t))` with the input `u(t) = A sin(f t)`. The
    recurrent weights `W` are a fixed matrix of the reservoir, and the input weight `w` is a parameter of every unit.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of units.

        weights:
            The recurrent weights `W`, one row per unit, a NumPy array or a SciPy sparse matrix, or `None` for none.

        leak:
            The leak rate `a`.

        amplitude:
            The amplitude `A` of the input.

        frequency:
            The angular frequency `f` of the input.

        w_in:
            The input weight `w` of every unit.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        weights: scipy.sparse.csr_array | npt.ArrayLike | None = None,
        leak: Annotated[float, RealSet.closed(0, 1)] = 0.3,
        amplitude: float = 1.0,
        frequency: float = 0.2,
        w_in: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.weights = weights
        self.leak = leak
        self.amplitude = amplitude
        self.frequency = frequency
        self.w_in = w_in

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the leaky tanh map of every unit as its law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        unit, s = context.target, context
        recurrent = 0 if self.weights is None else reduction(unit.r, weights=self.weights)
        drive = recurrent + s.w_in * s.amplitude * sin(s.frequency * s.t)
        self.laws_: list[BaseLaw] = [UpdateLaw(unit.r, (1 - s.leak) * unit.r + s.leak * tanh(drive))]


class EchoStateNetworkSystem(BaseSystem):
    """An echo state network, a reservoir of leaky tanh units driven by a sine.

    The recurrent weights are sparse and Gaussian, drawn with ReservoirPy of the extra `learning` and scaled to a
    spectral radius below 1, so the reservoir has the echo state property: its activities forget their initial values
    and become a function of the input history alone. A readout trained on these activities, as
    `skcomplex.core.analysis.reservoir` does, turns the reservoir into a forecaster. The system has the group `units` of
    activities `r`, one per unit.

    Args:
        n_units:
            The number of units.

        spectral_radius:
            The largest modulus of the eigenvalues of the recurrent weights.

        leak:
            The leak rate of every unit, 1 for units without memory of their own.

        connectivity:
            The share of the recurrent weights that are not zero.

        input_scaling:
            The scale of the input weights, drawn uniformly from `[-input_scaling, input_scaling]`.

        amplitude:
            The amplitude of the sine input.

        frequency:
            The angular frequency of the sine input, per step.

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
        - Jaeger 2001
        - Cestnik and Martens 2025
    """

    _topics = ('neural network', 'reservoir computing', 'echo state', 'discrete map')
    _extras = ('learning',)

    def __init__(
        self,
        *,
        n_units: int = 200,
        spectral_radius: float = 0.9,
        leak: float = 0.3,
        connectivity: float = 0.1,
        input_scaling: float = 1.0,
        amplitude: float = 1.0,
        frequency: float = 0.2,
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
        self.n_units = n_units
        self.spectral_radius = spectral_radius
        self.leak = leak
        self.connectivity = connectivity
        self.input_scaling = input_scaling
        self.amplitude = amplitude
        self.frequency = frequency

    @staticmethod
    def _get_recurrent_weights(
        n_units: int,
        connectivity: float,
        spectral_radius: float,
        rng: np.random.Generator,
    ) -> scipy.sparse.csr_array:
        """Return sparse Gaussian recurrent weights scaled to a spectral radius."""
        mat_gen = load_extra('reservoirpy.mat_gen', 'learning', f'The system {'EchoStateNetworkSystem'}')
        weights = mat_gen.normal(n_units, n_units, connectivity=connectivity, sr=spectral_radius, seed=rng)
        return scipy.sparse.csr_array(weights)

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        weights = self._get_recurrent_weights(self.n_units, self.connectivity, self.spectral_radius, rng)
        units = ReservoirUnitElement('units', r=rng.uniform(-1.0, 1.0, self.n_units), n_members=self.n_units)
        reservoir = ReservoirInteraction(
            'reservoir',
            target='units',
            weights=weights,
            leak=self.leak,
            amplitude=self.amplitude,
            frequency=self.frequency,
            w_in=rng.uniform(-self.input_scaling, self.input_scaling, self.n_units),
        )
        return System(self.label, elements=[units], interactions=[reservoir])


SYSTEM = 'echo_state_network'
UNITS = (0, 2, 4)
COLORS = ((31, 119, 180), (255, 127, 14), (44, 160, 44))

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/copies', name='three units in two copies', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = EchoStateNetworkSystem(n_units=200, spectral_radius=0.9, leak=0.3, random_state=0)
first = system.prepare().simulate(observers=[observer], horizon=100)
start = np.random.default_rng(1).uniform(-1.0, 1.0, 200)
second = system.prepare({'units.r': start}).simulate(horizon=100)
time = [rr.TimeColumn('sim_time', duration=first.times)]
for copy, trajectory in (('first', first), ('second', second)):
    for unit, color in zip(UNITS, COLORS, strict=True):
        observer.recording_.log(
            f'copies/{copy}/unit_{unit}',
            rr.SeriesLines(colors=[color], names=f'unit {unit}, {copy} copy'),
            static=True,
        )
        observer.recording_.send_columns(
            f'copies/{copy}/unit_{unit}',
            indexes=time,
            columns=rr.Scalars.columns(scalars=trajectory.get_values('units.r')[:, unit]),
        )
observer.recording_.flush()

# %%
# Forgetting the initial state
# ----------------------------
# The distance between the activities of two copies driven by the same input should fall exponentially, by orders of
# magnitude per hundred steps, while the spectral radius stays below 1, and slower as it nears 1. With a spectral
# radius well above 1 the reservoir keeps dynamics of its own, and the distance need not fall.

fig, (activity, distance) = plt.subplots(1, 2, figsize=(10, 4))
for unit in UNITS:
    (line,) = activity.plot(first.times, first.get_values('units.r')[:, unit], label=f'unit {unit}')
    activity.plot(second.times, second.get_values('units.r')[:, unit], '--', color=line.get_color())
activity.set_xlabel('step t')
activity.set_ylabel('activity r')
activity.set_title('Two copies, solid and dashed')
activity.legend()
for radius in (0.5, 0.9, 2.0):
    copies = EchoStateNetworkSystem(n_units=200, spectral_radius=radius, leak=0.3, random_state=0)
    one = copies.prepare().simulate(horizon=np.arange(301.0)).get_values('units.r')
    two = copies.prepare({'units.r': start}).simulate(horizon=np.arange(301.0)).get_values('units.r')
    distance.semilogy(np.arange(301), np.linalg.norm(one - two, axis=1) + 1e-16, label=f'spectral radius {radius}')
distance.set_xlabel('step t')
distance.set_ylabel('distance between the copies')
distance.set_title('The echo state property')
distance.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the reservoir has the echo state property below spectral
# radius 1 and learns its readout.

check_system(EchoStateNetworkSystem(n_units=200, spectral_radius=0.9, leak=0.3, random_state=0))

# Two runs of the reservoir from different initial states converge, the echo state property.
system = EchoStateNetworkSystem(n_units=100, spectral_radius=0.9, random_state=0)
first = system.prepare().simulate(horizon=200).get_values('units.r')
other = np.random.default_rng(1).uniform(-1.0, 1.0, 100)
second = system.prepare({'units.r': other}).simulate(horizon=200).get_values('units.r')
distance = np.linalg.norm(first - second, axis=1)
assert distance[-1] < 1e-6 * distance[0]
assert np.all(np.diff(distance[::20]) < 0)

# The leak and the input are parameters of the reservoir map, set by nested name.
built = EchoStateNetworkSystem(n_units=20, leak=0.5, amplitude=2.0, random_state=0).prepare().system_
params = built.get_params()
assert (params['reservoir__leak'], params['reservoir__amplitude'], params['reservoir__frequency']) == (
    0.5,
    2.0,
    0.2,
)
assert 'units__leak' not in params
frozen = built.set_params(reservoir__leak=1e-12).prepare().simulate(horizon=5).get_values('units.r')
assert np.allclose(frozen[-1], frozen[0], atol=1e-9)

# The reservoir holds the input weight of every unit, and units of no input weight stay silent.
built = EchoStateNetworkSystem(n_units=20, random_state=0).prepare().system_
assert np.shape(built.get_params()['reservoir__w_in']) == (20,)
built.set_params(reservoir__w_in=np.zeros(20), reservoir__weights=None)
silent = built.prepare().simulate(horizon=30).get_values('units.r')
assert np.abs(silent[-1]).max() < np.abs(silent[0]).max()
