"""
# Koopman model predictive control

Three nonlinear plants follow a reference they would miss on their own. The controller knows no equation of a plant.
It lifts the states to monomials, predicts with a linear surrogate fitted to runs under a random input, and solves a
bounded least-squares problem at every sample. The primary view shows the forced Duffing oscillator tracking `-sin(t)`.
"""

# %%
# The factory identifies a linear system by `identify(runs, method='dmd')`, with the dictionary `PolynomialFeatures(3)`
# and the input `input.u`, from 100 runs of 1000 samples each under a random binary input, as the review of Brunton
# et al. does. The system then nests the
# controller, whose update steps once per sample, and the plant, whose rates run in continuous time, and
# `CoSimulationSolver` holds the input between samples. One time unit of a run is one sample, 0.1 time units of the
# Duffing oscillator.

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import SR, Expression, cos, sin
from sage.sets.real_set import RealSet
from scipy.optimize import lsq_linear
from sklearn.base import TransformerMixin
from sklearn.preprocessing import PolynomialFeatures

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.enums import FormKind
from skcomplex.errors import ValidationError
from skcomplex.experiments import identify
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Call, Observable, Role, check_random_state

DUFFING_A, DUFFING_B, DUFFING_D = 1.0, -1.0, -0.3
DUFFING_FORCE, DUFFING_FREQUENCY = 0.5, 1.2
VAN_DER_POL_MU = 2.0
MOTOR_LA, MOTOR_RA, MOTOR_KM, MOTOR_J, MOTOR_B, MOTOR_TAU, MOTOR_UA = 0.314, 12.345, 0.253, 0.00441, 0.00732, 1.47, 60.0


def _duffing_rates(plant: SimpleNamespace, control: Expression, t: Expression, step: float) -> tuple[Expression, ...]:
    """Return the rates per sample of the forced Duffing oscillator.

    The oscillator is that of the review of Brunton et al., figure 6.6. The second derivative is
    `x'' = a x + b x^3 + d x' + f cos(w t) + (3 + cos(x)) u`.
    """
    force = DUFFING_FORCE * cos(DUFFING_FREQUENCY * step * t)
    gain = 3 + cos(plant.x)
    acceleration = DUFFING_A * plant.x + DUFFING_B * plant.x**3 + DUFFING_D * plant.y + force + gain * control
    return step * plant.y, step * acceleration


def _van_der_pol_rates(
    plant: SimpleNamespace,
    control: Expression,
    t: Expression,
    step: float,
) -> tuple[Expression, ...]:
    """Return the rates per sample of the Van der Pol oscillator.

    The oscillator is `x'' = mu (1 - x^2) x' - x + u`.
    """
    acceleration = VAN_DER_POL_MU * (1 - plant.x**2) * plant.y - plant.x + control
    return step * plant.y, step * acceleration


def _motor_rates(plant: SimpleNamespace, control: Expression, t: Expression, step: float) -> tuple[Expression, ...]:
    """Return the rates per sample of a bilinear DC motor.

    They are the rates of the current and the angular velocity.
    """
    current = -MOTOR_RA / MOTOR_LA * plant.x - MOTOR_KM / MOTOR_LA * plant.y * control + MOTOR_UA / MOTOR_LA
    velocity = -MOTOR_B / MOTOR_J * plant.y + MOTOR_KM / MOTOR_J * plant.x * control - MOTOR_TAU / MOTOR_J
    return step * current, step * velocity


def _sine_reference(t: float) -> float:
    """Return the reference `-sin(t)` of the two oscillators."""
    return -math.sin(t)


def _cosine_reference(t: float) -> float:
    """Return the reference `cos(2 pi t / 3) / 2` of the motor."""
    return 0.5 * math.cos(2.0 * math.pi * t / 3.0)


def _symbolic_sine_reference(time: Expression) -> Expression:
    """Return the symbolic reference `-sin(t)` of the two oscillators."""
    return -sin(time)


def _symbolic_cosine_reference(time: Expression) -> Expression:
    """Return the symbolic reference `cos(2 pi t / 3) / 2` of the motor."""
    return cos(2 * math.pi * time / 3) / 2


@dataclass(frozen=True)
class _PlantCase:
    """Plant of the system with its rates and its control settings.

    The settings are the sampling, input limit, start domain, horizon, weight, and reference.
    """

    rates: Callable[..., tuple[Expression, ...]]
    step: float
    limit: float
    low: float
    high: float
    horizon: int
    weight: float
    reference: Callable[[float], float]
    symbolic_reference: Callable[[Expression], Expression]


PLANTS = {
    'duffing': _PlantCase(_duffing_rates, 0.1, 0.5, -1.5, -1.0, 10, 0.1, _sine_reference, _symbolic_sine_reference),
    'van_der_pol': _PlantCase(
        _van_der_pol_rates,
        0.1,
        5.0,
        -2.0,
        2.0,
        30,
        0.01,
        _sine_reference,
        _symbolic_sine_reference,
    ),
    'motor': _PlantCase(
        _motor_rates,
        0.01,
        4.0,
        -1.0,
        1.0,
        10,
        0.1 / 16.0,
        _cosine_reference,
        _symbolic_cosine_reference,
    ),
}


class ControlInputElement(Element):
    """Control input that a plant reads, scaled to the interval from -1 to 1.

    Args:
        label:
            The label of the input.

        u:
            The value of the input.
    """

    def __init__(self, label: str, *, u: Annotated[float, RealSet.closed(-1, 1)] = 0.0) -> None:
        super().__init__(label)
        self.u = u


class PlantStateElement(Element):
    """State of a plant with two variables, whose rates `PlantInteraction` gives.

    Args:
        label:
            The label of the plant.

        x:
            The value of the first variable.

        y:
            The value of the second variable, the output that tracks the reference.
    """

    def __init__(self, label: str, *, x: float = 0.0, y: float = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y


class PlantInteraction(Interaction):
    """Rates of the two variables of a plant that reads a bounded control input.

    The plant is the forced Duffing oscillator, the Van der Pol oscillator, or the bilinear DC motor of figure 6.6 of
    the review of Brunton et al., with one time unit per sample of the controller. The plant reads `limit * u`, so
    the input `u` of the control element stays between -1 and 1.

    Args:
        label:
            The label of the interaction.

        plant:
            The path of the plant, with the variables `x` and `y`.

        control:
            The path of the control input, with the value `u`.

        kind:
            `'duffing'`, `'van_der_pol'`, or `'motor'`.
    """

    def __init__(self, label: str, *, plant: Role, control: Role, kind: str = 'duffing') -> None:
        super().__init__(label)
        self.plant = plant
        self.control = control
        self.kind = kind

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The kind of plant is unknown.
        """
        super()._check()
        if self.kind not in PLANTS:
            error_msg = f'The plant {self.kind!r} is unknown. Use one of {", ".join(PLANTS)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the two variables of the plant.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        case, plant, t = PLANTS[self.kind], context.plant, context.t
        rates = case.rates(plant, case.limit * context.control.u, t, case.step)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=plant.x.diff(t), rate=rates[0]),
            DynamicLaw(target=plant.y.diff(t), rate=rates[1]),
        ]


class _PredictiveProblem:
    """Quadratic tracking problem over a horizon on a fitted linear surrogate.

    It is condensed to a bounded least squares.
    """

    def __init__(
        self,
        operator: Array,
        input_matrix: Array,
        dictionary: TransformerMixin | None,
        *,
        output: int,
        horizon: int,
        weight: float,
        step: float,
        reference: Callable[[float], float],
    ) -> None:
        self.operator = operator
        self.input_matrix = input_matrix
        self.dictionary = dictionary
        self.output = output
        self.horizon = horizon
        self.weight = weight
        self.step = step
        self.reference = reference

    def prepare(self) -> "_PredictiveProblem":
        """Set the rows that give the outputs over the horizon.

        The outputs follow from the first state and from the inputs.

        Returns:
            problem:
                The problem.
        """
        operator, input_matrix = self.operator, self.input_matrix
        readout = np.eye(len(operator))[self.output]
        free = np.zeros((self.horizon, len(operator)))
        forced = np.zeros((self.horizon, self.horizon))
        for row in range(self.horizon):
            free[row] = readout
            forced[row, 0] = readout @ input_matrix[:, 0]
            forced[row, 1 : row + 1] = forced[row - 1, :row]
            readout = readout @ operator
        self.free_ = free @ operator
        self.forced_ = forced
        return self

    def get_control(self, t: float, *states: float) -> float:
        """Return the first input of the solution of the tracking problem.

        The problem is read from states at a time in samples.

        Args:
            t:
                The time in samples.

            *states:
                The values of the variables of the plant.

        Returns:
            control:
                The first input, between -1 and 1.
        """
        lifted = np.asarray(states, dtype=float)[None, :]
        dictionary = self.dictionary
        current = lifted[0] if dictionary is None else np.asarray(dictionary.transform(lifted), dtype=float)[0]
        goals = np.asarray([self.reference((t + index + 1) * self.step) for index in range(self.horizon)])
        problem = np.vstack([self.forced_, math.sqrt(self.weight) * np.eye(self.horizon)])
        target = np.concatenate([goals - self.free_ @ current, np.zeros(self.horizon)])
        return float(lsq_linear(problem, target, bounds=(-1.0, 1.0)).x[0])


class PredictiveControlInteraction(Interaction):
    """Controller that sets a control input once per sample from the two variables of a plant.

    The next input is `policy(t, x, y)`, such as the first input of a tracking problem solved over a horizon, or 0
    without a policy. The input is the target of an update, so a system that holds the controller steps it once per
    unit of time while a continuous plant beside it holds the input between samples.

    Args:
        label:
            The label of the interaction.

        control:
            The path of the control input, with the value `u`.

        plant:
            The path of the plant, with the variables `x` and `y`.

        policy:
            The function `f(t, x, y)` of the next input, or `None` to hold the input at 0.
    """

    def __init__(
        self,
        label: str,
        *,
        control: Role,
        plant: Role,
        policy: Callable[[float, float, float], float] | None = None,
    ) -> None:
        super().__init__(label)
        self.control = control
        self.plant = plant
        self.policy = policy

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the control input.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        plant = context.plant
        value = 0.0 if self.policy is None else Call(self.policy, (plant.x, plant.y))
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.control.u, update=value)]


class KoopmanModelPredictiveControlSystem(BaseSystem):
    """A plant that a discrete-time controller steers with model predictive control.

    The control runs on a fitted surrogate. The system runs the plant under a random binary input at the limits of its
    range, drawn every sample, and identifies a linear system with the input from the runs by `identify(method='dmd')`.
    The controller lifts the states with the dictionary, condenses the quadratic tracking cost over the horizon with the
    matrices of the surrogate, solves the bounded least squares problem with `scipy.optimize.lsq_linear`, and sets the
    input to the first value of the solution. The controller updates the input, so the nested system `controller` steps
    once per unit of time, and the rates of the nested system `plant` run in continuous time between the steps, holding
    the input. The plants are those of figure 6.6 of the review of Brunton et al.: the forced Duffing oscillator
    `x'' = a x + b x^3 + d x' + f cos(w t) + (3 + cos(x)) u`, the Van der Pol oscillator
    `x'' = -x - mu (x^2 - 1) x' + u`, and the bilinear DC motor, whose second variable is the output that tracks the
    reference. The motor reads four times the input, as Korda and Mezić scale it. One time unit of the system is one
    sample of the controller.

    The system has the variables `plant/state.x` and `plant/state.y`, the input
    `controller/input.u`, and the observable `reference`.

    Args:
        plant:
            `'duffing'`, `'van_der_pol'`, or `'motor'`.

        controlled:
            Whether the controller solves the tracking problem, or holds the input at 0 with no fit.

        dictionary:
            A scikit-learn transformer that computes the observables and keeps the variables among them, or `None` for
            the monomials up to degree 3.

        x:
            The initial value of the first variable.

        y:
            The initial value of the second variable.

        n_runs:
            The number of training runs.

        duration:
            The number of samples of every training run.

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
            The plant is unknown.

    References:
        - Korda and Mezić 2018
        - Brunton et al. 2022
    """

    _topics = ('control', 'model predictive control', 'koopman', 'co-simulation', 'surrogate')
    _extras = ('learning',)

    def __init__(
        self,
        *,
        plant: str = 'duffing',
        controlled: bool = True,
        dictionary: TransformerMixin | None = None,
        x: float = 0.5,
        y: float = 0.0,
        n_runs: int = 100,
        duration: int = 1000,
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
        self.plant = plant
        self.controlled = controlled
        self.dictionary = dictionary
        self.x = x
        self.y = y
        self.n_runs = n_runs
        self.duration = duration

    def _run_training(self, case: _PlantCase, rng: np.random.Generator) -> TrajectoryResult:
        """Return a run of the plant under a random binary input, drawn every sample."""
        system = System(
            elements=[
                PlantStateElement('plant', x=rng.uniform(case.low, case.high), y=rng.uniform(case.low, case.high)),
                ControlInputElement('input'),
            ],
            interactions=[PlantInteraction('rates', plant='plant', control='input', kind=self.plant)],
        )
        values = rng.choice((-1.0, 1.0), self.duration + 1)
        times = np.arange(self.duration + 1.0)
        return system.prepare().simulate(horizon=times, data={'input.u': (times, values)})

    @staticmethod
    def _get_reference(s: SimpleNamespace, *, step: float, symbolic: Callable[[Expression], Expression]) -> Expression:
        """Return the reference at the time of the system, which counts samples."""
        return symbolic(step * s.t)

    def _fit_problem(self, case: _PlantCase) -> _PredictiveProblem:
        """Return the tracking problem of the plant on the surrogate fitted to its training runs."""
        rng = check_random_state(self.random_state)
        dictionary = PolynomialFeatures(3, include_bias=False) if self.dictionary is None else self.dictionary
        surrogate = identify(
            [self._run_training(case, rng) for _ in range(self.n_runs)],
            method='dmd',
            method_params={'dictionary': dictionary, 'inputs': ['input.u']},
            variables=['plant.x', 'plant.y'],
            validation=0.0,
        )
        return _PredictiveProblem(
            surrogate['operator'],
            surrogate['input_matrix'],
            surrogate['dictionary'],
            output=surrogate['labels'].index('plant.y'),
            horizon=case.horizon,
            weight=case.weight * case.limit**2,
            step=case.step,
            reference=case.reference,
        ).prepare()

    def _build_system(self) -> System:
        """Return the controller and the plant built from the model parameters.

        Returns:
            system:
                The system of the controller and the plant.

        Raises:
            ValidationError:
                The plant is unknown.
        """
        if self.plant not in PLANTS:
            error_msg = f'The plant {self.plant!r} is unknown. Use one of {", ".join(PLANTS)}.'
            raise ValidationError(error_msg)
        case = PLANTS[self.plant]
        policy = self._fit_problem(case).get_control if self.controlled else None
        reference = functools.partial(self._get_reference, step=case.step, symbolic=case.symbolic_reference)
        return System(
            self.label,
            systems=[
                System('controller', elements=[ControlInputElement('input')]),
                System('plant', elements=[PlantStateElement('state', x=self.x, y=self.y)]),
            ],
            interactions=[
                PredictiveControlInteraction(
                    'policy',
                    control='controller/input',
                    plant='plant/state',
                    policy=policy,
                ),
                PlantInteraction('rates', plant='plant/state', control='controller/input', kind=self.plant),
            ],
            observables=[Observable('reference', reference)],
        )


SYSTEM = 'koopman_model_predictive_control'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/tracking', name='output and reference', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = KoopmanModelPredictiveControlSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201.0))
time = [rr.TimeColumn('sim_time', duration=trajectory.times)]
for name, values, color in (
    ('output', trajectory.get_values('plant/state.y'), (31, 119, 180)),
    ('reference', trajectory.get_values('reference'), (214, 39, 40)),
):
    observer.recording_.log(f'tracking/{name}', rr.SeriesLines(colors=[color], names=name), static=True)
    observer.recording_.send_columns(f'tracking/{name}', indexes=time, columns=rr.Scalars.columns(scalars=values))
observer.recording_.flush()


# %%
# Controlled against uncontrolled
# -------------------------------
# For each plant the controlled output should stay closer to the reference than the output under no input. The surrogate
# predicts over the horizon of the review of Brunton et al. and misses what its monomials cannot express, so the
# comparison is against the uncontrolled plant and not against a bound on the error.


def tracked(plant, *, controlled):
    """Return the times, the output, the reference, and the mean squared error of a run of a plant."""
    until = 300.0 if plant == 'motor' else 150.0
    system = KoopmanModelPredictiveControlSystem(
        plant=plant,
        controlled=controlled,
        n_runs=20,
        duration=200,
        random_state=0,
    )
    found = system.prepare().simulate(horizon=np.arange(until + 1))
    output, reference = found.get_values('plant/state.y'), found.get_values('reference')
    return found.times, output, reference, np.mean((output - reference) ** 2)


fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, plant in zip(axes, ('duffing', 'van_der_pol', 'motor'), strict=True):
    times, output, reference, error = tracked(plant, controlled=True)
    _, free, _, free_error = tracked(plant, controlled=False)
    ax.plot(times, reference, color='0.5', linestyle='--', label='reference')
    ax.plot(times, output, label=f'controlled, MSE {error:.3g}')
    # The motor without input settles far below the range of the panel, so the panel reports only its error.
    label = f'no input, MSE {free_error:.3g}'
    if plant == 'motor':
        ax.plot([], [], color='tab:orange', linewidth=0.8, label=label)
    else:
        ax.plot(times, free, color='tab:orange', linewidth=0.8, label=label)
    ax.set_title(plant.replace('_', ' '))
    ax.set_xlabel('samples')
    ax.set_ylabel('output')
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the controlled output of every plant tracks the reference
# better than the free plant, the controller keeps its input in bounds, and the plant and the controller run as a
# co-simulation in two partitions.

check_system(KoopmanModelPredictiveControlSystem(random_state=0))


def _simulate(system, until):
    """Return the trajectory of a prepared system until a time."""
    return system.prepare().simulate(horizon=until)


def _tracking_error(trajectory):
    """Return the mean squared error of the output from the reference."""
    return float(np.mean((trajectory.get_values('plant/state.y') - trajectory.get_values('reference')) ** 2))


for plant, until in [('duffing', 100.0), ('van_der_pol', 100.0), ('motor', 300.0)]:
    controlled = _simulate(
        KoopmanModelPredictiveControlSystem(plant=plant, n_runs=20, duration=200, random_state=0),
        until,
    )
    free = _simulate(KoopmanModelPredictiveControlSystem(plant=plant, controlled=False, random_state=0), until)
    assert _tracking_error(controlled) < _tracking_error(free)

x, y, u = 0.7, -0.2, 0.5
namespace = SimpleNamespace(plant=SimpleNamespace(x=SR(x), y=SR(y)), control=SimpleNamespace(u=SR(u)), t=SR.var('t'))
rates = PlantInteraction('rates', plant='plant', control='input', kind='duffing').prepare(namespace)
expected = x - x**3 - 0.3 * y + 0.5 + (3 + np.cos(x)) * 0.5 * u
assert np.isclose(float(rates.laws_[1].value.subs(t=0)), 0.1 * expected)

found = _simulate(KoopmanModelPredictiveControlSystem(n_runs=20, duration=200, random_state=0), 60.0)
inputs = found.get_values('controller/input.u')
assert np.all(np.abs(inputs) <= 1.0)
assert np.ptp(inputs) > 0.5

checked = _simulate(KoopmanModelPredictiveControlSystem(plant='motor', controlled=False, random_state=0), 5.0)
assert np.all(checked.get_values('controller/input.u') == 0.0)

built = KoopmanModelPredictiveControlSystem(controlled=False, random_state=0).prepare()
assert built.form_ == 'co-simulation'
problem = PassCompiler().prepare(built.system_).apply().problem_
assert [(item.name, item.problem.form) for item in problem.partitions] == [
    ('controller', FormKind.DISCRETE),
    ('plant', FormKind.ODE),
]

checked = _simulate(KoopmanModelPredictiveControlSystem(plant='motor', controlled=False, random_state=0), 30.0)
assert np.allclose(checked.get_values('reference'), 0.5 * np.cos(2 * np.pi * 0.01 * checked.times / 3))

dictionary = PolynomialFeatures(2, include_bias=False)
built = KoopmanModelPredictiveControlSystem(dictionary=dictionary, n_runs=4, random_state=0)
assert built.prepare().form_ == 'co-simulation'

with expect_error(ValidationError, 'boiler'):
    KoopmanModelPredictiveControlSystem(plant='boiler', random_state=0).prepare()

checked = (
    KoopmanModelPredictiveControlSystem(controlled=False, random_state=0).prepare().simulate(horizon=np.arange(3.0))
)
assert checked.problem.form == FormKind.COUPLED
