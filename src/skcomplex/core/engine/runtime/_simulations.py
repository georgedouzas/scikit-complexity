"""Run compiled systems frame by frame, as fast as possible or paced by a clock."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy
import dataclasses
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Self, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ, oo
from sage.sets.real_set import RealSet
from sklearn.base import clone

from ..._tags import SystemTags, Tags, check_compatible
from ...base import BaseConfig
from ...enums import FormKind, NoiseKind
from ...errors import CapacityError, ParameterError, SimulationError, TagError, ValidationError
from ...types import Array, Observable, Step, StructureState
from .. import solvers
from ..backends import BaseBackend
from ..compile import BaseCompiler
from ..compile._compilation import Compilation
from ..compile._observables import ObservableEvaluator
from ..compile._pass_compiler import PassCompiler
from ..problems import BaseProblem, Entry, Frame, Layout, Problem
from ..problems._composite_system import CompositeSystem
from ..problems._draw_recorder import DrawRecorder
from ..problems._group_element import GroupElement
from ..solvers import (
    BaseSolver,
    CoSimulationSolver,
    FractionalEulerMaruyamaSolver,
    MinimizeSolver,
    OptimalControlSolver,
    RootSolver,
)
from ..solvers._defaults import DEFAULT_SOLVERS
from ..solvers._mesa import _AgentState
from ._as_fast_as_possible import AsFastAsPossibleClock
from ._base import BaseClock, BaseObserver
from ._invariants import InvariantObserver
from ._recorder import RecorderObserver
from ._trajectories import TrajectoryResult

DEFAULT_DT = 0.01
SOLVERS = tuple(
    item
    for item in vars(solvers).values()
    if isinstance(item, type) and issubclass(item, BaseSolver) and not inspect.isabstract(item)
)
MAX_FRAMES = 1000
FRAME_MANTISSAS = (1, 2, 5)
TIME_TOLERANCE = 1e-9


class Simulation(BaseConfig[None, float]):
    """A simulation of a system with the solver of its form, run frame by frame.

    `prepare()` checks the system, compiles it, and chooses the solver, and `apply(until)` runs from time 0 until a
    time, such as the frames of times 0, 1, and 2 of a run until 2 with `dt=1.0`. Each frame moves time on by `dt` and
    is handed to every observer, and parameters change between frames only through the schedule. `extend` goes on from
    the last frame. `System.simulate` builds one for every run, so it runs the growth of a population, the spread of a
    fire, and the trades of a market alike.

    Read more in the user guide, under Simulate.

    Args:
        system:
            The system to simulate, or a problem already compiled from one, which skips compiling for repeated runs
            that change only parameters or initial values.

        compiler:
            The compiler of the system, whose backend, solver, and observables the simulation sets, or `None` for the
            compiler an element of the system names, such as the compiler of the words of a rewriting package, else
            the operator compiler for a system of operator elements, and the pass compiler otherwise. A system package
            can bring the compiler of a form of its own, which names the solver of its problems.

        solver:
            The solver, which the simulation copies and never changes, or `None` for the solver the compiler names,
            or else the default solver of the system's form, `CoSimulationSolver` for a system that runs as
            partitions, and `FractionalEulerMaruyamaSolver` for a stochastic system driven by fractional noise. The
            default ODE solver is `ScipyODESolver` with `LSODA`, which switches to BDF methods while the system is
            stiff.

        backend:
            The backend that compiles the system, or `None` for `NumbaBackend` on systems with at least 1000 members and
            `NumpyBackend` on the others.

        dt:
            The simulated time between frames. It defaults to 1 for discrete maps and agent-based systems. Otherwise
            it defaults to 0.01, raised to the smallest of 0.02, 0.05, 0.1, 0.2, and so on, in steps of 1, 2, and 5
            times a power of ten, that keeps a run at most 1000 frames long.

        clock:
            The clock that paces frames against wall time. It defaults to running as fast as possible.

        observers:
            The observers that receive every frame.

        record:
            Whether to record the frames as the trajectory `trajectory_`.

        random_state:
            The seed or generator of the random numbers of the run, which every run hands its solver through the
            problem. A seed starts a stream spawned from `np.random.SeedSequence(random_state)`, independent of
            `check_random_state(random_state)`, so a system can draw its initial state from the same seed. A
            generator is used as it is.

        checked:
            Whether to check after every frame that every state lies in its domain, such as an alphabet of labels,
            and raise an error naming the state when it does not.

        schedule:
            A mapping from dotted parameter name to a function of time, such as a ramp of a control parameter. At every
            frame the parameter takes the value of its function at the frame's time and keeps it until the next frame.
            A value outside the domain of its parameter, or one that would break a transition or emission matrix,
            raises an error that names the parameter and the time. An adaptive parameter, such as a bounded control
            input, can be scheduled too, and the trajectory records its scheduled values.

        observables:
            The observables to compute and record at every frame, labelled by their path from the root, such as
            `village/mean_wealth` for an observable of the nested system `village`.

        invariants:
            The tolerance of every observable that must stay constant, by the path of the observable. At every frame
            the run checks that each stays within its tolerance of its value at the first frame, and raises a
            `ConservationError` that names the observable and the first frame that breaks it.

        initial_state:
            Initial values that replace those of the elements, by dotted state name, such as `{'rabbits.n': 20}`.
            The whole state of an operator system is `<system label>.state`, which takes a vector, a density matrix, or
            `'ground'` for the ground state.

        until:
            The simulated time `apply` stops at when it is given none, or `None` to require one at every run.

        record_draws:
            Whether to record every named draw and every jump firing of the run in the trajectory.

        replay:
            A trajectory recorded with its draws, whose named draws and jump firings the run takes instead of drawing
            them, or `None`.

    Attributes:
        problem_:
            The compiled problem.

        stepper_:
            The stepper that advances the problem.

        tags_:
            The tags of the system with what its laws and its compiled form show, which choose the default solver.

        time_:
            The simulated time of the last frame.

        state_:
            The state vector of the last frame.

        parameters_:
            The current parameter vector.

        draw_recorder_:
            The recorder of the draws of a run that records or replays them, or `None`.

    See Also:
        System: Builds a simulation for every call of `simulate`.

    Examples:
        >>> from skcomplex.core.engine.runtime._simulations import Simulation
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> problem = LogisticGrowthSystem(until=0).prepare().simulate().problem
        >>> simulation = Simulation(problem, dt=1.0).prepare().apply(2.0)
        >>> simulation.trajectory_.times.tolist()
        [0.0, 1.0, 2.0]
    """

    def __init__(
        self,
        system: CompositeSystem | BaseProblem,
        *,
        compiler: BaseCompiler | None = None,
        solver: BaseSolver | None = None,
        backend: BaseBackend | None = None,
        dt: float | None = None,
        clock: BaseClock | None = None,
        observers: Sequence[BaseObserver] = (),
        record: bool = True,
        random_state: int | np.random.Generator | None = None,
        checked: bool = False,
        schedule: Mapping[str, Callable[[float], float | npt.ArrayLike]] | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        initial_state: Mapping[str, object] | None = None,
        until: float | None = None,
        record_draws: bool = False,
        replay: TrajectoryResult | None = None,
    ) -> None:
        self.system = system
        self.compiler = compiler
        self.solver = solver
        self.backend = backend
        self.dt = dt
        self.clock = clock
        self.observers = observers
        self.record = record
        self.random_state = random_state
        self.checked = checked
        self.schedule = schedule
        self.observables = observables
        self.invariants = invariants
        self.initial_state = initial_state
        self.until = until
        self.record_draws = record_draws
        self.replay = replay

    def _check_dt(self, problem: BaseProblem, until: float) -> float:
        """Return the time between frames of a run until a time.

        It is validated for the problem's form first.
        """
        partitions = [
            item for item in self._partition_problems(problem) if not (isinstance(item, Problem) and item.programs)
        ]
        forms = {problem.form, *(item.form for item in partitions)}
        stepwise = any(self._is_stepwise_form(form) for form in forms) or self._is_stepwise(self.stepper_)
        default = 1.0 if stepwise else self._get_default_dt(until)
        dt = default if self.dt is None else self.dt
        if not Entry._contains(RealSet.open(0, oo), dt):
            error_msg = f'dt = {dt!r} must be a positive number.'
            raise ValidationError(error_msg)
        if problem.form == FormKind.LEARNING and not Entry._contains(ZZ, dt):
            error_msg = (
                f'dt = {dt!r} is not a whole number. The time between frames of a system that trains is a positive '
                'whole number of epochs.'
            )
            raise ValidationError(error_msg)
        if stepwise and not Entry._contains(ZZ, dt):
            error_msg = f'dt = {dt!r} must be a positive integer for a {problem.form}.'
            raise ValidationError(error_msg)
        return float(dt)

    def _prepare(self, context: None) -> None:
        """Compile the system and choose the solver.

        It first validates the system against the solver, the backend, and the observables. A compiled problem is not
        validated.

        It also gathers the clock and the observers of a run.

        Args:
            context:
                Nothing: a simulation prepares on its own system.

        Raises:
            TypeError:
                The compiler names an object that is not a solver.
            ValidationError:
                The system is not a system or a compiled problem, such as a system name, or it cannot be compiled or
                run, with every problem found.
        """
        if not isinstance(self.system, CompositeSystem | BaseProblem):
            error_msg = (
                f'A simulation takes a system or a compiled problem, not {self.system!r}. Create a system of the '
                'library from its class, such as `SIRSystem()`.'
            )
            raise ValidationError(error_msg)
        initial = {Layout.get_internal_name(name): value for name, value in (self.initial_state or {}).items()}
        named: object = None
        compiler: BaseCompiler | None = None
        if isinstance(self.system, BaseProblem):
            self.problem_ = PassCompiler._copy_with_initial_state(self.system, initial)
        else:
            compiler = self._get_compiler().prepare(self.system)
            self._check_report(compiler)
            self.problem_ = compiler.apply(initial).problem_
            named = compiler.solver_
        self.tags_ = self._get_learned_tags(compiler)
        if self.solver is not None:
            check_compatible(self.solver, self.tags_)
        if named is not None and not isinstance(named, BaseSolver):
            error_msg = f'A compiler names a solver, not a {type(named).__name__}.'
            raise TypeError(error_msg)
        self._adaptive = self.problem_.adaptive_parameters
        if self.solver is not None:
            self.stepper_ = clone(self.solver)
        else:
            self.stepper_ = clone(named) if named is not None else self._get_default_solver(self.tags_)
        self.observables_ = ObservableEvaluator(self.problem_).prepare()
        self.clock_ = self.clock if self.clock is not None else AsFastAsPossibleClock()
        self.recorder_ = RecorderObserver() if self.record else None
        monitors = [InvariantObserver(self.invariants)] if self.invariants else []
        self.observers_ = [*monitors, *self.observers, *([self.recorder_] if self.recorder_ is not None else [])]
        self.parameters_ = self.problem_.initial_parameters.copy()

    def _start(self, until: float) -> None:
        """Prepare the solver and the observers for a run from time 0 until a time.

        Args:
            until:
                The simulated time the run stops at.
        """
        self.dt_ = self._check_dt(self.problem_, until)
        self.problem_ = dataclasses.replace(self.problem_, random_state=self.random_state, until=until)
        self.stepper_.prepare(self.problem_)
        self.draw_recorder_ = self._draw_recorder()
        self.stepper_.draw_recorder_ = self.draw_recorder_
        self.time_ = 0.0
        self.state_ = self.stepper_.initial_state_.copy()
        self._step = 0
        self._grown: set[str] = set()
        self._frame_parameters: npt.NDArray[np.float64] | None = None
        for observer in self.observers_:
            observer.prepare(self.problem_)

    def _draw_recorder(self) -> DrawRecorder | None:
        """Return the recorder of the draws of a run that records or replays, or `None`.

        Returns:
            recorder:
                The prepared recorder, or `None` for a run that neither records nor replays.

        Raises:
            ValidationError:
                The replayed trajectory holds no draws.
        """
        if self.replay is None:
            return DrawRecorder().prepare() if self.record_draws else None
        if self.replay.draws is None:
            error_msg = 'The replayed trajectory holds no draws. Record it with `simulate(..., record_draws=True)`.'
            raise ValidationError(error_msg)
        return DrawRecorder(self.replay.draws).prepare()

    def _get_frame_parameters(self) -> npt.NDArray[np.float64]:
        """Return a copy of the parameters for a frame.

        The copy is shared with the previous frame while they stay the same.
        """
        if self._frame_parameters is None or not np.array_equal(self._frame_parameters, self.parameters_):
            self._frame_parameters = self.parameters_.copy()
        return self._frame_parameters

    def _get_frame_state(self) -> Array:
        """Return the state of a frame.

        It is the current state with its algebraic states solved at the current time.
        """
        algebraic = self.problem_.algebraic if isinstance(self.problem_, Problem) else None
        return self.state_ if algebraic is None else algebraic(self.time_, self.state_, self.parameters_)

    def _emit(self, step: int) -> None:
        """Hand the current frame to every observer.

        The events since the previous frame go with it.
        """
        external = self.stepper_.snapshot_
        agents, reporters = (external.groups, external.reporters) if isinstance(external, _AgentState) else ({}, {})
        structures = external.structures if isinstance(external, StructureState) else {}
        reporters = external.reporters if isinstance(external, StructureState) else reporters
        state = self._get_frame_state()
        observables = cast(
            dict[str, npt.ArrayLike],
            self.observables_.evaluate(self.time_, state, self.parameters_, self.stepper_.agents_.get),
        )
        frame = Frame(
            step,
            self.time_,
            state.copy(),
            self._get_frame_parameters(),
            self.problem_,
            agents,
            reporters,
            observables,
            tuple(self.stepper_.events_),
            structures,
        )
        for observer in self.observers_:
            observer.apply(frame)

    def _advance_frames(self, until: float) -> None:
        """Advance frame by frame from the current time until `until`.

        A terminal event stops it earlier. The stepper runs once per frame, and its last run, at the last frame or after
        a stop, releases what it acquired, such as an external process.
        """
        origin, first = self.time_, self._step
        self.clock_.prepare()
        self._apply_schedule()
        if first == 0:
            self._emit(0)
        released = False
        try:
            while self.time_ < until - TIME_TOLERANCE:
                self._step += 1
                target = min(self._step * self.dt_, until)
                released = target >= until - TIME_TOLERANCE
                step = Step(self.time_, self.state_, self.parameters_, target)
                if self.draw_recorder_ is not None:
                    self.draw_recorder_.apply(self._step)
                self.state_ = self._run_stepper(step, released)
                stopped_at = self.stepper_.stopped_at_
                if stopped_at is not None:
                    target = stopped_at
                self.time_ = target
                self._apply_schedule()
                if self.checked:
                    self._check_domains()
                self._emit(self._step)
                if stopped_at is not None:
                    break
                self.clock_.apply(self.time_ - origin)
        finally:
            if not released:
                self.stepper_.apply(Step(self.time_, self.state_, self.parameters_, self.time_), final=True)
            for observer in self.observers_:
                observer.apply(final=True)

    def _run_stepper(self, step: Step, final: bool) -> Array:
        """Run the stepper for one frame and return the state it reaches.

        A group without a `capacity` that fills during the frame grows as a Python list does: the run goes back to the
        start of the frame, lays its state, parameters, and random stream out again with twice the rows for the group,
        and runs the frame again from there, so the frames already emitted stay as they are.
        """
        if self.problem_.topology is None:
            return self.stepper_.apply(step, final=final).state_
        parameters, stream = self.parameters_.copy(), self.stepper_.random_state_.bit_generator.state
        try:
            return self.stepper_.apply(step, final=final).state_
        except CapacityError as error:
            self.parameters_ = parameters
            self._grow(error, stream)
        return self._run_stepper(Step(self.time_, self.state_, self.parameters_, step.until), final)

    def _grow(self, error: CapacityError, stream: Mapping[str, object]) -> None:
        """Compile the system with twice the rows of a full group and carry the run on.

        The state and parameters of the current time move to the new layout, with the new rows free as unused rows
        are, and the stepper continues from the same random stream.

        Args:
            error:
                The error of the full group, with its path and number of rows.

            stream:
                The state of the random stream the run continues from.

        Raises:
            CapacityError:
                The group has a capacity of its own, so it does not grow.
        """
        system = self.problem_.system
        tree = None if system is None else self._get_grown(PassCompiler().prepare(system).system_, error)
        if tree is None:
            raise error
        observables = self.observables or tuple(item for path, item in self.problem_.observables if not path)
        attached = {item.label for item in tree.observables}
        observables = tuple(item for item in observables if item.label not in attached)
        compiler = self._get_compiler().set_params(observables=observables).prepare(tree)
        problem = dataclasses.replace(
            compiler.apply({}).problem_,
            random_state=self.problem_.random_state,
            until=self.problem_.until,
        )
        self.state_ = problem.states.get_relaid(self.state_, self.problem_.states, problem.initial_state)
        self.parameters_ = problem.parameters.get_relaid(
            self.parameters_,
            self.problem_.parameters,
            problem.initial_parameters,
        )
        self.problem_ = problem
        self._adaptive = problem.adaptive_parameters
        self._frame_parameters = None
        self.observables_ = ObservableEvaluator(problem).prepare()
        self.stepper_.prepare(problem)
        self.stepper_.random_state_.bit_generator.state = stream
        self.stepper_.draw_recorder_ = self.draw_recorder_

    def _get_grown(self, system: CompositeSystem, error: CapacityError, scope: str = '') -> CompositeSystem | None:
        """Return a copy of a system tree whose full group has twice its rows, or `None`.

        A group the user gave a `capacity` keeps it, so the result is `None`, as it is for a group not in the tree.
        """
        grown = self._grown
        for element in system.elements:
            if f'{scope}{element.label}' != error.path:
                continue
            if not isinstance(element, GroupElement) or (element.capacity is not None and error.path not in grown):
                return None
            grown.add(error.path)
            larger = copy.copy(element).set_params(capacity=max(2 * error.rows, 1))
            elements = [larger if item is element else item for item in system.elements]
            return copy.copy(system).set_params(elements=elements)
        for nested in system.systems:
            within = f'{scope}{nested.label}/'
            if isinstance(nested, CompositeSystem) and error.path.startswith(within):
                larger_system = self._get_grown(nested, error, within)
                if larger_system is None:
                    return None
                systems = [larger_system if item is nested else item for item in system.systems]
                return copy.copy(system).set_params(systems=systems)
        return None

    def _apply_schedule(self) -> None:
        """Set every scheduled and adaptive parameter to its value at the current time.

        The value is that of its function. A scheduled value of agents, such as `savers.rate`, is set on every agent of
        its group.

        Raises:
            ParameterError:
                A scheduled name is not a parameter of the problem, or the scheduled values would make a transition or
                emission matrix negative or its rows not sum to 1.

            ValidationError:
                A scheduled value has the wrong shape or is outside the domain of its parameter.
        """
        changes = []
        for name, function in (self.schedule or {}).items():
            if name in self._adaptive:
                entry, indices = self.problem_.states.locate(name)
                self.state_[indices] = self._check_value(name, entry, function(self.time_))
                continue
            layout = self.problem_.parameters
            if not layout.has(name) and self.stepper_._set_agent_values(name, function(self.time_)):
                continue
            try:
                entry, indices = layout.locate(name)
            except KeyError as error:
                names = ', '.join([*layout.names, *self._adaptive])
                error_msg = f'No parameter named {name!r} to schedule. Available names are: {names}.'
                raise ParameterError(error_msg) from error
            changes.append((name, indices, self._check_value(name, entry, function(self.time_))))
        for _, indices, value in changes:
            self.parameters_[indices] = value

    def _check_domains(self) -> None:
        """Raise an error when a state has left its domain."""
        for entry in self.problem_.states.entries:
            values = np.asarray(self.problem_.states.read(self.state_, entry.name))
            if not entry.contains(values):
                error_msg = (
                    f'{entry.name} took the values {np.round(values, 6).tolist()} at t = {self.time_}, outside its '
                    f'domain {entry.domain}. Check the laws that change it.'
                )
                raise ValidationError(error_msg)

    def _check_value(self, name: str, entry: Entry, value: float | npt.ArrayLike) -> Array:
        """Return a scheduled value broadcast to its entry.

        Its domain and shape are checked first.
        """
        if entry.contains(value):
            try:
                return entry.encode(value)
            except ValueError as error:
                raise ValidationError(self._get_value_error(name, entry, value)) from error
        raise ValidationError(self._get_value_error(name, entry, value))

    def _get_value_error(self, name: str, entry: Entry, value: float | npt.ArrayLike) -> str:
        """Return the message of a scheduled value that does not fit its entry."""
        return (
            f'At t = {self.time_}, the schedule sets {name} = {value!r}, which is not a value of shape {entry.shape}, '
            f'or of a shape that broadcasts to it, in the domain {entry.domain}. The given value has shape '
            f'{np.shape(value)}.'
        )

    def _check_prepared(self) -> None:
        """Raise an error when the simulation has not been run."""
        if not hasattr(self, 'problem_'):
            error_msg = 'The simulation has not been run. Call `apply` first.'
            raise SimulationError(error_msg)

    def _get_compiler(self) -> BaseCompiler:
        """Return a copy of the compiler with the settings of the simulation.

        The settings are the backend, the solver, and the observables.
        """
        if self.compiler is not None:
            compiler = clone(self.compiler)
        elif isinstance(self.system, CompositeSystem):
            compiler = self._get_default_compiler(self.system) or PassCompiler()
        else:
            compiler = PassCompiler()
        return compiler.set_params(backend=self.backend, solver=self.solver, observables=self.observables)

    @staticmethod
    def _get_default_compiler(system: CompositeSystem) -> BaseCompiler | None:
        """Return the compiler of the library's form that a system holds.

        It returns `None` for the pass compiler.

        Args:
            system:
                The system.

        Returns:
            compiler:
                The compiler an element of the system names, or `None` for any other system.

        Raises:
            ValidationError:
                An element names something that is not a compiler.
        """
        named = Simulation._get_named_compiler(system)
        if named is not None:
            if not isinstance(named, BaseCompiler):
                error_msg = f'An element of {system.label} names {named!r} as its compiler, which is not a compiler.'
                raise ValidationError(error_msg)
            return named
        return None

    @staticmethod
    def _get_named_compiler(system: CompositeSystem) -> object:
        """Return the compiler the first element of a system tree names, or `None`.

        The children of a system with elements of its own are not searched, so a nested system of words beside them is
        compiled by the pass compiler as a partition of its own.
        """
        for element in system.elements:
            named = element._get_compiler()
            if named is not None:
                return named
        for child in [] if system.elements else system.systems:
            if isinstance(child, CompositeSystem):
                named = Simulation._get_named_compiler(child)
                if named is not None:
                    return named
        return None

    def _get_learned_tags(self, compiler: BaseCompiler | None) -> Tags:
        """Return the tags of the system with what its laws and its compiled form show.

        The declared tags of the components come first, with the forms of their laws unknown, since an update law of an
        agent group compiles to a rule. The census of a system the pass compiler compiled adds the kinds and forms of
        its laws, its noise, and its randomness, and the compiled problem adds its form.
        """
        source = self.system.system if isinstance(self.system, BaseProblem) else self.system
        declared = source.get_tags().system_tags if isinstance(source, CompositeSystem) else None
        held = replace(declared or SystemTags(laws=None, randomness=None), law_forms=None)
        compilation = compiler.compilation_ if isinstance(compiler, PassCompiler) else None
        if isinstance(compiler, PassCompiler) and isinstance(compilation, Compilation) and compilation.census:
            learned = PassCompiler._get_learned_tags(compilation)
            randomness = 'stochastic' if 'stochastic' in (learned.randomness, held.randomness) else learned.randomness
            held = replace(
                held,
                time=held.time or learned.time,
                laws=learned.laws,
                law_forms=learned.law_forms,
                noise=learned.noise,
                randomness=randomness,
            )
        return Tags('system', system_tags=replace(held, form=str(self.problem_.form)))

    def _check_report(self, compiler: BaseCompiler) -> None:
        """Raise the issues of the system, naming the solvers whose tags fit it."""
        try:
            compiler._check_report()
        except TagError as error:
            advice = self._get_solver_advice(compiler)
            raise TagError(f'{error} {advice}'.strip()) from error

    @staticmethod
    def _is_stepwise(solver: BaseSolver) -> bool:
        """Return whether a solver advances in whole steps, by its tags."""
        held = solver.get_tags().solver_tags
        return held is not None and held.stepwise

    @staticmethod
    def _is_stepwise_form(form: object) -> bool:
        """Return whether the default solver of a form advances in whole steps."""
        solver = DEFAULT_SOLVERS.get(FormKind(str(form))) if str(form) in set(FormKind) else None
        return solver is not None and Simulation._is_stepwise(solver())

    def _get_solver_advice(self, compiler: BaseCompiler) -> str:
        """Return the solvers of the library whose tags fit the tags of the laws."""
        compilation = compiler.compilation_ if isinstance(compiler, PassCompiler) else None
        if not isinstance(compilation, Compilation) or compilation.census is None:
            return ''
        learned = Tags('system', system_tags=PassCompiler._get_learned_tags(compilation))
        supported = []
        for solver in SOLVERS:
            for method in solver._methods or (None,):
                try:
                    check_compatible(solver() if method is None else solver(method=method), learned)
                except (TagError, TypeError, NotImplementedError):
                    continue
                supported.append(solver.__name__ if method is None else f'{solver.__name__}(method={method!r})')
        if not supported:
            return 'No solver of the library fits these laws.'
        return f'The laws fit {", ".join(supported)}.'

    @staticmethod
    def _get_default_solver(tags: Tags) -> BaseSolver:
        """Return the default solver that the tags of a compiled system choose.

        The form chooses it through `DEFAULT_SOLVERS`. A system that runs as partitions takes `CoSimulationSolver`, a
        stochastic system driven by fractional noise takes `FractionalEulerMaruyamaSolver`, which draws the correlated
        increments that the default `SDESolver` does not, a static system with objectives takes `MinimizeSolver`, and a
        system whose objective law steers controls in continuous time takes `OptimalControlSolver`.

        Args:
            tags:
                The tags of the compiled system.

        Returns:
            solver:
                The default solver.

        Raises:
            ValidationError:
                The form of the system has no default solver.
        """
        held = tags.system_tags or SystemTags()
        form, laws = held.form, held.laws or frozenset()
        if form == FormKind.COUPLED:
            return CoSimulationSolver()
        kind = FormKind(form) if form is not None and form in set(FormKind) else None
        if kind is None or kind not in DEFAULT_SOLVERS:
            error_msg = f'The {form} form has no default solver. Give a solver, or a compiler that names one.'
            raise ValidationError(error_msg)
        if form == FormKind.SDE and NoiseKind.FRACTIONAL in held.noise:
            return FractionalEulerMaruyamaSolver()
        if form == FormKind.STATIC and 'objective' in laws:
            return MinimizeSolver()
        if form == FormKind.ODE and 'objective' in laws:
            return OptimalControlSolver()
        return DEFAULT_SOLVERS[kind]()

    def prepare(self, context: None = None) -> Self:
        """Compile the system of the checked simulation and choose the solver.

        Args:
            context:
                Nothing: a simulation prepares on its own system.

        Returns:
            self:
                The prepared simulation, with the compiled problem `problem_` and the solver `stepper_`.
        """
        return super().prepare(context)

    def apply(self, until: float | None = None, final: bool = False) -> Self:
        """Run the prepared simulation from time 0 to `until`.

        Args:
            until:
                The simulated time to stop at, or `None` for the `until` of the simulation.

            final:
                Whether this is the last call, after which the simulation releases what preparing acquired.

        Returns:
            simulation:
                The simulation itself.

        Raises:
            NotPreparedError:
                The simulation was not prepared with `prepare`.
            ValidationError:
                Neither the call nor the simulation gives an end time.
        """
        super().apply(until, final)
        return self

    def _apply(self, inputs: float | None) -> None:
        """Run the prepared simulation from time 0 to `until`.

        The run starts from the initial state and the initial parameter values.

        Args:
            inputs:
                The simulated time to stop at, or `None` for the `until` of the simulation.

        Raises:
            ValidationError:
                Neither the call nor the simulation gives an end time.
        """
        end = self.until if inputs is None else inputs
        if end is None:
            error_msg = 'A simulation runs until a time. Pass it to `apply`, such as `apply(until=10)`.'
            raise ValidationError(error_msg)
        once = self.problem_.form == FormKind.STATIC and isinstance(self.stepper_, MinimizeSolver | RootSolver)
        until = 0.0 if once else float(end)
        self._start(until)
        self._advance_frames(until)

    def extend(self, until: float) -> Self:
        """Continue a finished run from its last frame to `until`.

        The run keeps its state, parameters, stepper, clock, observers, schedule, and frame duration, and appends its
        frames to the trajectory. A solver that closes an external process at the end of a
        run, such as `LammpsSolver`, cannot continue it.

        Args:
            until:
                The simulated time to stop at, later than the time of the last frame.

        Returns:
            simulation:
                The simulation itself.

        Raises:
            SimulationError:
                The simulation has not run, ended at a terminal event, or `until` is not later than its time.
        """
        self._check_prepared()
        if not hasattr(self, 'time_'):
            error_msg = 'The simulation has been prepared but not run. Call `apply` before `extend`.'
            raise SimulationError(error_msg)
        if not until > self.time_ + TIME_TOLERANCE:
            error_msg = f'Cannot extend the run to t = {until}, which is not later than its current time {self.time_}.'
            raise SimulationError(error_msg)
        if self.stepper_.stopped_at_ is not None:
            error_msg = f'A terminal event ended the run at t = {self.time_}, so it cannot be extended.'
            raise SimulationError(error_msg)
        self._advance_frames(until)
        return self

    @property
    def trajectory_(self) -> TrajectoryResult:
        """Trajectory of the frames recorded so far."""
        self._check_prepared()
        if self.recorder_ is None:
            error_msg = 'The simulation does not record frames. Create it with `record=True`.'
            raise SimulationError(error_msg)
        trajectory = self.recorder_.trajectory_
        recorder = self.draw_recorder_
        if recorder is None:
            return trajectory
        return TrajectoryResult(
            trajectory.problem,
            trajectory.times,
            trajectory.states,
            trajectory.parameters,
            agents=trajectory.agents,
            reporters=trajectory.reporters,
            observables=trajectory.observables,
            events=trajectory.events,
            structures=trajectory.structures,
            draws=recorder.log_,
            log_probability=recorder.log_probability_,
        )

    @staticmethod
    def _partition_problems(problem: BaseProblem) -> tuple[BaseProblem, ...]:
        """Return the problems of the partitions of a compiled problem.

        A problem without partitions gives none.
        """
        return problem.partition_problems

    @staticmethod
    def _get_default_dt(until: float) -> float:
        """Return the smallest round time step that keeps a run within 1000 frames.

        The candidates are 0.01, 0.02, 0.05, 0.1, and so on, for a run until a time.
        """
        if not math.isfinite(until):
            return DEFAULT_DT
        exponent = round(math.log10(DEFAULT_DT))
        while True:
            for mantissa in FRAME_MANTISSAS:
                dt = float(f'{mantissa}e{exponent}')
                if until / dt <= MAX_FRAMES * (1 + TIME_TOLERANCE):
                    return dt
            exponent += 1
