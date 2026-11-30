"""Compile a system that trains a nested system into a learning problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
from dataclasses import dataclass
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import cast

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression
from sage.sets.real_set import RealSet
from sklearn.base import clone

from ...base import BaseConfig
from ...components import Entry
from ...components.laws import ConstraintLaw, RateLaw, UpdateLaw
from ...enums import FormKind, OptimizerKind
from ...errors import SkcomplexError, SolverError, ValidationError
from ...types import Observable
from .._utils import symbol, symbols_of
from ..backends import BaseBackend, JaxBackend
from ..problems import BaseProblem, Layout, Problem
from ..problems._composite_system import _CompositeSystem
from ..problems._expression_printer import ExpressionPrinter
from ..problems._learning_problem import OPTIMIZERS, SETTING_DOMAINS, SOLVER_PATH, LearningProblem
from ..types import TracedArray, TracedFunction
from ._base import BaseCompiler
from ._compilation import Compilation
from ._functions import FunctionsPass
from ._issue import Issue
from ._observables import ObservableEvaluator

DIFFERENTIABLE = (ConstraintLaw, RateLaw, UpdateLaw)
INNER_FORMS = (FormKind.DISCRETE, FormKind.ODE)
REDUCTIONS = ('sum', 'mean', 'max', 'min', 'var', 'count')


type TracedRead = Callable[[TracedArray, TracedArray], TracedArray]


@dataclass(frozen=True)
class _Training:
    """The settings of a solver that trains a nested system, read from its parameters.

    They are the path of the nested system, the trained parameters, the loss and the metrics, the dataset, the value and
    the domain of every setting of the optimizer, and the number of sequences and of inner steps of the dataset.
    """

    system: str
    trained: tuple[str, ...]
    loss: Observable
    metrics: tuple[Observable, ...]
    data: Mapping[str, object]
    hyperparameters: dict[str, tuple[float, RealSet]]
    shape: tuple[int, int]


class _LearningCompiler(BaseCompiler):
    """Compiler of a system whose solver trains a nested system.

    It compiles into a `LearningProblem`. It reads the settings of the training from the parameters of the solver,
    compiles the nested system with the compiler `inner` on the JAX backend, checks the trained parameters, the
    dataset, the loss, and the metrics against the problem of that system, and lowers the loss and the metrics to pure
    JAX functions of its states and parameters.

    Args:
        inner:
            The compiler of the nested system, whose backend it sets to `JaxBackend`.

        backend:
            The backend of the run, which a system that trains does not read, since its nested system always compiles
            on `JaxBackend` to be differentiated.

        solver:
            The solver of the learning form, whose parameters hold the settings of the training.

        observables:
            The observables of the run, which a system that trains does not record.

    Attributes:
        training_:
            The settings of the training, read from the solver, or `None` before they are checked.

        inner_:
            The problem of the nested system, or `None` before it compiles.

        backend_:
            The JAX backend that compiled the nested system, which keeps its pure function.

        step_:
            The pure JAX function of the nested system, its update or its drift.

        measures_:
            The pure JAX functions of the loss and the metrics, by `'loss'` and the label of every metric.
    """

    training_: _Training | None
    inner_: Problem | None
    backend_: JaxBackend
    step_: TracedFunction
    measures_: dict[str, TracedFunction]

    def __init__(
        self,
        inner: BaseCompiler,
        backend: BaseBackend | None = None,
        solver: object = None,
        observables: Sequence[Observable] = (),
    ) -> None:
        super().__init__(backend, solver, observables)
        self.inner = inner

    @staticmethod
    def _is_learning(solver: object) -> bool:
        """Return whether a solver trains a nested system, which its tags show by the learning form."""
        return solver is not None and BaseCompiler._get_solver_tags(solver).form == FormKind.LEARNING

    @staticmethod
    def _get_training(solver: BaseConfig[LearningProblem, object]) -> _Training:
        """Return the settings of the training that the parameters of a checked solver hold.

        The defaults of `OPTIMIZERS` fill the settings of the optimizer that are not given.
        """
        params = solver.get_params(deep=False)
        optimizer = OptimizerKind(params['optimizer'])
        settings = {**OPTIMIZERS[optimizer], **(params['optimizer_params'] or {})}
        data = cast(Mapping[str, object], params['data'])
        values = cast(Mapping[str, object], data['values'])
        shape = np.shape(next(iter(values.values())))
        return _Training(
            params['system'],
            tuple(params['trained']),
            params['loss'],
            tuple(params['metrics']),
            data,
            {name: (float(value), SETTING_DOMAINS[name]) for name, value in settings.items()},
            (int(shape[0]), int(shape[1])),
        )

    @staticmethod
    def _find_system(system: _CompositeSystem, path: str) -> _CompositeSystem | None:
        """Return the nested system at a path such as `net` or `forest/net`, or `None`."""
        found: _CompositeSystem | None = system
        for label in path.split('/'):
            found = next((item for item in found.systems if item.label == label), None) if found is not None else None
        return found

    @staticmethod
    def _get_time_issues(system: _CompositeSystem) -> list[Issue]:
        """Return the issue of a system that trains in a time other than discrete."""
        if system.time is None or system.time == 'discrete':
            return []
        message = f'The training of {system.label} needs discrete time, one step per epoch, not {system.time} time.'
        fix = 'Train the system on laws that step, such as update laws.'
        return [Issue('law-time', SOLVER_PATH, message, fix)]

    def _get_differentiable_issues(self, system: _CompositeSystem, training: _Training) -> list[Issue]:
        """Return the laws of the nested system that the JAX backend cannot differentiate."""
        compiler = clone(self.inner).set_params(trained=tuple(training.trained)).prepare(system)
        compilation = getattr(compiler, 'compilation_', None)
        census = getattr(compilation, 'census', None)
        records = census.records if census is not None else ()
        issues = []
        for record in records:
            law = record.law
            callable_values = any(callable(item) and not isinstance(item, Expression) for item in law._get_values())
            if isinstance(law, DIFFERENTIABLE) and not callable_values:
                continue
            message = (
                f'The {law._get_name()} of {record.path} in the nested system {training.system} cannot be '
                'differentiated. Learning needs a discrete map or ordinary differential equations written as symbolic '
                'laws.'
            )
            fix = 'Write the nested system with rate, update, or equation laws of symbolic expressions.'
            issues.append(Issue('learning-not-differentiable', SOLVER_PATH, message, fix))
        return issues

    def _compile_inner(self, system: _CompositeSystem, training: _Training) -> list[Issue]:
        """Compile the nested system into `inner_`, and return the issues that stop it."""
        self.inner_, self.backend_ = None, JaxBackend()
        compiler = clone(self.inner).set_params(backend=self.backend_, trained=tuple(training.trained)).prepare(system)
        if not compiler.report_.ok:
            return list(compiler.report_.issues)
        try:
            problem = compiler.run().problem_
        except SkcomplexError as error:
            return [self._get_issue_of(error, SOLVER_PATH, 'learning-not-differentiable', 'Write symbolic laws.')]
        if not isinstance(problem, Problem) or problem.form not in INNER_FORMS:
            message = f'The nested system {training.system} compiles to a {problem.form}, which learning cannot unroll.'
            fix = 'Train a discrete map or ordinary differential equations.'
            return [Issue('learning-not-differentiable', SOLVER_PATH, message, fix)]
        self.inner_, self.step_ = problem, self._get_phased_step(compiler)
        return []

    def _get_phased_step(self, compiler: BaseCompiler) -> TracedFunction:
        """Return the pure JAX function of the inner problem.

        It runs the phases of a step of a discrete map in order. A phase runs in the steps `k`, counted from one, for
        which `k - offset` is a multiple of its period, and reads the states the phases before it set, as the update of
        the problem does.
        """
        compilation = getattr(compiler, 'compilation_', None)
        lowered = compilation.kernels if isinstance(compilation, Compilation) else None
        phases = FunctionsPass._get_phases_of(compilation, lowered) if compilation is not None and lowered else None
        if compilation is None or lowered is None or phases is None:
            return self.backend_.traced_
        layout = Compilation._get_required(compilation.layout, 'layout')
        complete = dataclasses.replace(
            lowered,
            form=FormKind.DISCRETE,
            size=layout.ends[True],
            reductions=compilation.reductions,
            draws=compilation.draws,
        )
        updates = []
        for phase, kernels in phases:
            backend = (
                JaxBackend()
                .prepare()
                .run(dataclasses.replace(complete, kernels=defaultdict(list, {UpdateLaw: kernels})))
            )
            updates.append((phase.period, phase.offset, backend.traced_))

        def phased(t: object, x: TracedArray, p: TracedArray) -> TracedArray:
            step = jnp.round(jnp.asarray(t)) + 1
            for period, offset, update in updates:
                x = update(t, x, p) if period == 1 else jnp.where((step - offset) % period == 0, update(t, x, p), x)
            return x

        return phased

    @staticmethod
    def _get_adaptive_names(problem: Problem, training: _Training) -> set[str]:
        """Return the names of the adaptive parameters of a problem.

        They are the adaptive parameters of its elements and the parameters the training names, which the compilation
        makes adaptive states.
        """
        return set(problem.adaptive_parameters) | (set(training.trained) & set(problem.states.names))

    def _get_trained_issues(self, problem: Problem, training: _Training) -> list[Issue]:
        """Return the trained paths that are not adaptive parameters of the nested system.

        This includes the paths that are not parameters at all.
        """
        adaptive = self._get_adaptive_names(problem, training)
        parameters = sorted(adaptive | set(problem.parameters.names))
        issues = []
        for path in training.trained:
            if path in adaptive:
                continue
            message = (
                f'The solver trains {path}, which is not a parameter of {training.system}. Its parameters are '
                f'{", ".join(parameters)}.'
            )
            fix = 'Name a parameter of the nested system by its dotted path.'
            issues.append(Issue('learning-trained-path', SOLVER_PATH, message, fix))
        return issues

    @staticmethod
    def _get_shape_issue(training: _Training, path: str, expected: object, given: object) -> Issue:
        """Return the issue of a dataset array whose shape does not fit."""
        message = f'The dataset of the solver gives {path} the shape {given}, but it needs {expected}.'
        fix = 'Give every array the shape (sequences, steps) followed by the shape of its parameter.'
        return Issue('learning-data-shape', SOLVER_PATH, message, fix)

    def _get_data_issues(self, problem: Problem, training: _Training) -> list[Issue]:
        """Return the dataset arrays that do not fit.

        An array does not fit by its path, number of sequences and steps, or trailing shape.
        """
        data = cast(Mapping[str, npt.ArrayLike], training.data['values'])
        sequences, steps = training.shape
        times = cast(npt.ArrayLike | None, training.data.get('times'))
        issues = []
        for path, values in data.items():
            if not problem.parameters.has(path):
                message = f'The dataset of the solver sets {path}, which is no parameter of {training.system}.'
                fix = f'Set parameters of the nested system, such as {", ".join(problem.parameters.names[:3])}.'
                issues.append(Issue('learning-data-shape', SOLVER_PATH, message, fix))
                continue
            expected = (sequences, steps, *problem.parameters.get_entry(path).shape)
            if np.shape(values) != expected:
                issues.append(self._get_shape_issue(training, path, expected, np.shape(values)))
        weighted = cast(npt.ArrayLike | Mapping[str, npt.ArrayLike] | None, training.data.get('weights'))
        weights = weighted if isinstance(weighted, Mapping) else {'loss': weighted}
        labels = {'loss', *(item.label for item in training.metrics)}
        for label, array in weights.items():
            if label not in labels:
                message = f'The dataset of the solver weights {label}, which is neither the loss nor a metric.'
                issues.append(Issue('learning-data-shape', SOLVER_PATH, message, 'Weight the loss or a metric.'))
            elif array is not None and np.shape(array) != (sequences, steps):
                issues.append(
                    self._get_shape_issue(training, f'the weights of {label}', (sequences, steps), np.shape(array)),
                )
        if times is not None and (np.shape(times) != (steps,) or not np.all(np.diff(times) > 0)):
            issues.append(self._get_shape_issue(training, 'the times', f'({steps},) increasing', np.shape(times)))
        return issues

    @staticmethod
    def _get_reader(is_state: bool, indices: int | np.ndarray) -> TracedRead:
        """Return the function that reads entries of the state or the parameter vector."""
        return lambda x, p: (x if is_state else p)[indices]

    @staticmethod
    def _get_scalar_reads(problem: Problem) -> dict[Expression, TracedRead]:
        """Return the readers of the symbols of the single elements and interactions.

        They are the elements and interactions of a problem.
        """
        reads: dict[Expression, TracedRead] = {}
        for is_state, layout in ((True, problem.states), (False, problem.parameters)):
            for entry in layout.entries:
                if entry.members is not None or entry.name not in problem.symbols or entry.shape:
                    continue
                reads[problem.symbols[entry.name]] = _LearningCompiler._get_reader(is_state, entry.start)
        return reads

    @staticmethod
    def _get_member_reads(problem: Problem, names: Mapping[str, str]) -> dict[Expression, TracedRead]:
        """Return the readers of the scalar variables of the members of a group.

        Each reader returns one array of members.
        """
        reads: dict[Expression, TracedRead] = {}
        for name in names.values():
            entry = ObservableEvaluator._get_entry_of(problem, name)
            if entry is None or entry.columns != 1:
                continue
            is_state, members = problem.states.has(name), np.arange(entry.start, entry.start + entry.size)
            reads[problem.symbols[name]] = _LearningCompiler._get_reader(is_state, members)
        return reads

    @staticmethod
    def _get_printed(
        path: str,
        expression: object,
        reads: Mapping[Expression, TracedRead],
        time: Expression,
    ) -> TracedFunction:
        """Return the pure JAX function of an expression whose symbols the readers read."""
        expression = SR(expression)
        arguments = sorted(symbols_of([expression]) - {time}, key=str)
        missing = [str(item) for item in arguments if item not in reads]
        if missing:
            error_msg = f'The observable {path} reads {", ".join(missing)}, which the nested system does not have.'
            raise ValidationError(error_msg)
        printer = ExpressionPrinter('jax', time=time, compiled=True).prepare(arguments)
        function = ExpressionPrinter._get_function_of(printer.run([expression]).code_)
        readers = [reads[item] for item in arguments]

        def value(t: object, x: TracedArray, p: TracedArray) -> TracedArray:
            return jnp.asarray(function(t, *[read(x, p) for read in readers])[0], dtype=float)

        return value

    @staticmethod
    def _get_evaluated(observable: Observable, namespace: SimpleNamespace) -> object:
        """Return the expression of an observable in a namespace.

        It raises an error that names the variable it misses.
        """
        if not callable(observable.expression):
            return observable.expression
        try:
            return observable.expression(namespace)
        except AttributeError as error:
            error_msg = f'The observable {observable.label} reads {error.name}, which the nested system does not have.'
            raise ValidationError(error_msg) from error

    def _measure_of(self, problem: Problem, observable: Observable) -> TracedFunction:
        """Return the pure JAX function of an observable of the nested system.

        The function is a value of its states and parameters.
        """
        if observable.group is None:
            namespace = ObservableEvaluator._get_namespace_of(problem)
            expression = self._get_evaluated(observable, namespace)
            return self._get_printed(observable.label, expression, self._get_scalar_reads(problem), problem.time)
        element = next((item for item in problem.elements if item.path == observable.group), None)
        if element is None or observable.kind not in REDUCTIONS:
            error_msg = (
                f'The observable {observable.label} reduces {observable.group} with {observable.kind!r}, but '
                f'learning reduces a group of the nested system with one of {", ".join(REDUCTIONS)}.'
            )
            raise ValidationError(error_msg)
        names = {**element.states, **element.parameters}
        reads = {**self._get_scalar_reads(problem), **self._get_member_reads(problem, names)}
        if observable.variable is not None:
            if observable.variable not in names:
                error_msg = f'The observable {observable.label} reads {observable.variable}, which is not in the group.'
                raise ValidationError(error_msg)
            member: object = problem.symbols[names[observable.variable]]
        else:
            members = SimpleNamespace(**{key: problem.symbols[name] for key, name in names.items()}, t=problem.time)
            member = self._get_evaluated(observable, members)
        value, kind, size = (
            self._get_printed(observable.label, member, reads, problem.time),
            observable.kind,
            element.members or 1,
        )

        def reduced(t: object, x: TracedArray, p: TracedArray) -> TracedArray:
            argument = jnp.broadcast_to(value(t, x, p), (size,))
            return JaxBackend._get_reduced(str(kind), argument, jnp.ones(size, dtype=bool))

        return reduced

    def _measure_issues(self, problem: Problem, training: _Training) -> list[Issue]:
        """Lower the loss and metrics into `measures_` and return the failing observables.

        They are the observables that read missing variables.
        """
        self.measures_ = {}
        issues = []
        for label, observable in (('loss', training.loss), *((item.label, item) for item in training.metrics)):
            try:
                self.measures_[label] = self._measure_of(problem, observable)
            except ValidationError as error:
                fix = 'Read states and parameters of the nested system in the loss and the metrics.'
                issues.append(Issue('learning-unknown-observable', SOLVER_PATH, str(error), fix))
        return issues

    def _get_issues(self, system: _CompositeSystem) -> list[Issue]:
        """Return the issues of a system that trains.

        It compiles the nested system as far as it can.

        Args:
            system:
                The system, with the observables of the run.

        Returns:
            issues:
                The issues, in the order they were found.
        """
        self.training_, self.inner_ = None, None
        if not self._is_learning(self.solver):
            message = f'The solver of the system {system.label} does not train. Use GradientDescentSolver.'
            fix = 'Pass `solver=GradientDescentSolver(...)` with the settings of the training.'
            return [Issue('solver-unsupported', system.label, message, fix, error=SolverError)]
        solver = cast(BaseConfig[LearningProblem, object], self.solver)
        try:
            solver._check()
        except ValidationError as error:
            return [self._get_issue_of(error, SOLVER_PATH, 'value', 'Correct the settings of the solver.')]
        self.training_ = training = self._get_training(solver)
        issues = self._get_time_issues(system)
        trained = self._find_system(system, training.system)
        if trained is None:
            message = f'The solver trains {training.system}, which is not a nested system of {system.label}.'
            fix = f'Set `system` to one of {", ".join(item.label for item in system.systems) or "no nested system"}.'
            return [*issues, Issue('learning-system', SOLVER_PATH, message, fix)]
        stops = self._get_differentiable_issues(trained, training) or self._compile_inner(trained, training)
        if stops or self.inner_ is None:
            return [*issues, *stops]
        issues += self._get_trained_issues(self.inner_, training)
        issues += self._get_data_issues(self.inner_, training)
        return issues + self._measure_issues(self.inner_, training)

    def _get_layouts(
        self,
        problem: Problem,
        training: _Training,
    ) -> tuple[Layout, Layout, tuple[str, ...]]:
        """Return the layouts of the trained parameters and hyperparameters.

        It also returns the trained inner names.
        """
        trained = tuple(name for name in problem.states.names if name in set(training.trained))
        states, start = [], 0
        for name in trained:
            entry = problem.states.get_entry(name)
            states.append(dataclasses.replace(entry, name=f'{training.system}/{name}', start=start))
            start += entry.size
        parameters = tuple(
            Entry(f'{SOLVER_PATH}.{name}', index, (), domain)
            for index, (name, (_, domain)) in enumerate(training.hyperparameters.items())
        )
        return Layout(tuple(states)), Layout(parameters), trained

    def _compile(self, initial_state: Mapping[str, object]) -> BaseProblem:
        """Return the learning problem of the prepared system.

        Args:
            initial_state:
                Initial values of the trained parameters, by their paths from the root.

        Returns:
            problem:
                The learning problem.
        """
        problem, training = self.inner_, self.training_
        if problem is None or training is None:
            error_msg = 'The nested system did not compile. Prepare the compiler on a valid system.'
            raise ValidationError(error_msg)
        states, parameters, trained = self._get_layouts(problem, training)
        initial = np.concatenate(
            [np.asarray(problem.states.read(problem.initial_state, name), dtype=float).ravel() for name in trained],
        )
        hyperparameters = {entry.name.rpartition('.')[2]: entry.name for entry in parameters.entries}
        values = np.array([value for value, _ in training.hyperparameters.values()], dtype=float)
        step = self.step_
        learning = LearningProblem(
            FormKind.LEARNING,
            states,
            parameters,
            initial,
            values,
            symbol('t'),
            system=self.system_,
            inner=problem,
            trained_system=training.system,
            shape=training.shape,
            trained=trained,
            hyperparameters=hyperparameters,
            step=step,
            measures=dict(self.measures_),
        )
        return self._copy_with_initial_state(learning, initial_state)

    @staticmethod
    def _copy_with_initial_state(
        problem: LearningProblem,
        initial_state: Mapping[str, object],
    ) -> LearningProblem:
        """Return a learning problem whose trained parameters start from given values."""
        state = problem.initial_state.copy()
        for name, value in initial_state.items():
            if not problem.states.has(name):
                error_msg = f'{name} is not a trained parameter. Use one of {", ".join(problem.states.names)}.'
                raise ValidationError(error_msg)
            entry = problem.states.get_entry(name)
            state[entry.indices] = entry.encode(value)
        return dataclasses.replace(problem, initial_state=state)
