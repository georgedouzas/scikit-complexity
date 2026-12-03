"""Advance the partitions of a co-simulation with their own solvers."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from sage.all__sagemath_symbolics import SR, ZZ, Expression
from sklearn.base import clone

from ..._tags import SolverTags, Tags
from ...enums import FormKind
from ...errors import ContextError, SolverError, ValidationError
from ...types import Array, Step
from ..backends import NumbaBackend, NumpyBackend
from ..compile._observables import ObservableEvaluator, _HeldReduction
from ..compile._pass_compiler import PassCompiler
from ..problems import AgentSnapshotResult, Entry, Problem
from ..problems._expression_printer import ExpressionPrinter
from ..problems._partition import Partition
from ..problems._reduction_kernel import ReductionKernel
from ._base import BaseSolver
from ._defaults import DEFAULT_SOLVERS
from ._mesa import MesaSolver, _AgentState
from ._metropolis import MetropolisSolver
from ._solver import Solver

STEPWISE_FORMS = (FormKind.DISCRETE, FormKind.AGENT)
TOLERANCE = 1e-9
SCHEMES = ('gauss-seidel', 'jacobi')


class CoSimulationSolver(Solver):
    """A solver that moves every component of a system with a solver of its own.

    Every component is moved to each meeting time, every `sync_dt`, and between meeting times it holds the values of the
    other components at their last values, so the split adds an error of the order of `sync_dt`. Gauss-Seidel moves the
    components in order, each reading what the components before it already moved, and Jacobi moves every component from
    the same values. A law that reads a total over the agents of another component reads the value at the last meeting
    time. Choose it when components need different solvers, such as cars on a road beside their exhaust, cells beside
    the food they eat, or farmers beside their crops.

    Read more in the user guide, under Solvers.

    Args:
        solvers:
            The solver of a partition by its name, with the solver of its nested system or the default solver of its
            form for the others.

        sync_dt:
            The time between synchronisation points, which must divide the frame duration, or `None` for one
            synchronisation per frame.

        scheme:
            `'gauss-seidel'` or `'jacobi'`.

        split:
            Whether to split a problem of one form into one partition per subsystem.

    Attributes:
        steppers_:
            The stepper of every partition by partition name.

    See Also:
        Solver: The base of the solvers each component may take.

    Examples:
        >>> from skcomplex.core.engine.solvers import CoSimulationSolver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> system = System(systems=[LogisticGrowthSystem(label='a'), LogisticGrowthSystem(label='b')])
        >>> system.set_params(solver=CoSimulationSolver(split=True), until=1, dt=1).prepare().simulate().states.shape
        (2, 2)
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'co-simulation',
                time=frozenset({'continuous', 'discrete'}),
                law_forms=frozenset(
                    {
                        'agent',
                        'boundary',
                        'constraint',
                        'event',
                        'jump',
                        'lattice',
                        'linear program',
                        'map',
                        'noise',
                        'rate',
                        'renewal',
                        'sampling',
                    },
                ),
                noise=frozenset({'conserved', 'correlated', 'diagonal', 'shared'}),
                orders=frozenset({'fractional', 'integer'}),
            ),
        )

    @staticmethod
    def _is_stepwise(stepper: BaseSolver) -> bool:
        """Return whether a solver steps a partition of a form not shown as stepping.

        The forms of discrete maps and agents step through the form of the problem, and lattices and Monte Carlo
        sweeps follow the time between frames, so only the stepping solvers of other forms count, such as training.
        """
        held = stepper.get_tags().solver_tags
        shown = (*STEPWISE_FORMS, FormKind.LATTICE, FormKind.MONTE_CARLO)
        return held is not None and held.stepwise and held.form not in shown

    def __init__(
        self,
        solvers: Mapping[str, BaseSolver] | None = None,
        sync_dt: float | None = None,
        scheme: str = 'gauss-seidel',
        split: bool = False,
    ) -> None:
        self.solvers = solvers
        self.sync_dt = sync_dt
        self.scheme = scheme
        self.split = split

    def _check(self) -> None:
        """Raise an error for an unknown coupling scheme or an invalid partition solver.

        Raises:
            ValidationError:
                The scheme is unknown, or an option of a solver of a partition is invalid.
        """
        super()._check()
        if self.scheme not in SCHEMES:
            error_msg = f'The scheme of CoSimulationSolver is {self.scheme!r}. Use one of {", ".join(SCHEMES)}.'
            raise ValidationError(error_msg)
        for solver in (self.solvers or {}).values():
            solver._check()

    def _prepare(self, context: Problem | None) -> None:
        """Partition the problem when asked, and build and seed the partition steppers.

        There is one stepper per partition.

        Args:
            context:
                The co-simulation problem, or a problem of one form with `split=True`.

        Raises:
            ContextError:
                No problem is passed.

            SolverError:
                The problem is not a co-simulation and `split` is false.

            TypeError:
                The compiler of the partitions does not return a problem of the compiler.
        """
        if context is None:
            error_msg = 'CoSimulationSolver prepares on a compiled problem. Pass the problem to `prepare`.'
            raise ContextError(error_msg)
        problem = context
        initial_state = problem.initial_state.copy()
        if problem.form != FormKind.COUPLED:
            if not self.split or problem.system is None:
                error_msg = (
                    f'CoSimulationSolver runs co-simulations, but the problem has the {problem.form} form. Pass '
                    '`split=True` to split it into one partition per subsystem.'
                )
                raise SolverError(error_msg)
            backend = NumbaBackend() if problem.backend == NumbaBackend._get_name() else NumpyBackend()
            compiler = PassCompiler(backend=backend, partition='subsystems')
            partitioned = compiler.prepare(problem.system).apply().problem_
            if not isinstance(partitioned, Problem):
                error_msg = f'The compiler returned a {type(partitioned).__name__}, not a Problem.'
                raise TypeError(error_msg)
            problem = partitioned
        self.problem_, self.random_state_ = problem, self._get_generator(context)
        generators = self.random_state_.spawn(len(problem.partitions))
        given = dict(self.solvers or {})
        self.steppers_: dict[str, Solver] = {}
        for partition, generator in zip(problem.partitions, generators, strict=True):
            solver = given.get(partition.name, partition.solver)
            if isinstance(solver, MetropolisSolver) and solver.moves:
                solver = solver._get_member_solver()
            form = partition.problem.form
            if solver is None and not isinstance(form, FormKind):
                error_msg = (
                    f'The partition {partition.name} has the {form} form, which has no default solver. Give one in '
                    '`solvers` of CoSimulationSolver.'
                )
                raise ValidationError(error_msg)
            stepper = clone(solver) if solver is not None else DEFAULT_SOLVERS[FormKind(form)]()
            stepper.prepare(dataclasses.replace(partition.problem, random_state=generator, until=context.until))
            self.steppers_[partition.name] = stepper
        self._held = [
            (path, reduction, self._get_reducer(reduction, problem.time))
            for path, reduction in ObservableEvaluator._get_held_reductions_of(problem)
        ]
        self.initial_state_ = initial_state
        self._update_held(0.0, initial_state)
        self.events_, self.stopped_at_ = [], None
        self._collect()

    @staticmethod
    def _get_reducer(
        reduction: _HeldReduction,
        time: Expression,
    ) -> Callable[[float, Sequence[Array], Sequence[object] | Array], float]:
        """Return the function that computes a held reduction.

        The function takes time, the values of the variables, and the members.

        Args:
            reduction:
                The held reduction.

            time:
                The time symbol.

        Returns:
            reducer:
                The function.
        """
        reduce = reduction.reduce
        if reduction.argument is None:

            def reduce_values_of(t: float, columns: Sequence[Array], members: Sequence[object] | Array) -> float:
                del t
                return float(
                    np.real(ReductionKernel._reduce_values(np.asarray(columns[0] if columns else members), reduce)),
                )

            return reduce_values_of
        condition = SR(1) if reduction.condition is None else reduction.condition
        printer = ExpressionPrinter(time=time, compiled=True).prepare(list(reduction.symbols))
        function = printer.apply([reduction.argument, condition]).code_
        if not callable(function):
            error_msg = f'The printer returned a {type(function).__name__}, not a compiled function.'
            raise TypeError(error_msg)

        def reduce_expression(t: float, columns: Sequence[Array], members: Sequence[object] | Array) -> float:
            size = len(members)
            values = function(t, *columns)
            if not isinstance(values, list):
                error_msg = f'The compiled function returned a {type(values).__name__}, not a list of values.'
                raise TypeError(error_msg)
            argument, selected = (np.broadcast_to(np.asarray(item, dtype=float), (size,)) for item in values)
            return float(np.real(ReductionKernel._reduce_values(argument[selected.astype(bool)], reduce)))

        return reduce_expression

    def _get_intervals(self, t: float, until: float) -> list[tuple[float, float]]:
        """Return the synchronisation intervals of a frame.

        `sync_dt` is checked to divide the frame.
        """
        duration = until - t
        interval = duration if self.sync_dt is None else self.sync_dt
        count = round(duration / interval) if interval > 0 else 0
        stepwise = any(
            (
                partition.problem.form in STEPWISE_FORMS
                and not (isinstance(partition.problem, Problem) and partition.problem.programs)
            )
            or self._is_stepwise(self.steppers_[partition.name])
            for partition in self.problem_.partitions
        )
        if count < 1 or abs(count * interval - duration) > TOLERANCE * max(1.0, duration):
            error_msg = (
                f'The sync_dt of CoSimulationSolver is {self.sync_dt!r}. Give a divisor of the frame duration '
                f'{duration!r}.'
            )
            raise ValidationError(error_msg)
        if stepwise and not Entry._contains(ZZ, round(interval, 9)):
            error_msg = (
                f'The sync_dt of CoSimulationSolver is {interval!r}. Give a whole number of steps for discrete and '
                'agent partitions.'
            )
            raise ValidationError(error_msg)
        return [
            (t + index * interval, until if index == count - 1 else t + (index + 1) * interval)
            for index in range(count)
        ]

    def _get_size_of(self, group: str) -> int:
        """Return the number of members of an element group."""
        return next(item.members or 1 for item in self.problem_.elements if item.path == group)

    def _update_held(self, t: float, x: Array) -> None:
        """Write the current value of every held reduction into the state vector."""
        states = self.problem_.states
        for path, reduction, reducer in self._held:
            agents = self._get_agents_of(reduction.group)
            members: Sequence[object] | Array
            if agents is not None:
                members = agents
                columns = [
                    np.asarray([getattr(agent, name) for agent in agents], dtype=float) for name in reduction.variables
                ]
            else:
                columns = [np.ravel(states.read(x, f'{reduction.group}.{name}')) for name in reduction.variables]
                members = columns[0] if columns else np.zeros(self._get_size_of(reduction.group))
            x[states.get_entry(f'{path}.value').indices] = reducer(t, columns, members)

    def _get_agents_of(self, group: str) -> list[object] | None:
        """Return the agents of an agent group from the partition that holds it, or `None`."""
        for stepper in self.steppers_.values():
            agents = stepper.agents_.get(group)
            if agents is not None:
                return agents
        return None

    def _advance_partition(self, partition: Partition, source: Array, p: Array, start: float, end: float) -> Array:
        """Advance one partition and return its new state vector.

        It starts from the values of a source state vector. A partition whose problem has a layout of its own
        advances only the entries of the vectors it owns.
        """
        if partition.states is not None and partition.parameters is not None:
            own = Partition(partition.name, partition.problem, partition.owned, partition.owners, partition.solver)
            state = source.copy()
            state[partition.states] = self._advance_partition(
                own,
                source[partition.states],
                p[partition.parameters],
                start,
                end,
            )
            return state
        stepper = self.steppers_[partition.name]
        problem = partition.problem
        boundary = problem.boundary if isinstance(problem, Problem) else None
        if (
            isinstance(problem, Problem)
            and problem.programs
            and problem.form in STEPWISE_FORMS
            and problem.update is not None
        ):
            drawn = (stepper.random_state_,) if problem.stochastic else ()
            state = problem.update(start, source.copy(), p, *drawn)
            return state if boundary is None else boundary(end, state, p)
        held = stepper.get_tags().solver_tags
        if held is not None and held.reads_inputs:
            stepper.inputs_ = problem.states.get_values(source)
        state = stepper.apply(Step(start, source.copy(), p, end)).state_
        if boundary is not None:
            state = boundary(end, state, p)
        return state

    def _add_deposits(self, partition: Partition, state: Array) -> None:
        """Add the amounts that the agents of a partition deposited into fields.

        They are the amounts since the last synchronisation.
        """
        stepper = self.steppers_[partition.name]
        deposits = stepper.deposits_ if isinstance(stepper, MesaSolver) else None
        if deposits is not None and deposits.any():
            state += deposits
            deposits[:] = 0.0

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Advance every partition to `until`.

        Values are exchanged at every synchronisation point.

        Args:
            t:
                The current time.

            x:
                The current state vector of the whole system.

            p:
                The parameter vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector at time `until`.

        Raises:
            ValidationError:
                The synchronisation interval does not divide the frame, or is not a whole number of steps for a
                discrete or agent partition.
        """
        if until <= t:
            return x
        state = x.copy()
        self._update_held(t, state)
        for start, end in self._get_intervals(t, until):
            base = state.copy()
            for partition in self.problem_.partitions:
                source = state if self.scheme == 'gauss-seidel' else base
                advanced = self._advance_partition(partition, source, p, start, end)
                state[partition.owned] = advanced[partition.owned]
                self._add_deposits(partition, state)
                if self.scheme == 'gauss-seidel':
                    self._update_held(end, state)
            self._update_held(end, state)
        return state

    def _collect(self) -> None:
        """Set the agents and reporters of every agent partition, merged.

        Without agents, there is no snapshot.
        """
        groups: dict[str, AgentSnapshotResult] = {}
        reporters: dict[str, float] = {}
        agents: dict[str, list[object]] = {}
        for stepper in self.steppers_.values():
            external = stepper.snapshot_
            if isinstance(external, _AgentState):
                groups.update(external.groups)
                reporters.update(external.reporters)
            agents.update(stepper.agents_)
        self.snapshot_ = _AgentState(groups, reporters) if groups or reporters else None
        self.agents_ = agents

    def _release(self) -> None:
        """Release what the stepper of every partition acquired."""
        for partition in self.problem_.partitions:
            problem = partition.problem
            step = Step(0.0, problem.initial_state, problem.initial_parameters, 0.0)
            self.steppers_[partition.name].apply(step, final=True)
