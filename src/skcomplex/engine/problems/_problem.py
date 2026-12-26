"""Define the problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, I
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws.terms import BaseTerm
from ...errors import ValidationError
from ...types import Array, Indices, VectorFunction
from ._activity_recorder import _ActivityRecorder
from ._base import BaseKernel
from ._base_problem import BaseProblem
from ._compiled_element import _Variable
from ._diffusive_limit import DiffusiveLimit
from ._draw_kernel import DrawKernel
from ._encounter_kernel import EncounterKernel
from ._event_kernel import EventKernel
from ._finite_volume_kernel import FiniteVolumeKernel
from ._jacobian_kernel import JacobianKernel
from ._law_kernel import LawKernel, _JumpChannels, _WienerBlock
from ._layout import Layout
from ._linear_program_kernel import LinearProgramKernel
from ._linear_term import LinearTerm
from ._neighborhood_kernel import NeighborhoodKernel
from ._partition import Partition
from ._random_stream import RandomStream
from ._reduction_kernel import ReductionKernel


@dataclass(frozen=True)
class _Breakpoints:
    """Times where time-dependent inputs jump, at which solvers restart."""

    fixed: tuple[float, ...] = ()
    periodic: tuple[tuple[float, float], ...] = field(default=())
    unresolved: bool = False

    def get_next_after(self, time: float) -> float | None:
        """Return the first breakpoint strictly after a time, or `None` when none follows.

        Args:
            time:
                The time.

        Returns:
            breakpoint:
                The first later breakpoint.
        """
        candidates = [item for item in self.fixed if item > time]
        for origin, period in self.periodic:
            following = origin + (math.floor((time - origin) / period) + 1) * period
            while following <= time:
                following += period
            candidates.append(following)
        return min(candidates, default=None)

    def get_between(self, start: float, end: float) -> list[float]:
        """Return the breakpoints strictly between two times, in order.

        Args:
            start:
                The first time.

            end:
                The last time.

        Returns:
            times:
                The breakpoints.
        """
        times = {time for time in self.fixed if start < time < end}
        for origin, period in self.periodic:
            first = math.floor((start - origin) / period) + 1
            last = math.ceil((end - origin) / period)
            times.update(origin + k * period for k in range(first, last) if start < origin + k * period < end)
        return sorted(times)


@dataclass(frozen=True)
class _Delay:
    """Delayed state read by laws through a hidden parameter.

    Solvers fill the parameter from the run's history.
    """

    parameters: npt.NDArray[np.intp]
    states: npt.NDArray[np.intp]
    tau: Callable[[float, Array, Array], float]
    minimum: float
    symbol: Expression
    state: Expression
    delay: Expression


@dataclass(frozen=True)
class _FractionalRows:
    """A record of the noise rows of one noise law with a Hurst index.

    The law is driven by fractional Brownian motion of a Hurst index.

    Args:
        law:
            The description of the law, such as `fractional noise law of walkers.x`.

        positions:
            The positions of the law's rows among the noise rows of the problem.

        hurst:
            The function `H(p)` that returns the Hurst index of every row from the parameter vector.
    """

    law: str
    positions: npt.NDArray[np.intp]
    hurst: Callable[[Array], Array]


@dataclass(frozen=True)
class _Accelerated:
    """A record of the compiled loops that step a problem.

    They run every internal step of a frame in compiled code. Every loop takes `(t, x, p, until, ...)` and returns the
    state at `until`. A loop is `None` when the problem's form does not use it.

    Args:
        rk4:
            The fourth-order Runge-Kutta loop `rk4(t, x, p, until, h)`.

        velocity_verlet:
            The velocity Verlet loop `velocity_verlet(t, x, p, until, h, positions, velocities)`.

        yoshida4:
            The fourth-order Yoshida loop `yoshida4(t, x, p, until, h, first, second, weights)`, which drifts the first
            block and kicks the second in every velocity Verlet stage of a weight.

        euler_maruyama:
            The Euler-Maruyama loop `euler_maruyama(t, x, p, until, h, rng)`.

        gillespie:
            The Gillespie loop `gillespie(t, x, p, until, rng)`.

        iterate:
            The discrete map loop `iterate(t, x, p, until)`, or `iterate(t, x, p, until, rng)` for a stochastic map.
    """

    rk4: Callable[..., Array] | None = None
    velocity_verlet: Callable[..., Array] | None = None
    yoshida4: Callable[..., Array] | None = None
    euler_maruyama: Callable[..., Array] | None = None
    gillespie: Callable[..., Array] | None = None
    iterate: Callable[..., Array] | None = None


@dataclass(frozen=True)
class Problem(BaseProblem):
    """A system compiled by the general compiler, with flat value vectors.

    It holds the states and parameters of a system in two flat vectors, such as the one state `'population.x'` of a
    logistic growth, and the functions of its form. `drift`, `diffusion`, and `noise_rows` belong to differential
    equations with or without noise, `propensities` and `jumps` to jump processes, `update` to discrete maps, and
    `boundary` to any form with boundary laws. It is the problem of a population, a reaction network, and a flock.

    Read more in the user guide, under Extend the library.

    Args:
        form:
            The mathematical form.

        states:
            The layout of the state vector.

        parameters:
            The layout of the parameter vector.

        initial_state:
            The initial state vector.

        initial_parameters:
            The initial parameter vector.

        time:
            The time symbol.

        symbols:
            A mapping from dotted name to the symbol of a scalar or the column of symbols of a vector. The symbols
            of a group stand for one member.

        equations:
            A mapping from state component name to its symbolic drift, or to its next value for the discrete form.
            Group components are named with the member index `i`. Components with a callable law, a sum over group
            members, or a sum over pairs are left out.

        equation_symbols:
            A mapping from the names of `equations` to the symbol of the component.

        stream:
            The random stream the functions of the laws receive, which a solver binds when it prepares.

        has_callables:
            Whether any law is a callable.

        has_group_sums:
            Whether any law sums over group members or pairs.

        elements:
            The compiled elements and groups in state vector order.

        interactions:
            The compiled interactions in tree order.

        system:
            The system the problem was compiled from.

        agents:
            The agent elements and groups of an agent-based problem.

        system_rules:
            The rules of interactions of an agent-based problem, with the path of their interaction.

        agent_space:
            The space the agents of an agent-based problem live in, or `None`.

        companions:
            A mapping from the name of every companion state to its kind, `'derivative'` or `'lag'`, the name of the
            state it belongs to, and the order of the derivative or the number of steps back.

        partitions:
            The partitions of a co-simulation problem, in system order.

        delays:
            The delayed states that laws read, which solvers fill from the run's history.

        events:
            The discrete events, with their guard and reset functions.

        breakpoints:
            The times where time-dependent inputs jump, at which solvers restart.

        history:
            The values of states before the start, by dotted state path, as numbers or functions of time.

        lattice:
            The steps that change the states of sites, such as the local rules of a lattice problem, in the order
            they apply within a step.

        activities:
            The recorders of the events of activity of the update laws that give an activity, such as the fires of a
            forest.

        linear:
            The linear terms with constant coefficients of the rates of fields, which implicit and exponential solvers
            treat exactly while the rest of the rates is the nonlinear remainder.

        observed:
            The kernels of the observables of fields whose expressions apply field operators, such as a streamfunction
            inverted from a vorticity, by the path of the observable, each giving the expression at every site.

        volumes:
            The conservation laws of finite-volume fields, whose flux differences the drift includes.

        constrained:
            The state indices held at their initial values, the fixed boundary nodes of finite element fields.

        reductions:
            The reductions that laws read, in the order they are evaluated before the kernels.

        neighbourhoods:
            The reductions over neighbours that laws read, each with the symbol that stands for it in the equations.

        unknowns:
            The positions in the state vector that the equations of a static problem solve for numerically.

        objective:
            The sum of the objective laws, the scalar a static solver minimises or the running cost an optimal
            control solver integrates over a run, or `None` for none.

        objective_targets:
            The positions in the state vector that the objective is minimised over, or of the controls it steers.

        terminal:
            The sum of the terminal costs of the objective laws with controls, the cost at the end of a run.

        jacobian:
            The Jacobian of the drift of an ODE problem, derived from its laws: its sparsity pattern and, for laws with
            a symbolic form, its exact value. `None` for other forms.

        stable_step:
            The largest step of explicit fixed-step solvers for which the diffusion of fields is stable,
            `h^2 / (degree * D)`, or `None` when the system has no diffusion with numeric coefficients.

        diffusive_limits:
            The stability limits of the diffusion of finite-volume fields, which depend on the parameters.

        drift:
            The function `f(t, x, p)` that returns the time derivative or the drift.

        sources:
            The part of the drift without the flux differences of finite-volume fields, or `None` without fluxes.

        diffusion:
            The function `g(t, x, p)` that returns every noise amplitude, one per state and process it couples.

        noise_rows:
            The state index each amplitude of `diffusion` drives.

        noise_columns:
            The Wiener process each amplitude of `diffusion` draws, which several amplitudes share for shared noise.

        n_processes:
            The number of standard normal increments drawn per step.

        noise_blocks:
            The blocks of correlated processes, whose increments their covariance factor scales.

        propensities:
            The function `a(t, x, p)` that returns the rate of every jump channel.

        jumps:
            The channels of every jump law.

        update:
            The function `F(t, x, p)` that returns the next state vector, or `F(t, x, p, rng)` for a stochastic map.

        boundary:
            The function `B(t, x, p)` that returns the state after the boundary laws.

        programs:
            The linear programs that the functions of the problem solve, with those of its partitions.

        encounters:
            The encounter laws of a system of densities of classes, whose gain and loss rates the drift holds and
            particle solvers sample, empty for other systems.

        algebraic:
            The function `A(t, x, p)` that returns the state with its algebraic states set, or `None` for a system
            without them. The solvers integrate none of these states, and a frame records the state it returns.

        draws:
            The random values the update draws at every step, or `None` for a deterministic map.

        matrices:
            The transition and emission matrices of the Markov laws, checked when their parameters change.

        renewals:
            The renewal laws, whose members renew on their own clocks.

        fractional:
            The noise rows that noise laws with a Hurst index drive, with their indices.

        orders:
            The order of the Caputo derivative that the drift gives for every state component of a problem of the
            fractional form, 1 for the ordinary states, and empty for the other forms.

        transfer_network:
            The quantities, flows, objectives, and feedback terms of the system, or `None` for partitioned and Mesa
            problems.

        backend:
            The name of the backend that produced the numeric functions.

        backends:
            The backend that runs every part of the problem: its form by the form's name, and the kernels of every law
            kind by the kind's name, `'python'` for kernels that a compiling backend runs in Python.

        accelerated:
            The compiled stepper loops, or `None` when the backend has none for this problem.

        topology:
            The topology requests of the laws and the networks they change, which the stepper applies between steps,
            or `None` for a problem without them.

    See Also:
        BaseProblem: The base of every problem.
        Layout: The names of the values of a flat vector.

    Examples:
        >>> from skcomplex.engine.problems import Problem
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> problem = system.prepare().simulate(horizon=0).problem
        >>> isinstance(problem, Problem), problem.initial_state.tolist()
        (True, [10.0])
    """

    equations: Mapping[str, Expression]
    equation_symbols: Mapping[str, Expression]
    has_callables: bool
    has_group_sums: bool
    system_rules: tuple[tuple[str, BaseTerm], ...] = ()
    partitions: tuple[Partition, ...] = ()
    delays: tuple[_Delay, ...] = ()
    events: tuple[EventKernel, ...] = ()
    breakpoints: _Breakpoints = field(default_factory=_Breakpoints)
    history: Mapping[str, object] = field(default_factory=dict)
    lattice: tuple[BaseKernel, ...] = field(default=(), repr=False)
    activities: tuple[_ActivityRecorder, ...] = field(default=(), repr=False)
    stable_step: float | None = None
    diffusive_limits: tuple[DiffusiveLimit, ...] = field(default=(), repr=False)
    linear: tuple[LinearTerm, ...] = field(default=(), repr=False)
    observed: Mapping[str, LawKernel] = field(default_factory=dict, repr=False)
    stream: RandomStream = field(default_factory=RandomStream, compare=False, repr=False)
    volumes: tuple[FiniteVolumeKernel, ...] = field(default=(), repr=False)
    constrained: npt.NDArray[np.intp] = field(default_factory=lambda: np.zeros(0, dtype=np.intp), repr=False)
    reductions: tuple[ReductionKernel, ...] = field(default=(), repr=False)
    neighbourhoods: tuple[NeighborhoodKernel, ...] = field(default=(), repr=False)
    jacobian: JacobianKernel | None = field(default=None, repr=False)
    unknowns: Indices = field(default_factory=lambda: np.zeros(0, dtype=np.intp), repr=False)
    objective: Expression | None = field(default=None, repr=False)
    objective_targets: Indices = field(default_factory=lambda: np.zeros(0, dtype=np.intp), repr=False)
    terminal: Expression | None = field(default=None, repr=False)
    drift: VectorFunction | None = field(default=None, repr=False)
    sources: VectorFunction | None = field(default=None, repr=False)
    diffusion: VectorFunction | None = field(default=None, repr=False)
    noise_rows: npt.NDArray[np.intp] = field(default_factory=lambda: np.zeros(0, dtype=np.intp), repr=False)
    noise_columns: npt.NDArray[np.intp] = field(default_factory=lambda: np.zeros(0, dtype=np.intp), repr=False)
    n_processes: int = 0
    noise_blocks: tuple[_WienerBlock, ...] = field(default=(), repr=False)
    propensities: VectorFunction | None = field(default=None, repr=False)
    jumps: tuple[_JumpChannels, ...] = field(default=(), repr=False)
    update: Callable[..., Array] | None = field(default=None, repr=False)
    boundary: VectorFunction | None = field(default=None, repr=False)
    algebraic: VectorFunction | None = field(default=None, repr=False)
    programs: tuple[LinearProgramKernel, ...] = field(default=(), repr=False)
    encounters: tuple[EncounterKernel, ...] = field(default=(), repr=False)
    draws: DrawKernel | None = field(default=None, repr=False)
    fractional: tuple[_FractionalRows, ...] = field(default=(), repr=False)
    orders: Array = field(default_factory=lambda: np.zeros(0), repr=False)

    backend: str = 'numpy'
    backends: Mapping[str, str] = field(default_factory=dict)
    accelerated: _Accelerated | None = field(default=None, repr=False)

    def _flatten_symbols(self, layout: Layout) -> list[Expression]:
        """Return the symbols of the entries of a layout as a flat list."""
        return [item for entry in layout.entries for item in self.get_real_components_of(self.symbols[entry.name])]

    @property
    def partition_problems(self) -> tuple[BaseProblem, ...]:
        """Problems of the partitions of a co-simulation problem.

        A problem of one form has none.
        """
        return tuple(partition.problem for partition in self.partitions)

    @property
    def adaptive_parameters(self) -> dict[str, _Variable]:
        """Declarations of the adaptive parameters of the elements and groups.

        They are keyed by dotted state name.
        """
        return {
            compiled.states[name]: declaration
            for compiled in self.elements
            for name, declaration in compiled.adaptive.items()
            if name in compiled.states
        }

    @property
    def stochastic(self) -> bool:
        """Whether the update draws random values.

        An update that draws them takes the random number generator.
        """
        return self.draws is not None

    @property
    def state_symbols(self) -> list[Expression]:
        """Symbols of the state components of single elements and of group members.

        Groups contribute the symbols of one member each.
        """
        return self._flatten_symbols(self.states)

    @property
    def parameter_symbols(self) -> list[Expression]:
        """Symbols of the parameter components of interactions, elements, and groups.

        Elements contribute when single, and groups the symbols of one member each.
        """
        return self._flatten_symbols(self.parameters)

    def get_lattice_shape(self, name: str) -> tuple[int, ...] | None:
        """Return the lattice shape of a state that lattice laws read or change.

        Other states return `None`.

        Args:
            name:
                The dotted name of the state.

        Returns:
            shape:
                The number of sites along every dimension.
        """
        for step in self.lattice:
            for state in step.targets:
                if state.name == name:
                    return state.shape
        owner = name.rpartition('.')[0]
        for element in self.elements:
            if element.path == owner and element.lattice_shape is not None:
                return element.lattice_shape
        return None

    @property
    def stoichiometry(self) -> Array:
        """Increments of the state vector, one row per jump channel."""
        if any(channels.changes for channels in self.jumps):
            error_msg = 'A jump law changes a state by a function, so the increments have no matrix. Give numbers.'
            raise ValidationError(error_msg)
        n_channels = sum(channels.size for channels in self.jumps)
        matrix = np.zeros((n_channels, self.states.size))
        for channels in self.jumps:
            rows = channels.offset + np.arange(channels.size)
            for targets, increment in zip(channels.targets, channels.increments, strict=True):
                kept = targets >= 0
                np.add.at(matrix, (rows[kept], targets[kept]), increment)
        return matrix

    @staticmethod
    def get_real_components_of(value: object) -> list[object]:
        """Return the components of a value with complex components split.

        Every complex component is split into its real and imaginary parts.

        Args:
            value:
                A vector, an expression, or a number.

        Returns:
            components:
                The components, two in a row for a complex component.
        """
        components: list[object] = []
        for item in list(value) if isinstance(value, FreeModuleElement) else [value]:
            if isinstance(item, Expression) and item.has(I):
                components += [item.real_part(), item.imag_part()]
            else:
                components.append(item)
        return components
