"""Define the abstract base of systems, prepared once and simulated many times."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import dataclasses
from abc import abstractmethod
from collections.abc import Callable, Collection, Mapping, Sequence
from types import MappingProxyType, SimpleNamespace
from typing import Self, cast

import numpy as np
import numpy.typing as npt
import xarray as xr
from sklearn.base import clone

from .._tags import Tags
from ..components.base import BaseComponent
from ..components.interactions._base import COMPOSITE_SEPARATOR
from ..components.interactions._interaction import GenericInteraction
from ..components.laws import DynamicLaw
from ..components.laws.terms import BaseTerm
from ..components.spaces import BaseNeighborhood, BaseSpace
from ..engine.backends import BaseBackend, JaxBackend, NumbaBackend, NumpyBackend
from ..engine.problems import BaseProblem, CompositeSystem, Layout, LearningProblem
from ..engine.problems._group_element import GroupElement
from ..engine.runtime import BaseClock, BaseObserver, TrajectoryResult
from ..engine.runtime._utils import run_problem
from ..engine.runtime.types import Data, Horizon
from ..engine.solvers import (
    BaseSolver,
    CoSimulationSolver,
    ExactLinearSDESolver,
    FractionalEulerMaruyamaSolver,
    FractionalSolver,
    GillespieSolver,
    GradientDescentSolver,
    GradientFlowSolver,
    IterationSolver,
    KineticSolver,
    LammpsSolver,
    LatticeSolver,
    MesaSolver,
    MetropolisSolver,
    MinimizeSolver,
    OptimalControlSolver,
    RenewalSolver,
    RootSolver,
    RungeKuttaSolver,
    ScipyODESolver,
    SDESolver,
    SemiLagrangianSolver,
    SplitSolver,
    StrangSplittingSolver,
    SymplecticSolver,
)
from ..enums import FormKind
from ..errors import MissingExtraError, NotPreparedError, ValidationError
from ..extras import has_extra
from ..types import VALUE_READER, Observable
from ._data import TIME, as_dataset

AUTO = 'auto'
SOLVERS: dict[str, type[BaseSolver]] = {
    'co_simulation': CoSimulationSolver,
    'exact_linear_sde': ExactLinearSDESolver,
    'fractional': FractionalSolver,
    'fractional_euler_maruyama': FractionalEulerMaruyamaSolver,
    'gillespie': GillespieSolver,
    'gradient_descent': GradientDescentSolver,
    'gradient_flow': GradientFlowSolver,
    'iteration': IterationSolver,
    'kinetic': KineticSolver,
    'lammps': LammpsSolver,
    'lattice': LatticeSolver,
    'mesa': MesaSolver,
    'metropolis': MetropolisSolver,
    'minimize': MinimizeSolver,
    'optimal_control': OptimalControlSolver,
    'renewal': RenewalSolver,
    'root': RootSolver,
    'runge_kutta': RungeKuttaSolver,
    'scipy_ode': ScipyODESolver,
    'sde': SDESolver,
    'semi_lagrangian': SemiLagrangianSolver,
    'split': SplitSolver,
    'strang_splitting': StrangSplittingSolver,
    'symplectic': SymplecticSolver,
}
BACKENDS: dict[str, type[BaseBackend]] = {'jax': JaxBackend, 'numba': NumbaBackend, 'numpy': NumpyBackend}
ROLES = ('start', 'drive', 'compare')
LEARNING = ('run', 'nudging')
LEARNING_PARAMS = ('strength',)
NUDGED_FORMS = (FormKind.ODE, FormKind.SDE)
SEQUENCE_DIMENSIONS = ('sample', 'episode')
STEP = 'step'
BINDING_LENGTH = 2
RUN_ARGUMENTS = (
    'random_state',
    'observables',
    'invariants',
    'bindings',
    'learning',
    'learning_params',
    'solver',
    'solver_params',
    'backend',
    'backend_params',
)
NUDGING = 'nudging'


class BaseSystem(BaseComponent[None]):
    """An abstract system, which is prepared once and simulated many times.

    A system takes each value in one place, as an estimator takes its params, `fit(X, y)`, and `predict(X)`. The
    constructor holds the model and how it is computed: the constants of the model, the seed, the observables, the
    invariants, the bindings of data, the learning option, the solver, and the backend, so `set_params` and `clone` see
    them. `prepare(data)` checks the components, turns them into a problem once, and takes the history: start values,
    drivers, observations, and training data. `simulate(horizon, data)` then solves the problem from the prepared start
    through the frame times of the horizon, with drivers over them, and returns the trajectory, so one prepared system
    runs many times, such as `LotkaVolterraSystem().prepare().simulate(horizon=5.0)`. The call states the horizon, as
    `predict(X)` states `X`, and only a static system runs without one. Its `_check` checks its constants first,
    with an error that names the system and the constant, and then its `_build_system` returns the `System` of its
    components, which `prepare` prepares as `system_`. A solver or a backend is a name, such as `solver='runge_kutta'`
    with `solver_params={'dt': 0.01}`, or an object, as `LogisticRegression` takes `solver`. It is the base of the
    systems of the gallery, such as predators and prey, reactions in a cell, and prices in a market.

    Read more in the user guide, under Systems.

    Attributes:
        system_:
            The prepared `System` of the components built from the constants of the model.

        observables_:
            The observables compiled with the problem, the param `observables` followed by those the built `System`
            takes from the constants of the model, such as the lowest energy found by an annealing.

        initial_state_:
            The starting values of a run, by dotted state name, `None` for the values of the elements. They are the
            start data of `prepare`, the values a system class tunes from the constants of its model, such as the
            ground state of a chain of spins, or the end state of the history that the learning option ran.

        start_time_:
            The time of the first frame of a run, 0 unless the start data or the learning option set it.

        bindings_:
            The system variable and the role, `'start'`, `'drive'`, or `'compare'`, of every variable of the data of
            `prepare`, by the name of the data variable.

    See Also:
        System: The system of components that every system class builds.

    Examples:
        >>> from skcomplex.systems import Element
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import BaseSystem, System
        >>> growth = Interaction('growth', constants={'r': 1.0, 'K': 100.0}, laws=lambda s: [DynamicLaw(
        ...     target=(x := s.get_value('population.x')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))])
        >>> system = System(components=[Element('population', states={'x': 10.0}), growth])
        >>> system = system.prepare({'population.x': 20.0})
        >>> isinstance(system, BaseSystem), float(system.simulate(horizon=5.0).times[-1]), system.bindings_
        (True, 5.0, {'population.x': ('population.x', 'start')})
    """

    system_: BaseSystem
    observables_: tuple[Observable, ...]
    initial_state_: Mapping[str, object] | None
    start_time_: float
    bindings_: dict[str, tuple[str, str]]
    states_: tuple[str, ...]
    constants_: tuple[str, ...]
    equations_: dict[str, str]
    form_: str
    solver_: BaseSolver
    backend_: BaseBackend
    _composite: CompositeSystem
    _problem: BaseProblem
    _tags: Tags
    _backend: BaseBackend | None
    _prepared_from: Mapping[str, object] = MappingProxyType({})
    _compiled: bool = False
    _tuned_state: Mapping[str, object] | None
    _variables: dict[str, str]
    _drive: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.generic]]]
    _compare: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.generic]]]
    _run_problem: BaseProblem

    _shared_arguments = RUN_ARGUMENTS

    def __init__(
        self,
        label: str = 'system',
        *,
        states: Mapping[str, object] | None = None,
        constants: Mapping[str, object] | None = None,
        laws: Callable[[SimpleNamespace], Sequence[BaseTerm]] | None = None,
        components: Sequence[BaseComponent] | None = None,
        space: BaseSpace | BaseNeighborhood | None = None,
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = AUTO,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = AUTO,
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        """Store the label, the values, the laws, the components, and how the system runs.

        Args:
            label:
                The label of the system, which names it when it is nested in another one.

            states:
                The states by name with their start values, such as `{'x': 10.0}`, or `None` for none. A state has a
                trajectory, and a state that no law changes keeps its start value.

            constants:
                The constants by name with their values, such as `{'g': 9.81}`, or `None` for none. A constant keeps
                one value through a run.

            laws:
                The function of the system view that returns the laws, such as
                `lambda system: [DynamicLaw(target=system.get_value('ball.x', order=2), rate=-9.81)]`, or `None`.

            components:
                The components the system holds, or `None` for none.

            space:
                The space the components live on or the cells the laws run over, or `None` for none.

            random_state:
                The seed or the generator of the random numbers, or `None` for fresh entropy. It seeds what the system
                draws when it is built, such as a random network, and the dynamics of every run. A seed starts the
                stream of a run spawned from `np.random.SeedSequence(random_state)`, so the dynamics never repeat the
                numbers that `check_random_state(random_state)` gives the build, and a generator is used as it is.

            observables:
                The observables compiled with the problem and recorded at every frame.

            invariants:
                The tolerance of each observable that must stay constant, or `None` for none.

            bindings:
                The system variable and the role of data variables, by the name of the data variable, such as
                `{'temperature': ('forcing.F', 'drive')}`, or `None` to bind every data variable to the system variable
                of its name. A role is `'start'`, which sets a state before the run, `'drive'`, which sets a variable
                to the data values as the run goes, or `'compare'`, which scores the run against the data or pulls it
                toward them. A data variable bound without a role, or by its name, drives a constant, starts a state
                given at one time, and compares a state or an observable given over time.

            learning:
                What `prepare` learns from the history of its data: `None` for nothing, `'run'` to run the system over
                the history with its drive data, or `'nudging'` to run it while pulling every compared state toward its
                data. Both keep the end state of the history in `initial_state_` and its time in `start_time_`.

            learning_params:
                The settings of the learning option, or `None` for its defaults. `'nudging'` takes `strength`, the rate
                at which a compared state is pulled toward its data, 1.0 by default. A large strength makes explicit
                solvers unstable.

            solver:
                The solver of the problem: `'auto'` for the one `system_` chooses, the name of a solver, such as
                `'gillespie'` or `'scipy_ode'`, or a solver.

            solver_params:
                The arguments of the solver a name gives, such as `{'method': 'LSODA'}`, or `None` for its defaults.

            backend:
                The backend that evaluates the compiled functions: `'auto'` for the one `system_` chooses, the name of a
                backend, `'numpy'`, `'numba'` or `'jax'`, or a backend.

            backend_params:
                The arguments of the backend a name gives, or `None` for its defaults.
        """
        super().__init__(label)
        self.states = states
        self.constants = constants
        self.laws = laws
        self.components = components
        self.space = space
        self.random_state = random_state
        self.observables = observables
        self.invariants = invariants
        self.bindings = bindings
        self.learning = learning
        self.learning_params = learning_params
        self.solver = solver
        self.solver_params = solver_params
        self.backend = backend
        self.backend_params = backend_params

    def _check(self) -> None:
        """Raise an error for a setting the system cannot take.

        A solver or a backend given as an object or by name checks its own options too, so a bad option fails when the
        system is prepared, not when it simulates.

        Raises:
            MissingExtraError:
                An extra the class of the system declares in `_extras` is not installed.

            ValidationError:
                The bindings are no dict of pairs of a system variable and a role, the learning option or its settings
                are unknown, the solver is not `'auto'`, a name, or a solver, the backend is not `'auto'`, a name, or a
                backend, the arguments of either are given without a name or do not fit it, an option of either is
                invalid, named in the message, or the laws are no function.
        """
        super()._check()
        self._check_law_function()
        self._check_extras()
        self._check_bindings()
        self._check_learning()
        self._check_setting('solver', self.solver, self.solver_params, SOLVERS, BaseSolver)
        self._check_setting('backend', self.backend, self.backend_params, BACKENDS, BaseBackend)

    @staticmethod
    def _get_owned_laws(
        laws: Callable[[SimpleNamespace], Sequence[BaseTerm]],
        label: str,
        names: Collection[str],
        at: str | None = None,
    ) -> Callable[[SimpleNamespace], Sequence[BaseTerm]]:
        """Return the law function whose short paths name the values of its component.

        Args:
            laws:
                The function of the system view that returns the laws.

            label:
                The label of the component that holds the laws.

            names:
                The names of the values of that component, which a path may give alone.

            at:
                The position of the cell that holds the values of that component, such as `'edge'`, read when a
                path to them gives none, or `None` for none.

        Returns:
            owned:
                The function that reads `get_value('n')` as `get_value('<label>.n')`.
        """

        def get_owned_laws(view: SimpleNamespace) -> Sequence[BaseTerm]:
            read = getattr(view, VALUE_READER)

            def get_value(path: str, **options: object) -> object:
                full = f'{label}.{path}' if path in names else path
                if at is not None and full.partition('.')[0] == label and options.get('at') is None:
                    options = {**options, 'at': at}
                return read(full, **options)

            return laws(SimpleNamespace(**{**vars(view), VALUE_READER: get_value}))

        return get_owned_laws

    def _get_value_names(self) -> set[str]:
        """Return the names of the states and constants the system declares."""
        return {*(self.states or {}), *(self.constants or {})}

    def _get_child_components(self) -> list[BaseComponent]:
        """Return the components of a composite, labelled `<composite>__<component>`.

        A law of a component reads a short path of its own first, then one of the composite, such as `cutoff` for
        `force_field.cutoff`.
        """
        names = self._get_value_names()
        compiled: list[BaseComponent] = []
        for component in self.components or ():
            child = clone(component)
            child.label = f'{self.label}{COMPOSITE_SEPARATOR}{component.label}'
            if isinstance(child, BaseSystem) and callable(child.laws):
                shared = names - child._get_value_names()
                child.laws = self._get_owned_laws(child.laws, self.label, shared)
            compiled.extend(child._get_compiled_components())
        return compiled

    def _check_components(self, kind: type[BaseComponent], held: str) -> None:
        """Raise an error for a component of another kind than the named use holds.

        Args:
            kind:
                The class every component must derive from.

            held:
                The kind of the components, in the plural, such as `'elements'`.

        Raises:
            ValidationError:
                A component is not of the kind, named in the message with its kind.
        """
        name = type(self).__name__
        for component in self.components or ():
            if not isinstance(component, kind):
                other = component._get_tags().kind
                error_msg = (
                    f'{name} {self.label!r} holds the {other} {component.label!r}, but an {name.lower()} holds '
                    f'{held} only. A System holds components of every kind, such as System(components=[ball, gravity]).'
                )
                raise ValidationError(error_msg)

    def _check_law_function(self) -> None:
        """Raise an error for laws that are no function of the system view."""
        laws = getattr(self, 'laws', None)
        if laws is None or callable(laws):
            return
        error_msg = (
            f'The laws of {self.label!r} are {laws!r}. Give a function of the system view that returns the laws, such '
            "as `laws=lambda system: [DynamicLaw(target=system.get_value('ball.x', order=2), rate=-9.81)]`."
        )
        raise ValidationError(error_msg)

    def _check_extras(self) -> None:
        """Raise an error for an extra of `_extras` that is not installed."""
        for extra in getattr(type(self), '_extras', ()):
            if not has_extra(extra):
                error_msg = (
                    f"The system {type(self).__name__} needs the extra '{extra}'. "
                    f"Install it with `pip install 'scikit-complexity[{extra}]'`."
                )
                raise MissingExtraError(error_msg)

    def _check_bindings(self) -> None:
        """Raise an error for bindings that are no dict of variable and role pairs."""
        if self.bindings is None:
            return
        if not isinstance(self.bindings, Mapping):
            error_msg = (
                f'The bindings of the system {self.label!r} are {self.bindings!r}. Give a dict from a data variable '
                "to a pair of a system variable and a role, such as {'temperature': ('forcing.F', 'drive')}."
            )
            raise ValidationError(error_msg)
        for name, binding in self.bindings.items():
            pair = isinstance(binding, tuple | list) and len(binding) == BINDING_LENGTH
            if not isinstance(name, str) or not pair or not isinstance(binding[0], str) or binding[1] not in ROLES:
                error_msg = (
                    f'The binding {name!r}: {binding!r} of the system {self.label!r} is not a pair of a dotted system '
                    f'variable and one of the roles {", ".join(map(repr, ROLES))}.'
                )
                raise ValidationError(error_msg)

    def _check_learning(self) -> None:
        """Raise an error for an unknown learning option or settings of it."""
        if self.learning is not None and self.learning not in LEARNING:
            error_msg = (
                f'The learning of the system {self.label!r} is {self.learning!r}. Choose `None` or one of '
                f'{", ".join(map(repr, LEARNING))}.'
            )
            raise ValidationError(error_msg)
        params = self.learning_params
        if params is None:
            return
        if not isinstance(params, Mapping) or self.learning != NUDGING or set(params) - set(LEARNING_PARAMS):
            error_msg = (
                f'The learning_params of the system {self.label!r} are {params!r}. Only `learning={NUDGING!r}` takes '
                f'settings, a dict with the keys {", ".join(map(repr, LEARNING_PARAMS))}.'
            )
            raise ValidationError(error_msg)
        strength = params.get('strength', 1.0)
        if isinstance(strength, bool) or not isinstance(strength, int | float) or not strength > 0:
            error_msg = f'The strength of nudging of the system {self.label!r} is {strength!r}. Give a positive number.'
            raise ValidationError(error_msg)

    def _check_setting(
        self,
        name: str,
        value: object,
        params: object,
        named: Mapping[str, type[BaseSolver] | type[BaseBackend]],
        kind: type[BaseSolver | BaseBackend],
    ) -> None:
        """Raise an error for a solver or a backend the system cannot take."""
        given = isinstance(value, str) and value in named
        if not isinstance(value, kind) and value != AUTO and not given:
            error_msg = (
                f'The {name} of the system {self.label!r} must be {AUTO!r}, a {kind.__name__}, or one of the names '
                f'{", ".join(map(repr, named))}, not {value!r}.'
            )
            raise ValidationError(error_msg)
        if params is not None and (not isinstance(params, Mapping) or not given):
            error_msg = (
                f'The {name}_params of the system {self.label!r} must be a mapping of arguments given with the name '
                f'of a {name}, not {params!r} with the {name} {value!r}.'
            )
            raise ValidationError(error_msg)
        built = self._get_run_setting(name, value, params, named, kind)
        if built is not None:
            built._check()

    def _get_run_setting(
        self,
        name: str,
        value: object,
        params: object,
        named: Mapping[str, type[BaseSolver] | type[BaseBackend]],
        kind: type[BaseSolver | BaseBackend],
    ) -> BaseSolver | BaseBackend | None:
        """Return the solver or the backend given as an object or a name, or `None`.

        Args:
            name:
                The setting, `'solver'` or `'backend'`, named in the message.

            value:
                The solver or the backend, an object, a name, or another value.

            params:
                The arguments of the class that the name gives, or `None` for none.

            named:
                The class of every name.

            kind:
                The base class of the setting.

        Returns:
            setting:
                The solver or the backend, or `None` for a value that is neither an object of the kind nor a name.

        Raises:
            ValidationError:
                The arguments do not fit the class that the name gives, named in the message.
        """
        if isinstance(value, kind):
            return value
        if not isinstance(value, str) or value not in named:
            return None
        arguments = dict(params) if isinstance(params, Mapping) else {}
        try:
            return named[value](**arguments)
        except TypeError as error:
            error_msg = f'The {name}_params of the system {self.label!r} do not fit the {name} {value!r}: {error}'
            raise ValidationError(error_msg) from error

    def _get_chosen_solver(self) -> BaseSolver | None:
        """Return the solver given as an object or a name, or `None` for `'auto'`."""
        solver = self._get_run_setting('solver', self.solver, self.solver_params, SOLVERS, BaseSolver)
        return solver if isinstance(solver, BaseSolver) else None

    def _get_chosen_backend(self) -> BaseBackend | None:
        """Return the backend given as an object or a name, or `None` for `'auto'`."""
        backend = self._get_run_setting('backend', self.backend, self.backend_params, BACKENDS, BaseBackend)
        return backend if isinstance(backend, BaseBackend) else None

    def _get_composite(self) -> CompositeSystem:
        """Return the composite of the components that the engine compiles.

        A copy of the system builds the components, so reading the tags before `prepare` changes nothing.
        """
        return clone(self)._build_system()._get_composite()

    def _get_tags(self) -> Tags:
        """Return the tags of the system.

        A prepared system gives the tags its compile learned, with the kinds and forms of the laws, the noise, and the
        form of the problem. A system not prepared gives the tags its components declare, so the kinds of laws that
        interactions learn only when they are prepared, such as those of `Interaction('flip', laws=...)`, are unknown
        until `prepare`, which compiles the system once anyway. A system whose params changed since `prepare` gives
        the tags its components declare, since the learned tags may no longer hold. Its extras are those its class
        declares in `_extras` and those of the solver and the backend it is given.
        """
        tags = self.system_._tags if self._compiled and not self._get_changed() else self._get_composite().get_tags()
        runners = [runner for runner in (self._get_chosen_solver(), self._get_chosen_backend()) if runner is not None]
        extras = {
            *getattr(type(self), '_extras', ()),
            *(extra for runner in runners for extra in runner.get_tags().extras),
        }
        return dataclasses.replace(tags, extras=tags.extras | extras)

    def _get_param_values(self) -> dict[str, object]:
        """Return the params of the system and of its components by name."""
        return self.get_params(deep=True)

    def _get_snapshot(self) -> dict[str, object]:
        """Return the params of the system by name, with copies of their arrays.

        `prepare` keeps them to tell later which params changed, so an array changed in place, such as one that
        `np.asarray(system.get_params()[name])` returns, still counts as changed.
        """
        return {
            name: value.copy() if isinstance(value, np.ndarray) else value
            for name, value in self._get_param_values().items()
        }

    def _get_changed(self) -> list[str]:
        """Return the names of the params that changed since the system was prepared."""
        prepared = self._prepared_from
        return [
            name for name, value in self._get_param_values().items() if not self._is_equal(prepared.get(name), value)
        ]

    def _check_prepared(self) -> None:
        """Raise an error for a system not prepared, or changed since it was prepared.

        Raises:
            NotPreparedError:
                The system was never prepared, or a param changed after `prepare`, named in the message.
        """
        if not self._compiled:
            error_msg = f'The system {self.label!r} must be prepared before it simulates. Call `prepare()` first.'
            raise NotPreparedError(error_msg)
        changed = self._get_changed()
        if changed:
            error_msg = (
                f'The params {", ".join(changed)} of the system {self.label!r} changed since it was prepared. '
                'Call `prepare()` again.'
            )
            raise NotPreparedError(error_msg)

    @abstractmethod
    def _build_system(self) -> BaseSystem:
        """Return the `System` of the components, built from the constants of the system.

        `_check` has checked the label and the constants before. A system whose observables depend on its constants,
        such as the energy of a lattice of spins, gives them to the `System` it returns, and they follow the
        observables of the param `observables`.
        """

    def _prepare(self, context: None = None) -> None:
        """Set what the system derives once its `System` is prepared, nothing by default.

        A subclass whose starting values depend on its constants sets `initial_state_` after
        `super()._prepare(context)`.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """

    def _prepare_system(self) -> None:
        """Build and compile the system, then let the hook `_prepare` set what it derives."""
        self._compile_system()
        self._prepare(None)

    def _compile_system(self) -> None:
        """Build the `System` of the components, apply the settings, and prepare it.

        The observables, and the solver and the backend unless they are `'auto'`, replace those of the built `System`.
        """
        system = self._build_system()
        self.observables_ = (*self.observables, *system.observables)
        self.initial_state_ = None
        settings: dict[str, object] = {'observables': self.observables_}
        if self.solver != AUTO:
            settings.update(solver=self.solver, solver_params=self.solver_params)
        if self.backend != AUTO:
            settings.update(backend=self.backend, backend_params=self.backend_params)
        self.system_ = system.set_params(**settings).prepare()
        self.states_, self.constants_, self.equations_ = (
            self.system_.states_,
            self.system_.constants_,
            self.system_.equations_,
        )
        self.form_, self.solver_, self.backend_ = self.system_.form_, self.system_.solver_, self.system_.backend_
        self._prepared_from = self._get_snapshot()

    def _get_default_data(self) -> Data | None:
        """Return the history `prepare` takes when it is given no data, `None` for none.

        A system class that learns from data of its own, such as the stream of bits a recurrent network trains on,
        returns them.
        """
        return None

    def _get_variables(self) -> dict[str, str]:
        """Return the kind of every variable that data can bind, by dotted name.

        The kinds are `state`, `constant`, and `observable`, which also covers the reports of agent-based rules, and
        for a system that trains, `training` for a constant of its nested system and `weights` for its loss and
        metrics.
        """
        problem = self.system_._problem
        variables = dict.fromkeys(self.constants_, 'constant')
        variables |= dict.fromkeys((Layout.get_display_name(name) for name in problem.constants.names), 'constant')
        variables |= dict.fromkeys([*self.states_, f'{self.system_.label}.state'], 'state')
        variables |= dict.fromkeys(
            (Layout.get_display_name(name) for name in problem.states.names),
            'state',
        )
        variables |= {
            f'{scope}/{observable.label}' if scope else observable.label: 'observable'
            for scope, observable in problem.observables
        }
        variables |= dict.fromkeys(self._get_reports(problem), 'observable')
        if isinstance(problem, LearningProblem) and problem.inner is not None:
            path = getattr(self.system_.solver_, 'system', None)
            variables |= {f'{path}.{name}': 'training' for name in problem.inner.constants.names}
            variables |= {f'solver/{label}': 'weights' for label in problem.measures}
        return variables

    @staticmethod
    def _get_reports(problem: BaseProblem) -> list[str]:
        """Return the paths of the values an agent-based problem reports every frame.

        They are the reports of its interactions and agents.
        """
        owners = [(item.path, type(item.interaction)) for item in getattr(problem, 'interactions', ())]
        owners += [
            (
                compiled.path,
                compiled.element.element if isinstance(compiled.element, GroupElement) else type(compiled.element),
            )
            for compiled in getattr(problem, 'agents', ())
        ]
        return [f'{path}.{name}' for path, component in owners for name in component._reports]

    def _get_data_role(self, name: str, variable: xr.DataArray) -> tuple[str, str]:
        """Return the system variable and the role a data variable binds to.

        An explicit binding wins. Otherwise the variable binds to the system variable of its name, and its role follows
        the kind of that variable and whether the data run over time.

        Args:
            name:
                The name of the data variable.

            variable:
                The values of the data variable.

        Returns:
            binding:
                The name of the system variable and the role of the data variable.

        Raises:
            ValidationError:
                The data variable names no variable of the system, or a binding names an unknown system variable,
                named in the message.
        """
        variables = self._variables
        bound = (self.bindings or {}).get(name)
        target = bound[0] if bound is not None else name
        kind = variables.get(target)
        if kind is None:
            error_msg = (
                f'The data variable {name!r} names no variable of the system {self.label!r}. Bind it with '
                f'`bindings={{{name!r}: (variable, role)}}`, or name one of {", ".join(variables)}.'
            )
            raise ValidationError(error_msg)
        if bound is not None:
            return target, str(bound[1])
        over_time = TIME in variable.dims and variable.sizes[TIME] > 1
        if kind in {'constant', 'training'}:
            return target, 'drive'
        if kind == 'state' and not over_time:
            return target, 'start'
        return target, 'compare'

    @staticmethod
    def _get_series(variable: xr.DataArray) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.generic]]:
        """Return the times and the values of a data variable, over `time` or at all times.

        Times at which the variable holds only NaN are left out.
        """
        if TIME not in variable.dims:
            return np.array([-np.inf]), np.asarray(variable.values)[np.newaxis]
        ordered = variable.transpose(TIME, ...)
        values = np.asarray(ordered.values)
        times = np.asarray(ordered[TIME].values, dtype=float)
        if values.dtype.kind == 'f':
            kept = ~np.isnan(values.reshape(len(times), -1)).all(axis=1)
            times, values = times[kept], values[kept]
        return times, values

    def _check_members(self, name: str, target: str, values: npt.NDArray[np.generic]) -> None:
        """Raise an error for values along `member` of another size than the group."""
        problem = self.system_._problem
        internal = Layout.get_internal_name(target)
        if not problem.states.has(internal) or np.ndim(values) == 0:
            return
        members = problem.states.get_entry(internal).members
        if members is not None and np.shape(values)[0] not in {1, members}:
            error_msg = (
                f'The data give {name} {np.shape(values)[0]} values along member, but the group of {target} has '
                f'{members} members.'
            )
            raise ValidationError(error_msg)

    def _get_start(self, name: str, target: str, variable: xr.DataArray) -> tuple[object, float | None]:
        """Return the start value of a data variable and its time, or `None`."""
        times, values = self._get_series(variable)
        value = values[-1]
        if np.ndim(value) == 0 and isinstance(value.item() if hasattr(value, 'item') else value, str):
            return str(value.item() if hasattr(value, 'item') else value), None
        self._check_members(name, target, np.asarray(value))
        start = None if not np.isfinite(times[-1]) else float(times[-1])
        return (value.item() if np.ndim(value) == 0 else np.asarray(value)), start

    def _get_training(self, roles: Mapping[str, tuple[str, str]], dataset: xr.Dataset) -> BaseProblem:
        """Return the problem of a system that trains, with its training data."""
        problem = self.system_._problem
        if not isinstance(problem, LearningProblem):
            return problem
        kinds = self._variables
        values: dict[str, npt.ArrayLike] = {}
        weights: dict[str, npt.ArrayLike] = {}
        times = None
        prefix = f'{getattr(self.system_.solver_, "system", "")}.'
        for name, (target, role) in roles.items():
            variable = dataset[name]
            ordered = variable.transpose(*[dim for dim in (*SEQUENCE_DIMENSIONS, STEP) if dim in variable.dims], ...)
            if kinds[target] == 'training' and role == 'drive':
                values[target.removeprefix(prefix)] = np.asarray(ordered.values, dtype=float)
                times = np.asarray(ordered[STEP].values, dtype=float) if STEP in ordered.coords else times
            elif kinds[target] == 'weights':
                weights[target.removeprefix('solver/')] = np.asarray(ordered.values, dtype=float)
        if not values:
            return problem
        return problem.get_with_data(values, weights, times, prefix.rstrip('.'))

    def _set_history(self, data: Data | None) -> None:
        """Convert and bind the data of `prepare` and set the history."""
        source = self._get_default_data() if data is None else data
        dataset = xr.Dataset() if source is None else as_dataset(source)
        roles = {str(name): self._get_data_role(str(name), dataset[name]) for name in dataset.data_vars}
        self.bindings_ = roles
        starts: dict[str, object] = {}
        times: set[float] = set()
        self._drive, self._compare = {}, {}
        for name, (target, role) in roles.items():
            if self._variables[target] in {'training', 'weights'}:
                continue
            if role == 'start':
                starts[target], time = self._get_start(name, target, dataset[name])
                times |= set() if time is None else {time}
            elif role == 'drive':
                self._drive[Layout.get_internal_name(target)] = self._get_series(dataset[name])
            else:
                self._compare[Layout.get_internal_name(target)] = self._get_series(dataset[name])
        if len(times) > 1:
            error_msg = f'The start data of the system {self.label!r} are at several times, {sorted(times)}. Give one.'
            raise ValidationError(error_msg)
        self.start_time_ = times.pop() if times else 0.0
        tuned = dict(self._tuned_state or {})
        self.initial_state_ = {**tuned, **starts} if starts or tuned else None
        self._run_problem = self._get_training(roles, dataset)
        if self.learning is not None:
            self._learn_history()

    def _get_history_times(self) -> npt.NDArray[np.float64]:
        """Return the times of the drive and compare data after the start time.

        Returns:
            times:
                The finite times of the drive and compare data after the start time, in increasing order.

        Raises:
            ValidationError:
                The data of `prepare` hold no series over time to learn from.
        """
        series = [*self._drive.values(), *self._compare.values()]
        times = np.unique(np.concatenate([np.zeros(0), *(times for times, _ in series)]))
        times = times[np.isfinite(times) & (times > self.start_time_)]
        if not times.size:
            error_msg = (
                f'The system {self.label!r} learns with `learning={self.learning!r}` from a history over time. Give '
                'drive or compare data over `time` to `prepare`.'
            )
            raise ValidationError(error_msg)
        return times

    def _get_nudged(self) -> tuple[BaseSystem, dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.generic]]]]:
        """Return the system that pulls compared states toward data, with its drive.

        Returns:
            nudged:
                The system with a nudging interaction per compared state, and the `(times, values)` that drive it by
                name.

        Raises:
            ValidationError:
                The form has no rate laws to add to, or a compared variable is no state of an element, named in the
                message.
        """
        if self.system_._problem.form not in NUDGED_FORMS:
            error_msg = (
                f'The system {self.label!r} is a {self.form_}, but nudging needs rate laws, of ordinary or stochastic '
                'differential equations, to add the pull toward the data to.'
            )
            raise ValidationError(error_msg)
        strength = float(cast(float, (self.learning_params or {}).get('strength', 1.0)))
        built = clone(self)._build_system()
        components, drive = list(built._get_components()), {}
        for index, (name, (times, values)) in enumerate(self._compare.items()):
            element, _, state = name.rpartition('.')
            if self._variables.get(Layout.get_display_name(name)) != 'state' or not element or '/' in element:
                error_msg = f'Nudging pulls states of elements toward their data, and {name} is none of them.'
                raise ValidationError(error_msg)
            label = f'{NUDGING}{index}'
            nudging = GenericInteraction(label)
            nudging.constants = {'strength': strength, 'd': values[0]}
            nudging.laws = self._get_nudging_laws(f'{element}.{state}')
            components.append(nudging)
            drive[f'{label}.d'] = (times, values)
        settings: dict[str, object] = {'components': components}
        if self.solver != AUTO:
            settings.update(solver=self.solver, solver_params=self.solver_params)
        return built.set_params(**settings).prepare(), {**self._drive, **drive}

    @staticmethod
    def _get_nudging_laws(path: str) -> Callable[[SimpleNamespace], list[DynamicLaw]]:
        """Return the function of the laws that pull a state toward the driven value `d`."""

        def get_laws(system: SimpleNamespace) -> list[DynamicLaw]:
            value, pull = system.get_value(path), system.get_value('strength') * system.get_value('d')
            return [
                DynamicLaw(target=system.get_value(path, order=1), rate=pull - system.get_value('strength') * value),
            ]

        return get_laws

    def _learn_history(self) -> None:
        """Run the system over the history and start later runs at its end."""
        times = self._get_history_times()
        runner, drive = (self, self._drive) if self.learning != NUDGING else self._get_nudged()
        trajectory = runner._run(
            times,
            drive=drive,
            initial_state=self.initial_state_,
            start_time=self.start_time_,
            random_state=self.random_state,
        )
        problem = trajectory.problem
        self.initial_state_ = {
            Layout.get_display_name(name): problem.states.read(trajectory.states[-1], name)
            for name in problem.states.names
        }
        self.start_time_ = float(trajectory.times[-1])

    def _run(
        self,
        horizon: Horizon,
        *,
        drive: Mapping[str, tuple[npt.ArrayLike, npt.ArrayLike]],
        initial_state: Mapping[str, object] | None,
        start_time: float,
        random_state: int | np.random.Generator | None,
        observers: Sequence[BaseObserver] = (),
        clock: BaseClock | None = None,
        checked: bool = False,
        record_draws: bool = False,
        replay: TrajectoryResult | None = None,
    ) -> TrajectoryResult:
        """Run the prepared system through a horizon from given start values."""
        prepared = self.system_
        named = any(isinstance(value, str) for value in (initial_state or {}).values())
        compiled = None if named else (getattr(self, '_run_problem', prepared._problem), prepared.solver_)
        return run_problem(
            prepared._composite,
            compiled,
            horizon=horizon,
            start_time=start_time,
            initial_state=initial_state,
            solver=prepared.solver_ if compiled is None else None,
            backend=prepared._backend,
            observables=self.observables_ if compiled is None else (),
            observers=observers,
            invariants=self.invariants,
            drive=drive,
            random_state=random_state,
            checked=checked,
            clock=clock,
            record_draws=record_draws,
            replay=replay,
        )

    def _get_horizon(self, horizon: Horizon | None) -> Horizon:
        """Return the horizon of a run, the given one or the start time of a static system.

        Args:
            horizon:
                The horizon of the call, or `None`, which only a static system takes.

        Returns:
            horizon:
                The given horizon, else the start time of a static system.

        Raises:
            ValidationError:
                The call gives no horizon and the system is not static.
        """
        if horizon is not None:
            return horizon
        if self.system_._problem.form == FormKind.STATIC:
            return self.start_time_
        error_msg = (
            f'The system {self.label!r} runs to the horizon of the call. Pass one to `simulate`, an end time such as '
            '`simulate(horizon=10)`, or the frame times such as `simulate(horizon=np.linspace(0.0, 10.0, 101))`.'
        )
        raise ValidationError(error_msg)

    def _is_agent_value(self, name: str, target: str) -> bool:
        """Return whether an unbound data variable names a value of agents.

        The values of a group of agents, such as the saving rate of savers, are held by the agents rather than by the
        state vector, so data of `simulate` set them as they set a constant.
        """
        unbound = name not in (self.bindings or {})
        problem = self.system_._problem
        return (
            unbound
            and self._variables.get(target) == 'state'
            and not problem.states.has(
                Layout.get_internal_name(target),
            )
        )

    def _get_query_drive(
        self,
        data: Data | None,
    ) -> dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.generic]]]:
        """Return the drive data of a run, from `prepare` and `simulate`.

        Args:
            data:
                The drivers over the horizon given to `simulate`, or `None` for none.

        Returns:
            drive:
                The `(times, values)` that drive the run by name, the data of `simulate` taking over from their first
                time on.

        Raises:
            ValidationError:
                A variable of the data of `simulate` starts or compares, named in the message.
        """
        drive = dict(self._drive)
        if data is None:
            return drive
        dataset = as_dataset(data)
        for name in dataset.data_vars:
            target, role = self._get_data_role(str(name), dataset[name])
            if role != 'drive' and not self._is_agent_value(str(name), target):
                error_msg = (
                    f'The data of `simulate` hold {name}, whose role is {role}. The data of `simulate` drive the run '
                    f'over the horizon, so pass {role} values to `prepare`.'
                )
                raise ValidationError(error_msg)
            times, values = self._get_series(dataset[name])
            key = Layout.get_internal_name(target)
            if key in drive:
                before = drive[key][0] < times[0]
                times = np.concatenate([drive[key][0][before], times])
                values = np.concatenate([drive[key][1][before], values])
            drive[key] = (times, values)
        return drive

    def prepare(self, data: Data | None = None) -> Self:
        """Check and compile the system once, and take its history.

        The history is the data of the run up to now: start values, drivers, observations, and training data, which
        `bindings` binds to system variables and roles. Preparing again with other data and unchanged params does
        not compile again. With the option `learning`, the system then runs over the history and keeps its end state.

        Args:
            data:
                The history, a dict of `name: (times, values)` or `name: value`, a pandas DataFrame indexed by time, an
                `xarray.Dataset`, or a trajectory, or `None` for the default history of the system, none for most.

        Returns:
            self:
                The prepared system, with `system_`, `bindings_`, `initial_state_`, and `start_time_`.

        Raises:
            MissingExtraError:
                The system, a component, its solver, or its backend needs an extra that is not installed.

            ValidationError:
                A setting is invalid, or the data are of an unknown type, name no variable of the system, or do not fit
                it, named in the message.

        Examples:
            >>> from skcomplex.systems import Element
            >>> from skcomplex.systems import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> growth = Interaction('growth', constants={'r': 1.0, 'K': 100.0}, laws=lambda s: [DynamicLaw(
            ...     target=(x := s.get_value('population.x')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))])
            >>> system = System(components=[Element('population', states={'x': 10.0}), growth])
            >>> system = system.prepare({'population.x': 50.0})
            >>> system.initial_state_, round(float(system.simulate(horizon=1.0).get_values('population.x')[0]), 1)
            ({'population.x': 50.0}, 50.0)
        """
        self._check()
        if not self._compiled or self._get_changed():
            self._prepare_system()
            self._tuned_state = self.initial_state_
            self._variables = self._get_variables()
            self._compiled = True
        self._set_history(data)
        return self

    def _simulate(
        self,
        horizon: Horizon | None = None,
        *,
        data: Data | None = None,
        random_state: int | np.random.Generator | None = None,
        observers: Sequence[BaseObserver] = (),
        clock: BaseClock | None = None,
        checked: bool = False,
        record_draws: bool = False,
        replay: TrajectoryResult | None = None,
    ) -> TrajectoryResult:
        """Simulate the prepared system with the random state of a run."""
        self._check_prepared()
        return self._run(
            self._get_horizon(horizon),
            drive=self._get_query_drive(data),
            initial_state=self.initial_state_,
            start_time=self.start_time_,
            random_state=random_state,
            observers=observers,
            clock=clock,
            checked=checked,
            record_draws=record_draws,
            replay=replay,
        )

    def simulate(
        self,
        horizon: Horizon | None = None,
        data: Data | None = None,
        observers: Sequence[BaseObserver] = (),
        *,
        clock: BaseClock | None = None,
        checked: bool = False,
        record_draws: bool = False,
        replay: TrajectoryResult | None = None,
    ) -> TrajectoryResult:
        """Simulate the prepared system through the frame times of a horizon.

        A run starts from the prepared state, the start values of `prepare` at `start_time_`, and reuses the problem
        compiled by `prepare`, so a prepared system simulates many times with different horizons and drivers. The
        random numbers of a run come from the param `random_state`, so a seed gives the same run every time and
        `None` a fresh one.

        Args:
            horizon:
                The end time, with frames at the default spacing of the form, 1 apart for discrete forms, or the array
                of frame times after the start. A static system, which only solves its objectives and constraints,
                needs none.

            data:
                The drivers over the horizon, such as a forcing scenario, in any type `prepare` takes, or `None` for
                none. They take over the drive data of `prepare` of the same variable from their first time on.

            observers:
                The observers that watch the run, such as a Rerun recording.

            clock:
                The clock that paces the run, or `None` to run as fast as possible.

            checked:
                Whether every frame checks that states stay in their domains.

            record_draws:
                Whether the run records its random draws.

            replay:
                A trajectory whose recorded draws the run replays, or `None`.

        Returns:
            trajectory:
                The states and observables of the run at every frame.

        Raises:
            NotPreparedError:
                The system was not prepared, or a param changed since it was prepared.

            ValidationError:
                No horizon is given to a system that is not static, a frame time does not fit the form, or the data
                start or compare a variable, named in the message.

        Examples:
            >>> from skcomplex.systems import Element
            >>> from skcomplex.systems import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> growth = Interaction('growth', constants={'r': 1.0, 'K': 100.0}, laws=lambda s: [DynamicLaw(
            ...     target=(x := s.get_value('population.x')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))])
            >>> meadow = System('meadow', components=[Element('population', states={'x': 10.0}), growth])
            >>> system = System(components=[meadow]).prepare()
            >>> short, frames = system.simulate(horizon=5.0), system.simulate(horizon=[1.0, 2.5, 10.0])
            >>> float(short.times[-1]), frames.times.tolist()
            (5.0, [0.0, 1.0, 2.5, 10.0])
        """
        return self._simulate(
            horizon,
            data=data,
            random_state=self.random_state,
            observers=observers,
            clock=clock,
            checked=checked,
            record_draws=record_draws,
            replay=replay,
        )
