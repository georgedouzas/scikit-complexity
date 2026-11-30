"""Define the abstract base of systems, prepared once and simulated many times."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from ..components import Observable, Tags
from ..components.base import BaseComponent
from ..engine.backends import BaseBackend
from ..engine.compile import OperatorCompiler
from ..engine.compile._learning_compiler import _LearningCompiler
from ..engine.compile._pass_compiler import PassCompiler
from ..engine.problems import BaseProblemSpec
from ..engine.problems._composite_system import _CompositeSystem
from ..engine.runtime import BaseClock, BaseObserver, Trajectory
from ..engine.runtime._utils import run_problem
from ..engine.solvers import BaseSolver
from ..enums import FormKind
from ..errors import NotPreparedError, ValidationError

AUTO = 'auto'
SETTINGS = ('solver', 'backend')
SYSTEMS_PACKAGE = ('skcomplex', 'systems')
LEARNED = ('states_', 'parameters_', 'equations_', 'form_', 'solver_', 'backend_')


class BaseSystem(BaseComponent[None]):
    """An abstract system, which is prepared once and simulated many times.

    `prepare` checks the components of the system and turns them into a problem once, as `fit` does for a scikit-learn
    estimator. `simulate` then solves that problem from a starting point and returns its trajectory, as `predict` does,
    so one prepared system runs many times, such as `LotkaVolterraSystem().prepare().simulate(until=5.0)`. A ready-made
    system takes the parameters of its model as arguments of `__init__`, with `solver` and `backend`. Its `_check`
    checks them first, with an error that names the system and the parameter, and then its `_prepare` builds
    `system_`, the `System` of its components. The settings of its runs, the seed, the end time, the time between
    frames, the observables, and the invariants, are parameters too, so `set_params` and `clone` see them. It is the
    base of the ready-made systems of predators and prey, of reactions in a cell, and of prices in a market.

    Read more in the user guide, under Systems.

    Attributes:
        system_:
            The prepared `System` of the components built from the parameters of the model.

        observables_:
            The observables compiled with the problem, the parameter `observables` unless `_prepare` sets them from the
            parameters of the model, such as the lowest energy found by an annealing.

        initial_state_:
            The starting values `simulate` uses when a call gives none, `None` for the values of the elements unless
            `_prepare` sets them from the parameters of the model, such as the ground state of a chain of spins.

    See Also:
        System: The system of components that every ready-made system builds.

    Examples:
        >>> from skcomplex.core.systems import BaseSystem
        >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
        >>> system = LotkaVolterraSystem().prepare()
        >>> isinstance(system, BaseSystem), float(system.simulate(until=5.0).times[-1])
        (True, 5.0)
    """

    until: float | None = None
    dt: float | None = None
    observables: Sequence[Observable] = ()
    invariants: Mapping[str, float] | None = None
    schedule: ClassVar[Mapping[str, Callable[[float], float | npt.ArrayLike]] | None] = None

    system_: BaseSystem
    observables_: tuple[Observable, ...]
    initial_state_: Mapping[str, object] | None
    states_: tuple[str, ...]
    parameters_: tuple[str, ...]
    equations_: dict[str, str]
    form_: str
    solver_: BaseSolver
    backend_: BaseBackend
    _composite: _CompositeSystem
    _problem: BaseProblemSpec
    _backend: BaseBackend | None

    def __init__(
        self,
        label: str = 'system',
        *,
        random_state: int | np.random.Generator | None = None,
        until: float | None = None,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = AUTO,
        backend: BaseBackend | str = AUTO,
    ) -> None:
        """Store the label and the settings of the system.

        Args:
            label:
                The label of the system, which names it when it is nested in another one.

            random_state:
                The seed or the generator of the random numbers, or `None` for fresh entropy. It seeds what the system
                draws when it is built, such as a random network, and the dynamics of every run. A seed starts the
                stream of a run spawned from `np.random.SeedSequence(random_state)`, so the dynamics never repeat the
                numbers that `np.random.default_rng(random_state)` gives the build, and a generator is used as it is.

            until:
                The end time of a run, or `None` for none. A static system, which only solves its objectives and
                constraints, needs none.

            dt:
                The time between frames, or `None` for the default of the form of the problem.

            observables:
                The observables compiled with the problem and recorded at every frame.

            invariants:
                The tolerance of each observable that must stay constant, or `None` for none.

            solver:
                The solver of the problem, or `'auto'` for the one `system_` chooses.

            backend:
                The backend that evaluates the compiled functions, or `'auto'` for the one `system_` chooses.
        """
        super().__init__(label)
        self.random_state = random_state
        self.until = until
        self.dt = dt
        self.observables = observables
        self.invariants = invariants
        self.solver = solver
        self.backend = backend

    def _check(self) -> None:
        """Raise an error for a label, a solver, or a backend the system cannot take.

        A solver or a backend given as an object checks its own options too, so a bad option fails when the system is
        prepared, not when it simulates.

        Raises:
            ValidationError:
                The solver is not `'auto'` or a solver, the backend is not `'auto'` or a backend, or an option of
                either is invalid, named in the message.
        """
        super()._check()
        for name, kind in (('solver', BaseSolver), ('backend', BaseBackend)):
            value = getattr(self, name)
            if value != AUTO and not isinstance(value, kind):
                error_msg = (
                    f'The {name} of the system {self.label!r} must be {AUTO!r} or a {kind.__name__}, not {value!r}.'
                )
                raise ValidationError(error_msg)
            if isinstance(value, kind):
                value._check()

    def _get_composite(self) -> _CompositeSystem:
        """Return the composite of the components that the engine compiles.

        A copy of the system builds the components, so reading the tags before `prepare` changes nothing.
        """
        built = clone(self)
        built._prepare(None)
        return built.system_._get_composite()

    def _get_tags(self) -> Tags:
        """Return the tags derived from the components of the system.

        The domains of an element given only by its values, such as `Element('ball', values={'x': 10.0})`, follow from
        the laws that change them, so the states and parameters of such elements are inferred first. The kinds of laws
        that interactions learn only when they are prepared, such as those of `Interaction('flip', laws=...)`, follow
        from the census of the laws of the system, and so does their randomness when their kinds draw, such as noise.
        A system of operators takes no census, since `OperatorCompiler` reads its laws, so only its declarations give
        its tags. A system that trains a nested system, such as a recurrent network fitted to data, takes the census of
        the nested system, since that is the system its runs compile.
        """
        compiler = PassCompiler()
        composite = self._get_composite()
        training = _LearningCompiler._find_training(composite)
        trained = _LearningCompiler._find_system(composite, training.system) if training is not None else None
        declared = compiler._get_declared_system(trained or composite)
        tags = declared._get_tags()
        if tags.laws is not None or OperatorCompiler._contains_operator(declared):
            return tags
        census = compiler._get_census_of(declared, compiler.nodes_).census
        if census is None or census.errors:
            return tags
        learned = self._get_law_tags([type(record.law) for record in census.records])
        randomness = 'stochastic' if learned.randomness == 'stochastic' else tags.randomness
        return replace(tags, laws=learned.laws, randomness=randomness, time=tags.time or learned.time)

    def _get_values(self) -> dict[str, object]:
        """Return the parameters of the system and of its components by name."""
        return self.get_params(deep=True)

    def _check_prepared(self) -> None:
        """Raise an error for a system not prepared, or changed since it was prepared.

        Raises:
            NotPreparedError:
                The system was never prepared, or a parameter changed after `prepare`, named in the message.
        """
        if not getattr(self, '_prepared', False):
            error_msg = f'The system {self.label!r} must be prepared before it simulates. Call `prepare()` first.'
            raise NotPreparedError(error_msg)
        prepared: dict[str, object] = getattr(self, '_prepared_from', {})
        changed = [name for name, value in self._get_values().items() if not self._is_equal(prepared.get(name), value)]
        if changed:
            error_msg = (
                f'The parameters {", ".join(changed)} of the system {self.label!r} changed since it was prepared. '
                'Call `prepare()` again.'
            )
            raise NotPreparedError(error_msg)

    def _get_end(self) -> float | None:
        """Return the end time of a run, or the end time of the class."""
        return type(self).until if self.until is None else self.until

    def _get_dt(self) -> float | None:
        """Return the time between frames, or the one of the class."""
        return type(self).dt if self.dt is None else self.dt

    def _get_invariants(self) -> Mapping[str, float] | None:
        """Return the invariants, or the invariants of the class."""
        return type(self).invariants if self.invariants is None else self.invariants

    @abstractmethod
    def _prepare(self, context: None = None) -> None:
        """Set `system_`, the `System` of the components.

        `_check` has checked the label and the model parameters before. A subclass starts with
        `super()._prepare(context)`, which sets `observables_` to the observables of the system and `initial_state_` to
        `None`. A subclass whose observables or starting values depend on its model parameters sets them after it.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        self.observables_ = tuple(self.observables or type(self).observables)
        self.initial_state_ = None

    @classmethod
    def get_field(cls) -> str:
        """Return the field path of a system, derived from the package of its module.

        It is the path of the subfield below `skcomplex.systems`, such as `'biology/ecology'` for
        `LotkaVolterraSystem`, which the catalog of `all_systems` reads, or the empty string for a system defined
        elsewhere.

        Returns:
            field:
                The field path, or the empty string.

        Examples:
            >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
            >>> LotkaVolterraSystem.get_field()
            'biology/ecology'
        """
        parts = cls.__module__.split('.')
        if parts[: len(SYSTEMS_PACKAGE)] != list(SYSTEMS_PACKAGE):
            return ''
        return '/'.join(parts[len(SYSTEMS_PACKAGE) : -1])

    def prepare(self, context: None = None) -> Self:
        """Check the system, build its components, and compile them into a problem.

        Args:
            context:
                Nothing: a system prepares on its own components.

        Returns:
            self:
                The prepared system.

        Raises:
            ValidationError:
                A model parameter or a component is invalid, named in the message.
        """
        super().prepare(context)
        if self.system_ is not self:
            settings = {name: getattr(self, name) for name in SETTINGS if getattr(self, name) != AUTO}
            self.system_.set_params(**settings, observables=self.observables_).prepare()
            for name in LEARNED:
                setattr(self, name, getattr(self.system_, name))
        self._prepared_from = self._get_values()
        return self

    def _simulate(
        self,
        until: float | None = None,
        *,
        dt: float | None = None,
        initial_state: Mapping[str, object] | None = None,
        random_state: int | np.random.Generator | None = None,
        observers: Sequence[BaseObserver] = (),
        schedule: Mapping[str, Callable[[float], float | npt.ArrayLike]] | None = None,
        clock: BaseClock | None = None,
        checked: bool = False,
        record_draws: bool = False,
        replay: Trajectory | None = None,
    ) -> Trajectory:
        """Simulate the prepared system with the random state of a run."""
        self._check_prepared()
        prepared = self.system_
        starting = self.initial_state_ if initial_state is None else initial_state
        named = any(isinstance(value, str) for value in (starting or {}).values())
        compiled = None if named else (prepared._problem, prepared.solver_)
        end = self._get_end() if until is None else until
        return run_problem(
            prepared._composite,
            compiled,
            until=0.0 if end is None and prepared.form_ == FormKind.STATIC else end,
            dt=self._get_dt() if dt is None else dt,
            initial_state=starting,
            solver=prepared.solver_ if compiled is None else None,
            backend=prepared._backend,
            observables=self.observables_ if compiled is None else (),
            observers=observers,
            invariants=self._get_invariants(),
            schedule=self.schedule if schedule is None else schedule,
            random_state=random_state,
            checked=checked,
            clock=clock,
            record_draws=record_draws,
            replay=replay,
        )

    def simulate(
        self,
        until: float | None = None,
        *,
        dt: float | None = None,
        initial_state: Mapping[str, object] | None = None,
        observers: Sequence[BaseObserver] = (),
        schedule: Mapping[str, Callable[[float], float | npt.ArrayLike]] | None = None,
        clock: BaseClock | None = None,
        checked: bool = False,
        record_draws: bool = False,
        replay: Trajectory | None = None,
    ) -> Trajectory:
        """Simulate the prepared system until a time and return its trajectory.

        A run reuses the problem compiled by `prepare`, so a prepared system simulates many times with different end
        times and initial states. The random numbers of a run come from the parameter `random_state`, so a seed gives
        the same run every time and `None` a fresh one.

        Args:
            until:
                The end time, or `None` for the parameter `until` of the system. A static system, which only solves
                its objectives and constraints, needs none.

            dt:
                The time between frames, or `None` for the parameter `dt` of the system.

            initial_state:
                Initial values by dotted state name, such as `{'ball.x': 20.0}`, or `None` for the tuned or the declared
                ones. A state of a group of agents takes one value per agent or one shared value, such as
                `{'voters.opinion': [1, 0, 1]}`, and the state that places an agent, such as `walkers.node` on a
                network or `walkers.x` on a lattice, sets where it starts.

            observers:
                The observers that watch the run, such as a Rerun recording.

            schedule:
                The functions of time that drive parameters, by dotted name, or `None` for the tuned ones.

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
                The system was not prepared, or a parameter changed since it was prepared.

        Examples:
            >>> from skcomplex.core.systems import System
            >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
            >>> system = System(systems=[LotkaVolterraSystem(label='meadow')]).prepare()
            >>> short, long = system.simulate(until=5.0), system.simulate(until=10.0)
            >>> float(short.times[-1]), float(long.times[-1])
            (5.0, 10.0)
        """
        return self._simulate(
            until,
            dt=dt,
            initial_state=initial_state,
            random_state=self.random_state,
            observers=observers,
            schedule=schedule,
            clock=clock,
            checked=checked,
            record_draws=record_draws,
            replay=replay,
        )
