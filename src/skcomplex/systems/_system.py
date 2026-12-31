"""Define the system of components, the estimator of the library."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np

from ..components.base import BaseComponent
from ..components.elements import BaseElement
from ..components.interactions import BaseInteraction
from ..components.interactions._interaction import GenericInteraction
from ..components.laws.terms import BaseTerm
from ..components.spaces import BaseNeighborhood, BaseSpace, CellSpace
from ..engine.backends import BaseBackend, NumpyBackend
from ..engine.problems import BaseProblem, CompositeSystem, Entry, Layout, Problem
from ..engine.problems._neighborhood_kernel import NeighborhoodKernel
from ..engine.problems._reduction_kernel import ReductionKernel
from ..engine.problems._rule_kernel import RuleKernel
from ..engine.runtime._utils import compile_problem
from ..engine.solvers import BaseSolver
from ..enums import FormKind
from ..errors import ValidationError
from ..types import Observable
from ._base import AUTO, BACKENDS, BaseSystem

RUNNERS = ('space', 'solver', 'backend')
SLOT = re.compile(r'(?<![\w.])(?P<base>\w+?)__(?P<slot>members|member|others?\d*|edge|hyperedge|source)(?!\w)')
SLOT_INDICES = {'member': 'i', 'other': 'j', 'edge': 'ij', 'hyperedge': 'h', 'source': 'source'}


class System(BaseSystem):
    """A system of elements, interactions, nested systems, and a space.

    It holds the components of a model and runs them, such as a falling ball made of the element
    `Element('ball', states={'x': 10.0})` and an interaction whose law says how its height changes. `prepare`
    checks every component, turns the laws of the interactions into one problem, chooses the solver and the backend, and
    takes the history of its data, and `simulate(horizon)` solves the problem through the frame times of the horizon and
    returns the trajectory. The arguments of the components are reached by nested
    names, `<label>__<name>`, as the steps of a scikit-learn `Pipeline` are, so `set_params(gravity__g=1.62)` sets `g`
    of the component labelled `gravity`. A solver or backend left as `'auto'` follows from the problem. It models an
    ecosystem of populations, a network of reactions, a circuit, or a market, and a system nests in another one as a
    component.

    Read more in the user guide, under Systems.

    Attributes:
        states_:
            The names of the values the laws change, with the derivatives and past values they need.

        constants_:
            The names of the values no law changes.

        equations_:
            One readable equation per state, summed over the laws and reduced to first order.

        form_:
            The kind of problem the laws make, such as ordinary differential equations.

        solver_:
            The solver that every run copies.

        backend_:
            The backend that evaluates the compiled functions.

    See Also:
        BaseSystem: The base of system classes, which build a system from the constants of their model.

    Examples:
        >>> from skcomplex.systems import Element
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> growth = Interaction('growth', constants={'r': 1.0, 'K': 100.0}, laws=lambda s: [DynamicLaw(
        ...     target=(x := s.get_value('population.x')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))])
        >>> meadow = System('meadow', components=[Element('population', states={'x': 10.0}), growth])
        >>> system = System(components=[meadow]).set_params(meadow__growth__r=1.5)
        >>> system.get_params()['meadow__growth__r'], float(system.prepare().simulate(horizon=5.0).times[-1])
        (1.5, 5.0)
    """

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
        """Store the label, the components, and the space, solver, and backend.

        Args:
            label:
                The label of the system, which names it when it is nested in another one.

            states:
                The states of the system itself by name with their start values, or `None` for none.

            constants:
                The constants of the system itself by name, or `None` for none.

            laws:
                The function of the system view that returns the laws of the system itself, or `None`.

            components:
                The components: elements, interactions, and nested systems, each with a label of its own. A nested
                system keeps the time its own laws imply, so a nested system of updates steps once per unit of time
                beside a nested system of rates.

            space:
                The space the components live on, or `None` for none.


            random_state:
                The seed or the generator of the random numbers of every run, or `None` for fresh entropy. A seed
                starts the stream of a run spawned from `np.random.SeedSequence(random_state)`, and a generator is used
                as it is. What a nested system class draws when it is built comes from its own `random_state`.

            observables:
                The observables compiled with the problem and recorded at every frame, such as the total of two
                populations.

            invariants:
                The tolerance of each observable that must stay constant, or `None` for none.

            bindings:
                The system variable and the role, `'start'`, `'drive'`, or `'compare'`, of data variables, by the name
                of the data variable, such as `{'temperature': ('forcing.F', 'drive')}`, or `None` to bind every data
                variable to the system variable of its name.

            learning:
                What `prepare` learns from the history of its data: `None` for nothing, `'run'` to run the system over
                the history, or `'nudging'` to also pull every compared state toward its data.

            learning_params:
                The settings of the learning option, such as `{'strength': 2.0}` for nudging, or `None` for its
                defaults.

            solver:
                The solver of the problem: `'auto'` for the default solver of the problem, the name of a solver, such
                as `'gillespie'` or `'scipy_ode'`, or a solver.

            solver_params:
                The arguments of the solver a name gives, such as `{'method': 'LSODA'}`, or `None` for its defaults.

            backend:
                The backend that evaluates the compiled functions: `'auto'` for the default one, the name of a backend,
                `'numpy'`, `'numba'` or `'jax'`, or a backend.

            backend_params:
                The arguments of the backend a name gives, or `None` for its defaults.
        """
        super().__init__(
            label,
            states=states,
            constants=constants,
            laws=laws,
            components=components,
            space=space,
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

    def _get_components(self) -> list[BaseComponent]:
        """Return the components, addressed by label."""
        return list(self.components or ())

    def _get_elements(self) -> list[BaseElement]:
        """Return the components that are elements."""
        return [component for component in self._get_components() if isinstance(component, BaseElement)]

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the components that are interactions."""
        return [component for component in self._get_components() if isinstance(component, BaseInteraction)]

    def _get_systems(self) -> list[BaseComponent]:
        """Return the components that are nested systems."""
        return [
            component
            for component in self._get_components()
            if not isinstance(component, BaseElement | BaseInteraction)
        ]

    def _get_composite(self) -> CompositeSystem:
        """Return the composite that the engine compiles.

        A nested system of this kind is replaced by its own composite, which keeps its solver, and any other nested
        system is kept as it is. An interaction on cells whose laws name no group runs among the one group on the
        sites of the system.
        """
        components = self._get_components()
        compiled = [
            item
            for component in components
            if isinstance(component, BaseElement | BaseInteraction)
            for item in component._get_compiled_components()
        ]
        groups = [
            component.label
            for component in compiled
            if isinstance(component, BaseElement)
            and getattr(component, 'on', None) is None
            and (component.space if component.space is not None else self.space) is not None
            and not isinstance(component.space, CellSpace)
        ]
        compiled = [
            component._get_grouped(groups) if isinstance(component, GenericInteraction) else component
            for component in compiled
        ]
        labels = frozenset(component.label for component in compiled if isinstance(component, BaseInteraction))
        for component in compiled:
            if isinstance(component, BaseInteraction) and component._sibling_labels != labels - {component.label}:
                component._sibling_labels = labels - {component.label}
        systems = [
            component._get_composite() if isinstance(component, BaseSystem) else component
            for component in components
            if not isinstance(component, BaseElement | BaseInteraction)
        ]
        return CompositeSystem(
            self.label,
            elements=[component for component in compiled if isinstance(component, BaseElement)],
            interactions=[component for component in compiled if isinstance(component, BaseInteraction)],
            systems=systems,
            space=self.space,
            solver=self._get_chosen_solver(),
        )

    def _get_target(self, name: str) -> BaseComponent:
        """Return the setting or the component that a nested name starts with.

        Args:
            name:
                The first segment of a nested name: `space`, `solver`, `backend`, or the label of a component.

        Returns:
            target:
                The setting or the component.

        Raises:
            ValidationError:
                No setting and no component has the name, with the labels of the components in the message.
        """
        target = self.get_params(deep=False).get(name) if name in RUNNERS else None
        target = target or next((component for component in self._get_components() if component.label == name), None)
        if not isinstance(target, BaseComponent | BaseSolver | BaseBackend):
            labels = ', '.join(repr(component.label) for component in self._get_components()) or 'none'
            error_msg = f'The system {self.label!r} has no component labelled {name!r}. Its components are {labels}.'
            raise ValidationError(error_msg)
        return target

    @staticmethod
    def _get_backend_of(problem: BaseProblem) -> BaseBackend:
        """Return the backend whose name the compiled problem records, NumPy by default."""
        name = problem.backend if isinstance(problem, Problem) else 'numpy'
        return BACKENDS.get(name, NumpyBackend)()

    @staticmethod
    def _get_readable(expression: object, names: Mapping[str, str]) -> str:
        """Return an expression as text, with every symbol named by its dotted path.

        The values a law reads of other members are named too, such as `oscillators.theta[j]`.
        """
        text = str(expression)
        names = {**names, **System._get_readable_slots(text, names)}
        for symbol in sorted(names, key=len, reverse=True):
            text = re.sub(rf'(?<![\w.]){re.escape(symbol)}(?![\w])', names[symbol], text)
        return text

    @staticmethod
    def _get_readable_slots(text: str, readable: Mapping[str, str]) -> dict[str, str]:
        """Return the names of the values that laws read of other members.

        They are keyed by their internal symbols. A law of a member reads another member as `other`, such as
        `oscillators.theta[j]` for `theta_oscillators__other`, and the other members of a hyperedge as `[j0]`, `[j1]`,
        and so on. A law of an edge or a hyperedge reads the member it changes as `[i]` and the edge or the hyperedge
        itself as `[ij]` or `[h]`, and a reduction over all the members of a hyperedge reads the group, such as
        `nodes.x`.
        """
        slots = {}
        for found in SLOT.finditer(text):
            name = readable.get(found['base'])
            if name is None:
                continue
            slot = found['slot']
            index = SLOT_INDICES.get(slot) or f'j{slot.removeprefix("others").removeprefix("other")}'
            base = name.split('[', 1)[0]
            if slot == 'members':
                slots[found[0]] = base
            elif '[i' in name:
                slots[found[0]] = name.replace('[i', f'[{index}', 1)
            else:
                slots[found[0]] = f'{base}[{index}]'
        return slots

    def _get_readable_reduction(self, reduction: ReductionKernel, readable: Mapping[str, str]) -> str:
        """Return a reduction over the members of a group as text, such as `mean(crowd.x)`."""
        argument = self._get_readable(reduction.argument, readable).replace('[i]', '')
        weighted = '' if reduction.weights is None else ', weighted'
        condition = (
            '' if reduction.condition is None else f', where={self._get_readable(reduction.condition, readable)}'
        )
        return f'{reduction.kind}({argument}{condition}{weighted})'

    def _get_readable_neighbours(self, kernel: NeighborhoodKernel, readable: Mapping[str, str]) -> str:
        """Return a reduction over neighbours as text, such as `neighbors(x[j] - x[i])`.

        `[i]` marks the member that reads the reduction and `[j]` a neighbour.
        """
        indices = {'reader': '[i]', 'other': '[j]', 'edge': '[ij]'}
        names = dict(readable)
        for symbol, read in kernel.reads.items():
            entry = read.read.entry
            if entry is not None:
                names[str(symbol)] = f'{Layout.get_display_name(entry.name)}{indices.get(read.side, "")}'
        argument = self._get_readable(kernel.argument, names)
        weight = '' if str(kernel.weight) == '1' else f', weights={self._get_readable(kernel.weight, names)}'
        return f"neighbors({argument}{weight}, kind='{kernel.kind}')"

    @staticmethod
    def _get_readable_rules(problem: BaseProblem, entries: Sequence[Entry]) -> dict[str, str]:
        """Return the local rules of a problem as text, by the states they set.

        A rule reads the ordered values of the neighbours of a cell, such as `life(neighbors(cells.alive,
        kind='each'))`, and the rules of one state run one after the other.
        """
        names = {entry.name: entry.generic_names for entry in entries}
        display = Layout.get_display_name
        rules: dict[str, list[str]] = {}
        for step in problem.lattice if isinstance(problem, Problem) else ():
            if not isinstance(step, RuleKernel):
                continue
            reads = ', '.join(f"neighbors({display(state.name)}, kind='each')" for state in step.reads)
            for state in step.targets:
                for name in names.get(state.name, ()):
                    rules.setdefault(display(name), []).append(f'{step.name}({reads})')
        return {name: ', then '.join(items) for name, items in rules.items()}

    def _set_learned(self, problem: BaseProblem) -> None:
        """Set the names, the readable equations, and the form of a compiled problem."""
        state_entries = list(problem.states.entries)
        constant_entries = list(problem.constants.entries)
        display = Layout.get_display_name
        agents = [display(f'{group.path}.{name}') for group in problem.agents for name in group.states]
        names = [display(name) for entry in state_entries for name in entry.generic_names]
        self.states_ = tuple(dict.fromkeys([*names, *agents]))
        self.constants_ = tuple(display(name) for entry in constant_entries for name in entry.generic_names)
        symbols: Mapping[str, object] = problem.symbols
        readable = {
            str(item): display(name)
            for entry in [*state_entries, *constant_entries]
            if entry.name in symbols
            for item, name in zip(
                Problem.get_real_components_of(symbols[entry.name]),
                entry.generic_names,
                strict=False,
            )
        }
        form = str(problem.form)
        self.equations_ = {}
        if isinstance(problem, Problem):
            for delay in problem.delays:
                state = self._get_readable(delay.state, readable)
                readable[str(delay.symbol)] = f'{state}(t - {self._get_readable(delay.delay, readable)})'
            for reduction in problem.reductions:
                readable[str(reduction.symbol)] = self._get_readable_reduction(reduction, readable)
            for kernel in problem.neighbourhoods:
                readable[str(kernel.symbol)] = self._get_readable_neighbours(kernel, readable)
            self.equations_ = {
                display(name): self._get_readable(value, readable) for name, value in problem.equations.items()
            }
            if problem.form == FormKind.ODE and problem.algebraic is not None:
                form = 'differential-algebraic equations'
            if problem.events:
                form = f'{form} with events'
        self.equations_.update(self._get_readable_rules(problem, state_entries))
        self.form_ = form

    def _build_system(self) -> System:
        """Return the system itself, since it holds its components."""
        return self

    def _compile_system(self) -> None:
        """Check the components, compile the problem, and choose the solver and backend."""
        self.observables_ = tuple(self.observables)
        self.initial_state_ = None
        self._composite = self._get_composite()
        self._backend = self._get_chosen_backend()
        self._problem, self.solver_, self._tags = compile_problem(
            self._composite,
            backend=self._backend,
            observables=self.observables_,
        )
        self.backend_ = self._backend or self._get_backend_of(self._problem)
        self._set_learned(self._problem)
        self._set_participants()
        self.system_ = self
        self._prepared_from = self._get_snapshot()

    def _set_participants(self) -> None:
        """Set `participants_` of every interaction of the system and its nested systems."""
        for component in self._get_components():
            if isinstance(component, BaseInteraction):
                component.participants_ = component._get_named_components()
            elif isinstance(component, System):
                component._set_participants()

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the params of the system and of its components by nested names.

        Args:
            deep:
                Whether to add the params of the space, the solver, the backend, and every component, each under
                `<name>__<param>`.

        Returns:
            params:
                The params by name.

        Examples:
            >>> from skcomplex.systems import Element
            >>> from skcomplex.systems import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> growth = Interaction('growth', constants={'r': 1.0, 'K': 100.0}, laws=lambda s: [DynamicLaw(
            ...     target=(x := s.get_value('population.x')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))])
            >>> meadow = System('meadow', components=[Element('population', constants={'x': 10.0}), growth])
            >>> System(components=[meadow]).get_params()['meadow__population__x']
            10.0
        """
        params = super().get_params(deep=False)
        if not deep:
            return params
        for name in RUNNERS:
            value = params[name]
            if isinstance(value, BaseComponent | BaseSolver | BaseBackend):
                params.update({f'{name}__{key}': item for key, item in value.get_params(deep=True).items()})
        for component in self._get_components():
            params.update({f'{component.label}__{key}': item for key, item in component.get_params(deep=True).items()})
        return params

    def set_params(self, **params: object) -> System:
        """Set params of the system and of its components by nested names.

        Args:
            **params:
                The new values, by the name of a param of the system, or by `<name>__<param>` for a setting
                or a component.

        Returns:
            self:
                The system.

        Raises:
            ValidationError:
                A name matches no param, no setting, and no component, named in the message.

        Examples:
            >>> from skcomplex.systems import Element
            >>> from skcomplex.systems import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> growth = Interaction('growth', constants={'r': 1.0, 'K': 100.0}, laws=lambda s: [DynamicLaw(
            ...     target=(x := s.get_value('population.x')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))])
            >>> meadow = System('meadow', components=[Element('population', constants={'x': 10.0}), growth])
            >>> system = System(components=[meadow]).set_params(meadow__growth__K=50.0)
            >>> system.get_params()['meadow__growth__K']
            50.0
        """
        own = super().get_params(deep=False)
        nested: dict[str, dict[str, object]] = {}
        for key, value in params.items():
            head, separator, rest = key.partition('__')
            if separator:
                nested.setdefault(head, {})[rest] = value
                continue
            if key not in own:
                error_msg = f'The system {self.label!r} has no param {key!r}. Its params are {", ".join(own)}.'
                raise ValidationError(error_msg)
            setattr(self, key, value)
        for head, values in nested.items():
            target = self._get_target(head)
            accepted = target.get_params(deep=True)
            for name in values:
                first = name.partition('__')[0]
                if first not in accepted and name not in accepted:
                    error_msg = (
                        f'The component {head!r} of the system {self.label!r} has no param {first!r}. '
                        f'Its params are {", ".join(target.get_params(deep=False))}.'
                    )
                    raise ValidationError(error_msg)
            target.set_params(**values)
        return self
