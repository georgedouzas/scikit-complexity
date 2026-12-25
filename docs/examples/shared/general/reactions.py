"""Define the reactions and reaction networks that several fields share.

A reaction moves units between states, and a reaction network builds one element per species and one reaction per row of
its table.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, SupportsFloat

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.general.elements import NonnegativeElement
from skcomplex import Tags
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.enums import ScheduleKind
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

type Stoichiometry = Mapping[tuple[Role, str] | str, float | Callable[..., object]]
type ReactionTable = Mapping[str, tuple[Mapping[str, float], Mapping[str, float], float]]


MODES = ('rate', 'jump', 'langevin')
AGENT_MODES = ('rate', 'jump')
ENTRY_SIZE = 2
SCHEDULES = (
    ScheduleKind.SYNCHRONOUS.value,
    ScheduleKind.SEQUENTIAL.value,
    ScheduleKind.RANDOM_SEQUENTIAL.value,
    ScheduleKind.MEMBER.value,
)


class ReactionInteraction(Interaction):
    """An interaction that moves units from its reactants to its products.

    A reactant, a product, or a modifier is a pair of the path of an element and the name of its state, mapped to its
    stoichiometric coefficient, the number of units the reaction takes or gives. So `S + I -> 2 I` has the reactants
    `{('S', 'n'): 1, ('I', 'n'): 1}` and the products `{('I', 'n'): 2}`. A coefficient is a positive number or a
    function of the namespace. A species may also be the name of a state of `target` alone, such as `{'u': 1, 'v': 2}`,
    and a target that is a group or a field reacts in every member. A subclass may bind its species under roles of its
    own, such as `susceptible` and `infected`, and return its entries from `_get_reactants`, `_get_products`, and
    `_get_modifiers`.

    The propensity is the rate constant `k` times the product of the reactant and modifier amounts, each raised to its
    coefficient, or the expression that `propensity` returns. Fields name this product their own way: mass action in
    chemistry, homogeneous mixing in epidemiology, the encounter term of Lotka and Volterra in ecology. The `mode` says
    how the reaction runs:

    - `'rate'`: a rate equation.
    - `'jump'`: a random event at the propensity that moves the units of the coefficients.
    - `'langevin'`: the chemical Langevin equation, the rate equation with a noise of amplitude the square root of the
      propensity.

    With a `schedule` it sets one rule that walks the members of an agent group in that order, and every member reacts
    on its own states at every step.

    Unlike `Interaction`, which takes laws written by hand, it builds the changes from a stoichiometric vector and the
    propensity from mass action, and the same reaction runs as a rate, a jump, or a Langevin equation. Choose it when a
    model is written as reactions between species.

    It appears in many fields. Molecules react in a cell, people pass from susceptible to infected in an epidemic,
    predators eat prey, and enzymes bind their substrates.

    Args:
        label:
            The label of the reaction, unique among the components of its system.

        target:
            The path of the element, group, or field whose states the species named by a state alone are, or `None`.

        reactants:
            The coefficients of the reactants, or `None` for a source.

        products:
            The coefficients of the products, or `None` for a sink.

        k:
            The rate constant.

        propensity:
            A function of the namespace of the reaction that returns the propensity, or `None` for the product
            propensity. The namespace holds the tuples `reactants`, `products`, and `modifiers` of the namespaces of the
            elements their pairs bind, in the order of their entries, `target`, the namespace of the target or of one of
            its members, and the symbol `k`. With a schedule, a function `propensity(agent, system)` that returns a
            number.

        modifiers:
            The coefficients of the modifiers, whose states the propensity reads but the reaction does not change, or
            `None`.

        params:
            The model parameters the functions of the reaction read, by name, such as `{'epsilon': 0.5}`, or `None`.
            The propensity and the coefficients read them as `s.<name>`, a function of an agent as
            `system.get_parameter(name)`, and a system lists them as `<label>__<name>`.

        per_member:
            The role whose members an entry of `params` holds one value for, by the name of the entry, such as
            `{'k': 'target'}`, or `None` for entries of one value. The propensity reads the value of its own member as
            `s.<name>`, a function of an agent as `system.get_parameter(name, agent)`.

        mode:
            The form of the laws, `'rate'`, `'jump'`, or `'langevin'`.

        phase:
            The phase of the step the rule of a schedule runs in, or `''` for the default phase.

        schedule:
            The order in which a rule walks the members, `'synchronous'` for every member at once, `'sequential'` or
            `'random-sequential'` for one member after the other, or `'member'` for every member in its own activation,
            or `None` for the laws of the states.

    Raises:
        ValidationError:
            The mode or the schedule is unknown, the reaction has neither reactants nor products, an entry is neither a
            pair of a path and a state name nor a state name of a given target, a coefficient is neither a positive
            number nor a function, or a reaction with a schedule has no target, has an entry that is a pair, or has
            the mode `'langevin'`.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (RateLaw, NoiseLaw, JumpLaw, UpdateLaw)

    def _get_tags(self) -> Tags:
        """Return the tags of the rule of a schedule, or of the laws without one.

        The laws without a schedule are rate, jump, or Langevin laws.
        """
        if self._get_argument('schedule') is not None:
            return self._get_variant_tags((UpdateLaw,), stochastic=self._get_mode() == 'jump')
        modes: dict[object, tuple[type[BaseTerm], ...]] = {'jump': (JumpLaw,), 'langevin': (RateLaw, NoiseLaw)}
        return self._get_variant_tags(modes.get(self._get_mode(), (RateLaw,)))

    def __init__(
        self,
        label: str,
        *,
        target: Role | None = None,
        reactants: Stoichiometry | None = None,
        products: Stoichiometry | None = None,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        propensity: Callable[..., object] | None = None,
        modifiers: Stoichiometry | None = None,
        params: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
        mode: str = 'rate',
        phase: str = '',
        schedule: str | None = None,
    ) -> None:
        super().__init__(label, params=params, per_member=per_member)
        self.target = target
        self.reactants = reactants
        self.products = products
        self.k = k
        self.propensity = propensity
        self.modifiers = modifiers
        self.mode = mode
        self.phase = phase
        self.schedule = schedule

    def _get_reactants(self) -> Stoichiometry | None:
        """Return the coefficients of the reactants.

        A subclass with roles of its own names returns them.
        """
        return self.reactants

    def _get_products(self) -> Stoichiometry | None:
        """Return the coefficients of the products.

        A subclass with roles of its own names returns them.
        """
        return self.products

    def _get_modifiers(self) -> Stoichiometry | None:
        """Return the coefficients of the modifiers.

        A subclass with roles of its own names returns them.
        """
        return self.modifiers

    def _get_mode(self) -> str:
        """Return the form of the laws.

        A subclass that sets it by another argument returns it.
        """
        return self.mode

    def _get_bound(self, namespace: SimpleNamespace) -> dict[str, SimpleNamespace]:
        """Return the namespace of every path the plain roles of the reaction bind."""
        params = self._get_law_params()
        bound = vars(namespace)
        paths = {}
        for name in self._get_roles(single=True):
            path = params[name]
            if isinstance(path, str) and name in bound:
                paths[path] = bound[name]
        return paths

    def _get_terms(
        self,
        entries: Stoichiometry | None,
        namespace: SimpleNamespace,
        name: str,
    ) -> list[tuple[Expression, Expression | float]]:
        """Return the state symbol and the coefficient of every entry of a kind of species.

        A state name alone is a state of the target. A pair reads the namespace of the plain role that binds its path,
        or else the namespace of its variadic role `name`, in the order of the pairs. A coefficient that is a function
        is its expression at the namespace.
        """
        entries = entries or {}
        pairs = [entry for entry in entries if not isinstance(entry, str)]
        sources: dict[object, SimpleNamespace] = {}
        if pairs and name in self.get_declarations():
            sources = dict(zip(pairs, getattr(namespace, name), strict=True))
        elif pairs:
            bound = self._get_bound(namespace)
            sources = {pair: bound[pair[0]] for pair in pairs}
        return [
            (
                getattr(
                    self._get_member(namespace, 'target') if isinstance(entry, str) else sources[entry],
                    self._get_state(entry),
                ),
                SR(coefficient(namespace)) if callable(coefficient) else coefficient,
            )
            for entry, coefficient in entries.items()
        ]

    def _get_state(self, entry: tuple[str, str] | str) -> str:
        """Return the name of the state of an entry.

        The entry is a state name alone or the second item of a pair.
        """
        return entry if isinstance(entry, str) else entry[1]

    def _get_changes(self, namespace: SimpleNamespace) -> dict[Expression, float]:
        """Return the net change of every state the reaction changes.

        It is the products minus the reactants.
        """
        changes: dict[Expression, float] = {}
        for sign, entries, name in (
            (-1, self._get_reactants(), 'reactants'),
            (1, self._get_products(), 'products'),
        ):
            for state, coefficient in self._get_terms(entries, namespace, name):
                changes[state] = changes.get(state, 0) + sign * coefficient
        return {state: change for state, change in changes.items() if change}

    def _get_product_propensity(self, namespace: SimpleNamespace, constant: Expression) -> Expression:
        """Return the product propensity of a rate constant.

        It is the rate constant times the product of the reactant and modifier amounts, each raised to its coefficient.
        """
        propensity = SR(constant)
        for entries, name in ((self._get_reactants(), 'reactants'), (self._get_modifiers(), 'modifiers')):
            for state, coefficient in self._get_terms(entries, namespace, name):
                propensity *= state**coefficient
        return propensity

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the propensity of the reaction.

        It is given by the user's function or by the product propensity at the rate constant `k`.
        """
        if self.propensity is not None:
            return SR(self.propensity(namespace))
        return self._get_product_propensity(namespace, self._get_parameter_symbol('k', namespace))

    def _get_langevin_laws(self, propensity: Expression, changes: dict[Expression, float]) -> list[BaseTerm]:
        """Return the drift of the reaction and the noise of its Wiener process.

        The noise of its one Wiener process acts on every state it changes.
        """
        amplitude = sqrt(where(propensity > 0, propensity, 0))
        rates: list[BaseTerm] = [
            DynamicLaw(target=state, rate=change * propensity) for state, change in changes.items()
        ]
        noises: list[BaseTerm] = [
            DynamicLaw(target=state, noise=change * amplitude, noise_params={'process': self.label})
            for state, change in changes.items()
        ]
        return rates + noises

    def _is_entry(self, entry: object) -> bool:
        """Check whether an entry is a pair of a path and a state name, or a state name.

        The state name is that of a given target.
        """
        if isinstance(entry, str):
            return self.target is not None and entry.isidentifier()
        return (
            isinstance(entry, tuple)
            and len(entry) == ENTRY_SIZE
            and all(isinstance(item, str) for item in entry)
            and entry[1].isidentifier()
        )

    def _is_coefficient(self, coefficient: object) -> bool:
        """Check whether a coefficient is a positive number or a function."""
        return callable(coefficient) or (isinstance(coefficient, int | float) and coefficient > 0)

    def _check_entries(self, name: str, entries: Stoichiometry | None) -> None:
        """Raise an error for entries that are not pairs or target states, or coefficients.

        The states are state names of the target.
        """
        if entries is None:
            return
        valid = isinstance(entries, Mapping) and all(
            self._is_entry(entry) and self._is_coefficient(coefficient) for entry, coefficient in entries.items()
        )
        if not valid:
            error_msg = (
                f'The {name} of reaction {self.label!r} are {entries!r}. Map pairs of a path and a state name, or '
                'state names of the target, to positive numbers or functions, such as {("S", "n"): 1} or {"n": 1}.'
            )
            raise ValidationError(error_msg)

    def _check_schedule(self) -> None:
        """Raise an error for an unknown schedule, or a bad reaction with one.

        A bad reaction with a schedule has no target, has pairs, or is of Langevin mode.
        """
        if self.schedule is None:
            return
        self._check_variant('schedule', self.schedule, SCHEDULES)
        if self.target is None:
            error_msg = (
                f'Reaction {self.label!r} has the schedule {self.schedule!r} but no target. Give the agent group as '
                '`target`.'
            )
            raise ValidationError(error_msg)
        mode = self._get_mode()
        if mode not in AGENT_MODES:
            error_msg = (
                f'Reaction {self.label!r} has the schedule {self.schedule!r} and the mode {mode!r}. Use '
                f'{" or ".join(AGENT_MODES)}.'
            )
            raise ValidationError(error_msg)
        entries = [*(self._get_reactants() or {}), *(self._get_products() or {}), *(self._get_modifiers() or {})]
        if not all(isinstance(entry, str) for entry in entries):
            error_msg = (
                f'Reaction {self.label!r} has a schedule, so its species are states of every member. Name them by '
                'state names alone, such as {"n": 1}.'
            )
            raise ValidationError(error_msg)

    def _check_jump(self) -> None:
        """Raise an error for an unknown mode or schedule, no entries, or bad entries.

        Raises:
            ValidationError:
                The mode or the schedule is unknown, the reaction has neither reactants nor products, an entry is
                neither a pair of a path and a state name nor a state name of a given target, a coefficient is neither a
                positive number nor a function, or a reaction with a schedule has no target, has an entry that is a
                pair, or has the mode `'langevin'`.
        """
        mode = self._get_mode()
        if mode not in MODES:
            error_msg = f'Reaction {self.label!r} has the mode {mode!r}. Use one of {", ".join(MODES)}.'
            raise ValidationError(error_msg)
        reactants, products = self._get_reactants(), self._get_products()
        if not reactants and not products:
            error_msg = f'Reaction {self.label!r} has neither reactants nor products. Give at least one of them.'
            raise ValidationError(error_msg)
        for name, entries in (('reactants', reactants), ('products', products), ('modifiers', self._get_modifiers())):
            self._check_entries(name, entries)
        self._check_schedule()

    def _get_number(self, value: object, agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return a number, or the value of a function of an agent and the system.

        The value is returned as a number.
        """
        found = value(agent, system) if callable(value) else value
        if not isinstance(found, SupportsFloat):
            error_msg = f'A function of reaction {self.label!r} returns {found!r} for an agent. Return a number.'
            raise ValidationError(error_msg)
        return float(found)

    def _get_agent_changes(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> dict[str, float]:
        """Return the net change of every state of an agent the reaction changes.

        It is the products minus the reactants.
        """
        changes: dict[str, float] = {}
        for sign, entries in ((-1, self._get_reactants()), (1, self._get_products())):
            for entry, coefficient in (entries or {}).items():
                state = self._get_state(entry)
                changes[state] = changes.get(state, 0.0) + sign * self._get_number(coefficient, agent, system)
        return changes

    def _get_agent_propensity(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the propensity of an agent.

        It is given by the user's function or by the product propensity at the rate constant `k`.
        """
        if self.propensity is not None:
            return self._get_number(self.propensity, agent, system)
        propensity = self._get_parameter_value('k', system)
        for entries in (self._get_reactants(), self._get_modifiers()):
            for entry, coefficient in (entries or {}).items():
                value = float(getattr(agent, self._get_state(entry)))
                propensity *= value ** self._get_number(coefficient, agent, system)
        return propensity

    def _get_agent_scale(self, propensity: float, system: SystemViewProtocol) -> float:
        """Return the multiple of its changes an agent adds in a step.

        It is its propensity or whether an event fires.
        """
        if self._get_mode() == 'rate':
            return propensity
        return float(system.random_state.random() < 1.0 - math.exp(-max(propensity, 0.0)))

    def _get_agent_step(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> dict[str, float]:
        """Return the change of every state of an agent in the step.

        It is its changes times its propensity or its event.
        """
        changes, propensity = self._get_agent_changes(agent, system), self._get_agent_propensity(agent, system)
        scale = self._get_agent_scale(propensity, system)
        return {state: change * scale for state, change in changes.items()}

    def _apply_agent_step(self, agent: AgentViewProtocol, changes: dict[str, float]) -> None:
        """Add their changes to the states of an agent."""
        for state, change in changes.items():
            setattr(agent, state, float(getattr(agent, state)) + change)

    def _react_member(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """React in one agent on its own states, in its own activation."""
        if agent.alive:
            self._apply_agent_step(agent, self._get_agent_step(agent, system))

    def _react(self, system: SystemViewProtocol) -> None:
        """React in every agent of the target on its own states, by the schedule.

        Without a schedule every agent reacts at once.

        Args:
            system:
                The system view of the interaction.
        """
        self._update_agents(system, self.schedule or 'synchronous', self._get_agent_step, self._apply_agent_step)

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The mode or the schedule is unknown, the reaction has neither reactants nor products, or an entry or a
                coefficient is not valid.
        """
        super()._check()
        self._check_jump()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set its laws or its agent rule for a binding.

        Args:
            context:
                The namespace of the target, the reactants, the products, and the modifiers.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = self._get_reaction_laws(context)

    def _get_reaction_laws(self, namespace: SimpleNamespace) -> list[BaseTerm]:
        """Return the laws of the reaction in its mode, or the rule of its schedule.

        The rule of a schedule changes one member, or every member of the target in the order of the schedule.
        """
        if self.schedule == 'member':
            return [
                DynamicLaw(target=self._get_member(namespace, 'target'), update=self._react_member, label=self.phase),
            ]
        if self.schedule is not None:
            return [DynamicLaw(target=namespace, update=self._react, label=self.phase)]
        propensity = self._get_rate(namespace)
        changes = self._get_changes(namespace)
        mode = self._get_mode()
        if mode == 'jump':
            return [DynamicLaw(jumps={'jump': {'frequency': propensity, 'change': changes}})]
        if mode == 'langevin':
            return self._get_langevin_laws(propensity, changes)
        return [DynamicLaw(target=state, rate=change * propensity) for state, change in changes.items()]


class ReactionNetworkSystem(BaseSystem):
    """A system of amounts and the reactions between them, written as a table.

    Every species is a `NonnegativeElement` named after it, whose state `x` holds its amount. Every reaction is a
    `ReactionInteraction` with a coefficient for each reactant and product and a rate constant `k`. Its propensity is
    `k` times the product of the reactant amounts, each raised to its coefficient. So `S + I -> 2 I` at the rate
    constant `beta` has the reactants `{'S': 1, 'I': 1}`, the products `{'I': 2}`, and the propensity `beta S I`. A
    species that is both a reactant and a product with one coefficient, such as a catalyst, enters the propensity and
    does not change.

    In the mode `'rate'` the reactions are rate equations, in the mode `'jump'` the random events of a Markov chain in
    continuous time, run by the algorithm of Gillespie, and in the mode `'langevin'` the chemical Langevin equations. A
    subclass takes the parameters of its model under its own names and gives its species, reactions, and mode from the
    hooks `_get_species`, `_get_reactions`, and `_get_mode`, or its reactions as interactions from `_get_interactions`.

    Unlike `System`, which takes any components, it builds `NonnegativeElement` and `ReactionInteraction`
    components from a table of reactions. Choose it when a model is a list of reactions with rate constants.

    It appears in many fields. Epidemics of susceptible, infected, and recovered people, enzyme kinetics of Michaelis
    and Menten, and predator and prey cycles of Lotka and Volterra are reaction networks.

    Attributes:
        system_:
            The `System` of the species and the reactions built from the parameters at the last `prepare`.
    """

    def __init__(
        self,
        *,
        species: Mapping[str, float] | None = None,
        reactions: ReactionTable | None = None,
        mode: str = 'rate',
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
        """Store the species, the reactions, the mode, the label, and the settings.

        Args:
            species:
                The initial amount of every species, by name, or `None` for no species.

            reactions:
                The reactants, the products, and the rate constant of every reaction, by label, the reactants and the
                products as coefficients by species name, empty for a source or a sink, or `None` for no reactions.

            mode:
                The form of the laws of the reactions, `'rate'`, `'jump'`, or `'langevin'`.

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
                The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name
                of a backend, such as `'numba'`, or a backend.

            backend_params:
                The arguments of the backend a name gives, or `None` for its defaults.
        """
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
        self.species = species
        self.reactions = reactions
        self.mode = mode

    def _get_species(self) -> Mapping[str, float]:
        """Return the initial amount of every species by name.

        A subclass with parameters of its own returns it.
        """
        return self.species or {}

    def _get_reactions(self) -> ReactionTable:
        """Return the reactants, the products, and the rate constant of every reaction.

        A subclass returns them.
        """
        return self.reactions or {}

    def _get_mode(self) -> str:
        """Return the form of the laws of the reactions.

        A subclass that sets it by another parameter returns it.
        """
        return self.mode

    def _get_interactions(self) -> Sequence[ReactionInteraction]:
        """Return a reaction for every row of the reactions.

        The reactions act between the states `x` of the species they name. A subclass whose reactions are
        subclasses of `ReactionInteraction` with roles of their own names returns them.

        Returns:
            interactions:
                The reactions, in the order of their rows.
        """
        mode = self._get_mode()
        return [
            ReactionInteraction(
                name,
                reactants={(species, 'x'): coefficient for species, coefficient in reactants.items()} or None,
                products={(species, 'x'): coefficient for species, coefficient in products.items()} or None,
                k=k,
                mode=mode,
            )
            for name, (reactants, products, k) in self._get_reactions().items()
        ]

    def _get_solver(self) -> BaseSolver | str:
        """Return the tuned solver, or `'auto'` for the one the problem chooses.

        A subclass whose reactions need a solver of their own returns it. A `solver` given to the system replaces it.
        """
        return 'auto'

    def _build_system(self) -> System:
        """Return an element for every species and the reactions between them."""
        return System(
            self.label,
            elements=[NonnegativeElement(name, x=amount) for name, amount in self._get_species().items()],
            interactions=list(self._get_interactions()),
            solver=self._get_solver(),
        )


__all__: list[str] = [
    'ReactionInteraction',
    'ReactionNetworkSystem',
    'ReactionTable',
    'Stoichiometry',
]
