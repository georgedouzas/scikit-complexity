"""Define the helpers every engine package shares."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import inspect
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace

from sage.all__sagemath_symbolics import CC, RR, SR, ZZ, Expression, var
from sage.all__sagemath_symbolics import vector as sage_vector
from sage.modules.free_module_element import FreeModuleElement

from ..components.base import BaseComponent
from ..components.elements import BaseElement
from ..components.interactions import BaseInteraction
from ..enums import VariableKind
from ..errors import SkcomplexError
from ..types import Declaration
from .problems._compiled_element import _Variable
from .problems._declared_element import DeclaredElement
from .problems._entry import Entry

WIENER_SIZE = 3
INSTANCE_VARIABLES: weakref.WeakKeyDictionary[
    BaseComponent,
    tuple[dict[str, Declaration], dict[str, tuple[_Variable, object]], dict[str, object]],
] = weakref.WeakKeyDictionary()


def symbol(name: str, domain: object = RR) -> Expression:
    """Return the Sage symbol of a name, declared real, integer, or complex.

    The engine writes every value of a system as a Sage symbol, and the domain decides what Sage may assume when it
    simplifies, such as a real `x` whose conjugate is `x` itself. The symbol is declared without Maxima, which Sage
    would otherwise load, so compiling stays fast, and a name declared before with another domain is declared again. It
    names the size of a population, the phase of a wave, and the count of molecules.

    Read more in the user guide, under Extend the library.

    Args:
        name:
            The name of the symbol.

        domain:
            The Sage set of the values the symbol stands for.

    Returns:
        symbol:
            The Sage symbol.

    See Also:
        domain_of: Returns the domain a symbol was declared for.

    Examples:
        >>> from sage.all__sagemath_symbolics import CC
        >>> from skcomplex.core.engine._utils import symbol
        >>> symbol('z').is_real(), symbol('z', CC).is_real()
        (True, False)
    """
    item = SR.symbol(name)
    for previous in ('integer', 'real'):
        item.decl_forget(previous)
    assumption = Entry._get_sage_assumption(domain)
    if assumption != 'complex':
        item.decl_assume('integer' if assumption == 'integer' else 'real')
    return item


def domain_of(item: Expression) -> object:
    """Return the Sage set a symbol was declared for: integers, reals, or complexes.

    It reads back what `symbol` declared, so the engine knows which laws a value takes, such as `ZZ` for a count that a
    jump raises by one. A function of time that equals its own conjugate, as the value of a real state that an
    interaction receives, is real. It tells counts of molecules, real prices, and complex amplitudes apart.

    Read more in the user guide, under Extend the library.

    Args:
        item:
            The symbol.

    Returns:
        domain:
            `ZZ`, `RR`, or `CC`.

    See Also:
        symbol: Declares a symbol for a domain.

    Examples:
        >>> from sage.all__sagemath_symbolics import ZZ
        >>> from skcomplex.core.engine._utils import domain_of, symbol
        >>> domain_of(symbol('k', ZZ))
        Integer Ring
    """
    if item.is_integer():
        return ZZ
    return RR if item.is_real() or (item.conjugate() - item).is_trivial_zero() else CC


def vector(components: Iterable[object]) -> FreeModuleElement:
    """Return a vector of Sage expressions from its components.

    The engine writes a vector value, such as the position of a particle in a plane, as a vector over the symbolic ring
    of Sage, so that laws can add, scale, and differentiate it component by component. It holds the position of a
    walker, the velocity of a bird, and the prices of a basket of goods.

    Read more in the user guide, under Extend the library.

    Args:
        components:
            The components of the vector.

    Returns:
        vector:
            The vector.

    See Also:
        components_of: Returns the components of a vector.

    Examples:
        >>> from skcomplex.core.engine._utils import symbol, vector
        >>> vector([symbol('x'), 2 * symbol('y')])
        (x, 2*y)
    """
    return sage_vector(SR, list(components))


def components_of(value: object) -> list[object]:
    """Return the components of a vector, or a single value as its only component.

    It lets the engine treat a number and a vector alike, such as `[x]` for a number `x` and `[x, y]` for a position in
    a plane. It splits the position of a walker, the velocity of a bird, and the prices of a basket of goods.

    Read more in the user guide, under Extend the library.

    Args:
        value:
            A vector, an expression, or a number.

    Returns:
        components:
            The components of the vector.

    See Also:
        vector: Builds a vector from its components.

    Examples:
        >>> from skcomplex.core.engine._utils import components_of, symbol, vector
        >>> components_of(vector([symbol('x'), symbol('y')])), components_of(3)
        ([x, y], [3])
    """
    return list(value) if isinstance(value, FreeModuleElement) else [value]


def symbols_of(expressions: Iterable[object]) -> set[Expression]:
    """Return the set of symbols that some expressions read.

    The engine reads it to learn which values a law depends on, such as `x` and `y` in `x + y`, so it gathers only those
    values at run time. It finds what the growth of a population, the force on a particle, and the price of a stock
    depend on.

    Read more in the user guide, under Extend the library.

    Args:
        expressions:
            The expressions.

    Returns:
        symbols:
            The symbols.

    See Also:
        symbol: Declares a symbol.

    Examples:
        >>> from skcomplex.core.engine._utils import symbol, symbols_of
        >>> sorted(map(str, symbols_of([symbol('x') + symbol('y'), 2 * symbol('x')])))
        ['x', 'y']
    """
    return {item for expression in expressions for item in SR(expression).variables()}


def bound_labels(value: object) -> list[str]:
    """Return the labels of the elements and groups that the value of a role binds.

    A role binds one label, a sequence of labels, or the entries of a variadic role, where an entry is a label or a pair
    of a label and the name of a state, such as `('cell', 'u')`. The entries may be the keys of a mapping, such as the
    coefficients of a reaction, and a key that is a name alone is a state of the element another role binds, not a
    label. It finds the species of a reaction, the tanks of a plant, and the accounts of a payment.

    Read more in the user guide, under Interactions.

    Args:
        value:
            The value of the role.

    Returns:
        labels:
            The labels, in the order the role binds them.

    See Also:
        binding_of: Returns the value a role of a component binds.

    Examples:
        >>> from skcomplex.core.engine._utils import bound_labels
        >>> bound_labels({('cell', 'u'): 2.0, 'v': 1.0}), bound_labels(['cell', 'tank'])
        (['cell'], ['cell', 'tank'])
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [entry[0] for entry in value if isinstance(entry, tuple) and entry and isinstance(entry[0], str)]
    entries = list(value) if isinstance(value, list | tuple) else []
    labels = [entry[0] if isinstance(entry, tuple) and entry else entry for entry in entries]
    return [label for label in labels if isinstance(label, str)]


def binding_of(component: object, role: str) -> object:
    """Return what a role of a component binds, such as the label of an element.

    An interaction gives it as its argument of the same name, such as `target='ball'`, or in `roles`, such as
    `roles={'target': 'ball'}` of a rule written without a class, and this reads it from either. It finds the ball that
    gravity pulls, the prey that a predator eats, and the account that a payment fills.

    Read more in the user guide, under Interactions.

    Args:
        component:
            The component, usually an interaction.

        role:
            The name of the role.

    Returns:
        binding:
            The label, labels, or entries the role binds, the Wiener processes of a tuple `(label, dimension,
            covariance)` that a noise role binds, or `None` when it binds nothing.

    See Also:
        bound_labels: Returns the labels a role binds.

    Examples:
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.engine._utils import binding_of
        >>> binding_of(Interaction('gravity', roles={'target': 'ball'}), 'target')
        'ball'
    """
    if not isinstance(component, BaseInteraction):
        return component._get_law_params().get(role) if isinstance(component, BaseComponent) else None
    binding = component._get_binding(role)
    declaration = declarations_of(component, VariableKind.ROLE).get(role)
    if declaration is not None and declaration.noise and isinstance(binding, tuple) and len(binding) == WIENER_SIZE:
        return _WienerProcess(*binding)
    return binding


def _variable_of(fields: Declaration) -> _Variable:
    """Return the variable of a declaration, a dict of its kind and fields."""
    if fields['kind'] == 'role':
        return _Variable(
            VariableKind.ROLE,
            variadic=fields['variadic'],
            noise=fields['noise'],
            optional=fields['optional'],
        )
    if fields['kind'] == 'parameter':
        return _Variable(
            VariableKind.STATE if fields['adaptive'] else VariableKind.PARAMETER,
            fields['domain'],
            fields['vector'],
            per=fields['per'],
            adaptive=fields['adaptive'],
            bounds=fields['bounds'],
            shape=fields['shape'],
            tensor=fields['tensor'],
            n_dim=fields['n_dim'],
        )
    order = int(fields['order']) if float(fields['order']).is_integer() else float(fields['order'])
    return _Variable(
        VariableKind.STATE,
        fields['domain'],
        fields['vector'],
        order,
        fields['lags'],
        tuple(fields['initial']),
        fields['period'],
        quantity=fields['quantity'],
        history=fields['history'],
        reference=fields['reference'],
        role=fields['role'],
        tensor=fields['tensor'],
        algebraic=fields['algebraic'],
        group=fields['group'],
        n_dim=fields['n_dim'],
    )


def _companions(name: str, variable: _Variable, default: object) -> dict[str, tuple[_Variable, object]]:
    """Return the companion states of a state of higher order or with lags.

    They are given by name, with their defaults.
    """
    companions: dict[str, tuple[_Variable, object]] = {}
    domain = CC if variable.domain is CC else RR
    for index in range(1, variable.derivatives + 1):
        value = variable.initial[index - 1] if index <= len(variable.initial) else 0.0
        companion = _Variable(
            VariableKind.STATE,
            domain,
            variable.vector,
            derivative_of=name,
            index=index,
            tensor=variable.tensor,
            n_dim=variable.n_dim,
        )
        companions[f'{name}_d{index}'] = (companion, value)
    for index in range(1, variable.lags + 1):
        value = variable.initial[index - 1] if index <= len(variable.initial) else default
        companion = _Variable(
            VariableKind.STATE,
            variable.domain,
            variable.vector,
            lag_of=name,
            index=index,
            tensor=variable.tensor,
            n_dim=variable.n_dim,
        )
        companions[f'{name}_lag{index}'] = (companion, value)
    return companions


def declared_value(component: BaseComponent, name: str, fields: Declaration) -> object:
    """Return the value of a variable a component declares from data.

    A role gives what it binds, an element declared from data the value it holds, and an interaction the value of its
    argument or of its entry of `params`, a matrix as its entries. It reads the weights of a network, the rates of a
    reaction, and the members a role binds.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            The component instance.

        name:
            The name of the variable.

        fields:
            The declaration of the variable, as `get_declarations` gives it.

    Returns:
        value:
            The value of the variable.

    See Also:
        own_declarations: Returns the declarations a component makes from data.

    Examples:
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.engine._utils import declared_value
        >>> pull = Interaction('pull', roles={'target': 'ball'})
        >>> declared_value(pull, 'target', pull.get_declarations()['target'])
        'ball'
    """
    if fields['kind'] == 'role':
        return component._get_binding(name)
    if isinstance(component, DeclaredElement):
        return component.get_value(name)
    tensor = fields.get('tensor')
    arguments = component._get_law_params() if isinstance(component, BaseInteraction) else component.get_params(False)
    return component._get_matrix_entries(arguments[name], None if tensor is None else str(tensor))


def own_declarations(component: BaseComponent) -> dict[str, Declaration]:
    """Return the declarations a component makes from data.

    They are those of `get_declarations` that the class does not make in its constructor, such as the roles an
    `Interaction` takes in `roles` or the numeric arguments of an interaction. It finds the roles of a custom force,
    the rates of a reaction, and the weights of a network.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            The component instance.

    Returns:
        declarations:
            The declaration of every variable declared from data, by name.

    See Also:
        declared_value: Returns the value of one of them.

    Examples:
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.engine._utils import own_declarations
        >>> list(own_declarations(Interaction('pull', roles={'target': 'ball'})))
        ['target']
    """
    declared = type(component)._get_class_declarations()
    return {name: fields for name, fields in component.get_declarations().items() if declared.get(name) != fields}


def _instance_variables(component: BaseComponent) -> dict[str, tuple[_Variable, object]]:
    """Return the variables of a component instance.

    They are those of its class and those it declares from data, read once per declaration.
    """
    own = own_declarations(component)
    if not own:
        return _class_variables(type(component))
    values = {name: declared_value(component, name, fields) for name, fields in own.items()}
    known = INSTANCE_VARIABLES.get(component)
    if known is not None and known[0] == own and all(values[name] is known[2][name] for name in own):
        return known[1]
    variables = dict(_class_variables(type(component)))
    for name, fields in own.items():
        variable = _variable_of(fields)
        variables[name] = (variable, values[name])
        if variable.kind == VariableKind.STATE:
            variables.update(_companions(name, variable, values[name]))
    INSTANCE_VARIABLES[component] = (own, variables, values)
    return variables


def declared_variables(component: object) -> dict[str, tuple[_Variable, object]]:
    """Return the declaration and the default of every value a component declares.

    A component declares its states, parameters, and roles in the annotations of the arguments of its `__init__`, such
    as a learning rate between 0 and 1. The engine reads them with their defaults, and the past values and derivatives
    that a state keeps follow the state they belong to. An instance adds the values it declares from data, with their
    values as defaults. It reads the rates of a reaction, the gains of a controller, and the step of a training.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            A component class or instance.

    Returns:
        variables:
            A mapping from name to the declaration and the default.

    Raises:
        TypeError:
            The component is not a component class or instance.

    See Also:
        declarations_of: Returns the declarations of one kind.
        default_of: Returns the default of one value.

    Examples:
        >>> from skcomplex.systems.general.dynamics import FlowInteraction
        >>> from skcomplex.core.engine._utils import declared_variables
        >>> list(declared_variables(FlowInteraction))
        ['target']
    """
    cls = component if isinstance(component, type) else type(component)
    if not issubclass(cls, BaseComponent):
        error_msg = f'{cls.__name__} is not a component, so it declares no variables.'
        raise TypeError(error_msg)
    return dict(_instance_variables(component)) if isinstance(component, BaseComponent) else dict(_class_variables(cls))


@functools.cache
def _class_variables(cls: type[BaseComponent]) -> dict[str, tuple[_Variable, object]]:
    """Return the declaration and the default of every variable of a component class.

    They are read once per class. Rules read the declarations of their agents every step, such as the group a reference
    state names, so the signature and the annotations of a class are parsed once. Callers receive a copy from
    `declared_variables`.
    """
    parameters = inspect.signature(cls).parameters
    variables: dict[str, tuple[_Variable, object]] = {}
    for name, fields in cls._get_class_declarations().items():
        variable = _variable_of(fields)
        default = parameters[name].default
        default = 0.0 if default is inspect.Parameter.empty else default
        variables[name] = (variable, default)
        if variable.kind == VariableKind.STATE:
            variables.update(_companions(name, variable, default))
    return variables


def declarations_of(component: object, kind: VariableKind) -> dict[str, _Variable]:
    """Return the declarations of one kind of a component, such as its parameters.

    It keeps the values of `declared_variables` of one kind, states, parameters, or roles, with the past values and
    derivatives of the states. It lists the rates of a reaction, the gains of a controller, and the settings of a
    training.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            A component class or instance.

        kind:
            The kind of declaration to return.

    Returns:
        declarations:
            A mapping from name to declaration.

    See Also:
        declared_variables: Returns every declaration with its default.

    Examples:
        >>> from skcomplex.systems.general.dynamics import FlowInteraction
        >>> from skcomplex.core.engine._utils import declarations_of
        >>> from skcomplex.core.enums import VariableKind
        >>> list(declarations_of(FlowInteraction, VariableKind.ROLE))
        ['target']
    """
    return {name: variable for name, (variable, _) in declared_variables(component).items() if variable.kind == kind}


def default_of(component: object, name: str) -> object:
    """Return the default of one value a component declares.

    The value is a state, a parameter, or a role, or a past value or derivative of a state, and its default is the
    default of its argument, such as `0.001` for a learning rate. It reads the initial rate of a reaction, the default
    gain of a controller, and the step of a training.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            A component class or instance.

        name:
            The name of the variable.

    Returns:
        default:
            The default value.

    See Also:
        declared_variables: Returns every declaration with its default.

    Examples:
        >>> from skcomplex.systems.general.dynamics import FlowInteraction
        >>> from skcomplex.core.engine._utils import default_of
        >>> default_of(FlowInteraction, 'target')
        0.0
    """
    if isinstance(component, BaseComponent):
        own = own_declarations(component)
        if name in own:
            return declared_value(component, name, own[name])
    return declared_variables(component)[name][1]


def all_declarations_of(component: BaseComponent) -> dict[str, Declaration]:
    """Return the declaration of every variable of a component and its class.

    A declaration is a dict of its kind, `'state'`, `'parameter'`, or `'role'`, and its fields, as `get_declarations`
    of a component gives it. The declarations of the class come first, and a value declared from data replaces one of
    the class of the same name. It lists the states of a population, the rate of a reaction, and the target of a
    force.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            The component instance.

    Returns:
        declarations:
            The declaration of every variable, by name.

    See Also:
        declared_variables: Returns every declaration as the engine reads it, with its default.

    Examples:
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.engine._utils import all_declarations_of
        >>> list(all_declarations_of(Interaction('pull', roles={'target': 'ball'})))
        ['target']
    """
    return component.get_declarations()


def _probe_namespace(component: BaseElement | BaseInteraction) -> SimpleNamespace:
    """Return the namespace of free symbols of the declared names of a component.

    Probing the laws of the component reads this namespace. An element gives its states and its parameters, with
    `other`, the neighbour of a member, holding the same names. An interaction gives its parameters and an empty
    namespace per role, or an empty tuple for a variadic role, since the names of the bound elements are not known
    before compiling. Both give the time `t`.
    """
    declarations = all_declarations_of(component)
    names = {name: var(name) for name, fields in declarations.items() if fields['kind'] != 'role'}
    roles = {
        name: () if fields['variadic'] else SimpleNamespace()
        for name, fields in declarations.items()
        if fields['kind'] == 'role'
    }
    other = {} if roles else {'other': SimpleNamespace(**names)}
    return SimpleNamespace(**names, **roles, **other, t=var('t'))


def probe_laws(component: object) -> list[object] | None:
    """Return the laws of a component before a system is built, when it can tell them.

    The engine asks an interaction for its laws with a free symbol for every value it declares, the time `t`, and an
    empty namespace for every role, so it can learn their kinds early, such as a rate law for a decay. An element states
    no laws and gives an empty list. Laws that read the values of the elements a role binds cannot be listed this way
    and give `None`. It finds early whether a model of growth, a market, or a circuit has rate, jump, or update laws.

    Read more in the user guide, under Extend the library.

    Args:
        component:
            The element, group, or interaction.

    Returns:
        laws:
            The laws, or `None` when they cannot be listed.

    See Also:
        declared_variables: Returns the values a component declares.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.engine._utils import probe_laws
        >>> probe_laws(Element('ball'))
        []
    """
    if isinstance(component, BaseElement):
        return []
    if not isinstance(component, BaseInteraction):
        return None
    try:
        return list(component._get_laws_of(_probe_namespace(component)))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ArithmeticError, RuntimeError, SkcomplexError):
        return None


@dataclass(frozen=True)
class _WienerProcess:
    """A set of Wiener processes that a noise role binds.

    `binding_of` builds it from the tuple `(label, dimension, covariance)` that the role binds.
    The steps of the `dimension` processes have the covariance `h C` over a time step `h`, with `C` the covariance, or
    the identity when it is `None`. Interactions that bind processes of one label share them.
    """

    label: str
    dimension: int = 1
    covariance: object = None
