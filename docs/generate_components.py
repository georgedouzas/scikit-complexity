"""Generate one page per kind of component.

Each page has a table of the capability tags of its classes, and executed examples.
"""

import inspect
import re
from collections.abc import Callable, Iterable
from types import ModuleType

import griffe
import mkdocs_gen_files

from skcomplex import (
    AnalysisTags,
    BackendTags,
    SolverTags,
    SystemTags,
    Tags,
    analysis,
    check_compatible,
    experiments,
    get_tags,
    systems,
)
from skcomplex.components import elements, interactions, laws, spaces
from skcomplex.components.base import BaseComponent
from skcomplex.components.elements import BaseElement
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import (
    BaseTerm,
    ConstraintTerm,
    DissipatorTerm,
    EventTerm,
    GeneratorTerm,
    JumpTerm,
    NoiseTerm,
    ObjectiveTerm,
    RateTerm,
    UpdateTerm,
)
from skcomplex.components.spaces import BaseNeighborhood, BaseSpace
from skcomplex.engine import backends, solvers
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.enums import SpaceTag, TimeTag
from skcomplex.errors import TagError, ValidationError
from skcomplex.systems import BaseSystem
from skcomplex.types import Declaration

FAMILIES = 'components'
REFERENCE = '../overview/user_guide/core_components'
SECTIONS = ('Args:', 'Attributes:', 'Returns:', 'Raises:', 'Warns:', 'See Also:', 'Examples:')
USER_GUIDE = 'Read more in the user guide, under '
LAYOUT_HEAD = ('summary', 'paragraph', 'user guide')
FIELDS: dict[type[DynamicLaw | StaticLaw], list[tuple[str, type[BaseTerm]]]] = {
    DynamicLaw: [
        ('rate', RateTerm),
        ('rate', GeneratorTerm),
        ('noise', NoiseTerm),
        ('update', UpdateTerm),
        ('jumps', JumpTerm),
        ('jumps', DissipatorTerm),
        ('events', EventTerm),
    ],
    StaticLaw: [('constraint', ConstraintTerm), ('objective', ObjectiveTerm)],
}
EXPERIMENT_NEEDS = {
    'ensemble': 'the randomness `stochastic`, or a solver that draws',
}


def _public_classes[T](package: ModuleType, base: type[T]) -> list[type[T]]:
    """Return the public classes of a package that derive from a base.

    Only classes that can be built count, sorted by name.
    """
    named = [getattr(package, name) for name in package.__all__]
    found = [item for item in named if isinstance(item, type) and issubclass(item, base)]
    return sorted((item for item in found if not inspect.isabstract(item)), key=lambda item: item.__name__)


def _values(values: Iterable[str] | None, every: Iterable[str] = (), empty: str = 'any') -> str:
    """Return tag values as a sorted list of code spans.

    The list is `empty` for none, and `any` for all the values of the field.
    """
    if values is None:
        return 'unknown until run'
    found = sorted(values)
    if not found:
        return empty
    if every and set(found) == set(every):
        return 'any'
    return ', '.join(f'`{value}`' for value in found)


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    """Return the Markdown lines of a table."""
    lines = [f'| {" | ".join(header)} |', f'|{"---|" * len(header)}']
    return lines + [f'| {" | ".join(row)} |' for row in rows]


def _page(title: str, intro: str, header: list[str], rows: Iterable[list[str]], examples: str) -> str:
    """Return a page of a kind of component.

    It holds its title, its introduction, its table, and its examples.
    """
    lines = [f'# {title}', '', intro.strip(), '', *_table(header, rows), '', examples.strip(), '']
    return '\n'.join(lines)


def _variants(runner: type[BaseSolver] | type[BaseBackend]) -> list[tuple[str, BaseSolver | BaseBackend]]:
    """Return a solver or a backend class built with its defaults, once per method of a solver with methods.

    Each comes with its name, such as `SDESolver(method='heun')`.
    """
    methods = getattr(runner, '_methods', {})
    if not methods:
        return [(runner.__name__, runner())]
    return [(f'{runner.__name__}(method={method!r})', runner(method=method)) for method in methods]


def _supported_rows(runners: Iterable[tuple[str, BaseSolver | BaseBackend]]) -> list[list[str]]:
    """Return the supported time, space, and law kinds of solvers or backends.

    There is one row each.
    """
    rows = []
    for name, runner in runners:
        tags = _runner_tags(runner)
        rows.append(
            [
                f'`{name}`',
                _values(tags.time, TimeTag),
                _values(tags.space, SpaceTag),
                _values(tags.law_forms),
            ],
        )
    return rows


def _runner_tags(runner: BaseSolver | BaseBackend) -> SolverTags | BackendTags:
    """Return the solver or backend tags of a solver or a backend."""
    tags = runner.get_tags()
    found = tags.solver_tags or tags.backend_tags
    if found is None:
        raise NotImplementedError
    return found


def _fits(runner: type[BaseSolver] | type[BaseBackend], held: SystemTags) -> bool:
    """Check whether a solver or a backend class built with its defaults, with any of its methods, fits system tags."""
    for _, variant in _variants(runner):
        try:
            check_compatible(variant, Tags('system', system_tags=held))
        except TagError:
            continue
        return True
    return False


def _declares_support(runner: type[BaseSolver] | type[BaseBackend]) -> bool:
    """Check whether a solver or a backend class declares what it supports.

    Generic classes do not.
    """
    try:
        _runner_tags(runner())
    except (NotImplementedError, TypeError):
        return False
    return True


def _head_and_neighbours(item: type) -> tuple[list[str], list[str]]:
    """Return the paragraphs of the docstring of a class before its sections, and the names under See Also.

    Each paragraph is on one line, the summary line first.
    """
    lines = (inspect.getdoc(item) or '').splitlines()
    headers = [index for index, line in enumerate(lines) if line in SECTIONS]
    head = '\n'.join(lines[: headers[0]] if headers else lines)
    paragraphs = [' '.join(paragraph.split()) for paragraph in head.split('\n\n') if paragraph.strip()]
    neighbours = []
    if 'See Also:' in lines:
        for line in lines[lines.index('See Also:') + 1 :]:
            if line and not line.startswith(' '):
                break
            if line.startswith('    ') and line[4] != ' ' and ':' in line:
                neighbours.append(line.split(':')[0].strip())
    return paragraphs, neighbours


def _comparison(item: type) -> list[str]:
    """Return the summary, the uses, and the neighbours of a class, read from its docstring.

    The uses are the last sentence of the paragraph between the summary and the link to the user guide. A docstring
    not yet written in that layout gives its paragraph of uses when it has one.
    """
    paragraphs, neighbours = _head_and_neighbours(item)
    summary = paragraphs[0] if paragraphs else ''
    if len(paragraphs) == len(LAYOUT_HEAD) and paragraphs[-1].startswith(USER_GUIDE):
        uses = re.split(r'(?<=\.) (?=[A-Z`])', paragraphs[1])[-1]
    else:
        old = next((paragraph for paragraph in paragraphs if paragraph.startswith('It appears in')), '')
        uses = old.removeprefix('It appears in many fields. ')
    return [summary, uses, ', '.join(f'`{name}`' for name in neighbours)]


def _sections(item: type) -> dict[str, list[tuple[str, str]]]:
    """Return the arguments and the errors of the docstring of a class, parsed with griffe."""
    docstring = griffe.Docstring(inspect.getdoc(item) or '', parser='google', parser_options={'warnings': False})
    found: dict[str, list[tuple[str, str]]] = {'parameters': [], 'raises': []}
    for section in docstring.parse():
        if section.kind.value in found:
            for entry in section.value:
                name = getattr(entry, 'name', '') or str(getattr(entry, 'annotation', ''))
                sentence = ' '.join(entry.description.split()).split('. ')[0].rstrip('.')
                found[section.kind.value].append((name, f'{sentence}.'))
    return found


def _fact_sheet(item: type[BaseComponent | DynamicLaw | StaticLaw], family: str) -> list[str]:
    """Return the fact sheet of a class of the core: its variables, tags, solvers, errors, and links.

    Elements and interactions list their values and law kinds, laws their fields, and spaces their tag.
    """
    if family in {'elements', 'interactions'}:
        laws = BaseTerm._get_tags_of_laws(item._get_declared_laws()).laws
        held = BaseTerm._get_tags_of_laws(item._get_declared_laws())
        values = _value_names(item)
        facts = [
            f'- Values: {", ".join(f"`{name}`" for name in values) or "given as data or by a subclass"}',
            f'- Law kinds: {_values(laws, empty="none of its own")}',
        ]
    elif issubclass(item, DynamicLaw | StaticLaw):
        terms = [term for _, term in FIELDS[item]]
        held = BaseTerm._get_tags_of_laws(terms)
        facts = [
            f'- Fields: {", ".join(dict.fromkeys(f"`{field}`" for field, _ in FIELDS[item]))}',
            f'- Law kinds: {_values(held.laws)}',
            f'- Law forms: {_values({term.get_tags().law_tags.form for term in terms})}',
        ]
    elif issubclass(item, BaseSpace):
        held = SystemTags(space=frozenset({item._space_tag} - {''}))
        facts = [f'- Space tags: {_values(held.space, empty="from a subclass")}']
    else:
        held = SystemTags()
        facts = []
    runners = [runner for runner in _public_classes(solvers, BaseSolver) if _declares_support(runner)]
    accepted = [runner for runner in runners if _fits(runner, held)]
    times = {time for runner in accepted for _, variant in _variants(runner) for time in _runner_tags(variant).time}
    engines = [runner for runner in _public_classes(backends, BaseBackend) if _declares_support(runner)]
    compiled = [runner for runner in engines if _fits(runner, held)]
    if family != 'systems' and not issubclass(item, BaseNeighborhood):
        facts += [
            f'- Times: {_values(times, TimeTag)}',
            f'- Solvers: {_values([runner.__name__ for runner in accepted], [runner.__name__ for runner in runners])}',
            f'- Backends: {_values([runner.__name__ for runner in compiled], [runner.__name__ for runner in engines])}',
        ]
    sections = _sections(item)
    api = f'{item.__module__.rsplit(".", 1)[0]}.{item.__name__}'
    reference = f'{REFERENCE}/{family}.md#{item.__name__.lower()}'
    lines = [
        f'### {item.__name__}',
        '',
        (inspect.getdoc(item) or '').splitlines()[0],
        '',
        *facts,
        '- Arguments:' + ('' if sections['parameters'] else ' none of its own'),
        *(f'    - `{name}`: {text}' for name, text in sections['parameters']),
        '- Errors:' + ('' if sections['raises'] else ' none of its own'),
        *(f'    - `{name}`: {text}' for name, text in sections['raises']),
        f'- See also: [reference]({reference}), [API][{api}]',
        '',
    ]
    return lines


def _family_classes(package: ModuleType) -> list[type[BaseComponent | DynamicLaw | StaticLaw]]:
    """Return the public component and law classes of a family package, sorted by name."""
    every = (getattr(package, name) for name in package.__all__)
    found = (
        item for item in every if isinstance(item, type) and issubclass(item, BaseComponent | DynamicLaw | StaticLaw)
    )
    return sorted(found, key=lambda item: item.__name__)


def _facts(items: list[type[BaseComponent | DynamicLaw | StaticLaw]], family: str) -> str:
    """Return the comparison table and the fact sheets of the classes of a family."""
    rows = [[f'[`{item.__name__}`](#{item.__name__.lower()})', *_comparison(item)] for item in items]
    lines = ['## Comparison', '', *_table(['Class', 'Summary', 'Uses', 'See also'], rows), '']
    lines += ['## Fact sheets', '']
    for item in items:
        lines += _fact_sheet(item, family)
    return '\n'.join(lines)


def _value_names(item: type[BaseComponent]) -> list[str]:
    """Return the arguments of the constructor of a class that name values, leaving out the reserved settings."""
    reserved = {'label', 'values', 'size', 'space', 'on', 'roles', 'laws', 'element'}
    return [name for name in inspect.signature(item).parameters if name not in reserved]


def _elements_page() -> str:
    """Return the page of elements.

    It shows the states, domains, and law kinds every element class declares.
    """
    rows = []
    for element in _public_classes(elements, BaseElement):
        tags = BaseTerm._get_tags_of_laws(element._get_declared_laws())
        names = ', '.join(f'`{name}`' for name in _value_names(element)) or 'given as data or by a subclass'
        rows.append([f'`{element.__name__}`', names, 'from its values', _values(tags.laws, empty='none')])
    intro = """
An element holds the states of a system, the numbers that change as the system runs, such as an amount, a position, or
a cell of a lattice. Each value has a domain, a tag read from the value itself that names the set its values lie in,
such as `real` or `boolean`. `get_tags()` of an element returns its domains. Every role of an interaction lists the
domains it accepts, so the domains of an element decide which interactions it can be bound to. The table lists the
states, domains, and law kinds that each element class of the core declares. A subclass adds the states its
interactions read, and their domains with them.
"""
    examples = """
## A compatible element

An `Element` takes its values as data. Here a tank holds a real amount, and a decay at a rate changes it.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
decay = Interaction(
    'decay', roles={'target': 'tank'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
sorted(tank.get_tags().system_tags.domains)
trajectory = System(elements=[tank], interactions=[decay]).prepare().simulate(horizon=2)
round(trajectory.get_values('tank.x')[-1], 2)
```

The tank has the domain `real`, and its amount decays from 10 to 3.68 after two time units, which is `10 exp(-1)`.

## An incompatible element

A switch that is lit or dark holds a value of the domain `boolean`. A rate does not change a boolean, so `prepare`
raises a `ValidationError` that names the law and the allowed values.

```python
from typing import Annotated

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import System


class SwitchElement(Element):
    def __init__(self, label, *, lit: Annotated[int, {0, 1}] = 0):
        super().__init__(label)
        self.lit = lit


switch = SwitchElement('switch')
sorted(switch.get_tags().system_tags.domains)
flip = Interaction('flip', roles={'target': 'switch'}, laws=lambda s: [DynamicLaw(target=s.target.lit, rate=1)])
try:
    System(elements=[switch], interactions=[flip]).prepare()
except ValidationError as error:
    message = str(error)
message
assert 'finite set {0, 1}' in message
```

The message says that the rate of `flip` changes `switch.lit` continuously, while its allowed values are the finite
set `{0, 1}`. Change the value with an `update` or a jump, or allow it a range of real numbers.
"""
    facts = _facts(_family_classes(elements), 'elements')
    header = ['Element', 'Values', 'Domains', 'Law kinds']
    return _page('Elements', intro, header, rows, f'{facts}\n\n{examples.strip()}')


def _role_cell(name: str, role: Declaration) -> str:
    """Return one role of an interaction with the domains it accepts."""
    if role['noise']:
        return f'`{name}`: Wiener processes `(label, dimension, covariance)`'
    return f'`{name}`: {_values(role["domains"], empty="any domain")}'


def _interactions_page() -> str:
    """Return the page of interactions.

    It shows the domains every role accepts and the law kinds of every class.
    """
    rows = []
    for interaction in _public_classes(interactions, BaseInteraction):
        declarations = interaction._get_class_declarations()
        roles = [(name, fields) for name, fields in declarations.items() if fields['kind'] == 'role']
        cells = '<br>'.join(_role_cell(name, role) for name, role in roles) or 'from a subclass'
        tags = BaseTerm._get_tags_of_laws(interaction._get_declared_laws())
        rows.append([f'`{interaction.__name__}`', cells, _values(tags.laws, empty='from a subclass')])
    intro = """
An interaction changes the states of the elements bound to its roles. A role is a named slot, such as `target`, and it
lists the domains of the states it accepts. Each interaction also lists the kinds of the laws it can return, and its
arguments choose among them. The law kinds fix the time the interaction runs in, so the components of one system must
agree on it. `get_tags()` of an interaction returns the law kinds for the arguments you passed. The table lists the
roles of each interaction class of the core, with the domains they accept, and its law kinds.
"""
    examples = """
## A compatible interaction

An `Interaction` takes its laws as a function of its roles, so its law kinds are known once a system binds its roles,
and the tags of the prepared system show them. Here a decay returns a `rate` law of continuous time, and its `target`
accepts the real amount of an element.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
decay = Interaction(
    'decay', roles={'target': 'tank'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
system = System(elements=[tank], interactions=[decay]).prepare()
sorted(system.get_tags().system_tags.laws), sorted(system.get_tags().system_tags.time)
round(system.simulate(horizon=2).get_values('tank.x')[-1], 2)
```

The decay has the law kind `rate` and the time `continuous`, and the tank falls from 10 to 3.68 after two time units.

## An incompatible interaction

The decay above returns a `rate` law, which `GillespieSolver` does not integrate, since it draws jumps one event at a
time. `prepare` raises a `TagError` that names the law form.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GillespieSolver
from skcomplex.errors import TagError
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
decay = Interaction(
    'decay', roles={'target': 'tank'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
try:
    System(elements=[tank], interactions=[decay], solver=GillespieSolver(), random_state=0).prepare()
except TagError as error:
    message = str(error)
message
assert 'law forms rate' in message
```

The message says that `GillespieSolver` does not fit the law form `rate` of the decay, and asks for a solver that fits
or for none.
"""
    facts = _facts(_family_classes(interactions), 'interactions')
    header = ['Interaction', 'Roles and accepted domains', 'Law kinds']
    return _page('Interactions', intro, header, rows, f'{facts}\n\n{examples.strip()}')


def _laws_page() -> str:
    """Return the page of laws.

    It shows the kind, time, space, and randomness of every field of the two laws.
    """
    rows = []
    for law, fields in FIELDS.items():
        for field, term in fields:
            tags = BaseTerm._get_tags_of_laws([term])
            spaces = term.get_tags().law_tags.space
            cells = [_values(tags.laws), _values(tags.time, TimeTag), _values(spaces, SpaceTag), f'`{tags.randomness}`']
            operator = ' of an operator' if term in {GeneratorTerm, DissipatorTerm} else ''
            rows.append([f'`{law.__name__}`', f'`{field}`{operator}', *cells])
    intro = """
A law is the mathematical object an interaction returns. A `DynamicLaw` states how values change over time, by a rate,
a noise, an update, jumps, or events, and a `StaticLaw` states which values are allowed or chosen, by a constraint or an
objective. Each field a law uses has a kind, a tag, and so do the times and spaces it runs in and its randomness, which
says whether it draws random numbers. The law kinds of a system are those of the fields its laws use, and a solver or a
backend runs a system only when it supports every one of them. The table lists the kind, time, space, and randomness of
each field.
"""
    examples = """
## A compatible law

An arrival adds one unit to a queue at random times, at a rate of 2 per time unit. It returns a `jump` law, which
`GillespieSolver` supports.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GillespieSolver
from skcomplex.systems import System

queue = Element('queue', values={'x': 0.0})
arrive = Interaction(
    'arrive',
    roles={'target': 'queue'},
    laws=lambda s: [DynamicLaw(jumps={'arrive': {'frequency': 2.0, 'change': {s.target.x: 1}}})],
)
system = System(elements=[queue], interactions=[arrive], solver=GillespieSolver(), random_state=0).prepare()
sorted(system.get_tags().system_tags.laws)
system.simulate(horizon=5).get_values('queue.x')[-1]
```

The law kind is `jump`, and with the seed 0 the queue holds 11 after five time units, near the mean of 10.

## A jump under an ODE solver

An ODE solver such as `RungeKuttaSolver` integrates rates and does not draw jumps, so `prepare` raises a `TagError` for
the arrivals above. Their mean, 2 units per time unit, is a `rate`, which the solver integrates, and the queue then
grows as `2 t`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import TagError
from skcomplex.systems import System

queue = Element('queue', values={'x': 0.0})
arrive = Interaction(
    'arrive',
    roles={'target': 'queue'},
    laws=lambda s: [DynamicLaw(jumps={'arrive': {'frequency': 2.0, 'change': {s.target.x: 1}}})],
)
try:
    System(elements=[queue], interactions=[arrive], solver=RungeKuttaSolver()).prepare()
except TagError as error:
    message = str(error)
message
assert 'jump process' in message
mean = Interaction('arrive', roles={'target': 'queue'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=2.0)])
system = System(elements=[queue], interactions=[mean], solver=RungeKuttaSolver())
round(float(system.prepare().simulate(horizon=5).get_values('queue.x')[-1]), 2)
```

The message says that `RungeKuttaSolver` takes ordinary differential equations and not a jump process. With the rate
law of the mean, the queue holds 10 after five time units, the mean of the jump process above.

## An incompatible law

`GillespieSolver` draws jumps and does not integrate rates, so `prepare` raises a `TagError` that names the law form of
a decay at a rate.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GillespieSolver
from skcomplex.errors import TagError
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
decay = Interaction(
    'decay', roles={'target': 'tank'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
try:
    System(elements=[tank], interactions=[decay], solver=GillespieSolver(), random_state=0).prepare()
except TagError as error:
    message = str(error)
message
assert 'law forms rate' in message
```

The message says that `GillespieSolver` does not fit the law form `rate`, and asks for a solver that fits or for none,
which lets the tags choose the default.
"""
    facts = _facts(_family_classes(laws), 'laws')
    return _page(
        'Laws',
        intro,
        ['Law', 'Field', 'Kind', 'Time', 'Space', 'Randomness'],
        rows,
        f'{facts}\n\n{examples.strip()}',
    )


def _spaces_page() -> str:
    """Return the page of spaces, neighbourhoods, and times.

    It shows the tags of every space and time and the fact sheet of every class.
    """
    rows = []
    for item in _family_classes(spaces):
        if issubclass(item, BaseSpace):
            kind, tags = 'space', _values({item._space_tag} - {''}, empty='from a subclass')
        else:
            kind, tags = 'neighbourhood', 'none'
        rows.append([f'`{item.__name__}`', kind, tags])
    intro = """
A space places the members of a group, such as the sites of a lattice or the nodes of a network, and its tag names the
kind of structure. A neighbourhood says which members a law reads around one member. A time says how the system
advances: in continuous time, in discrete steps, or not at all. A solver runs a system only when it supports the tags
of its space and its time. The table lists the tags that each class declares.
"""
    examples = """
## The tags of a space and a time

`get_tags` of a space returns its space tag. A solver compares it with the tags it supports before a run.

```python
from skcomplex.components.spaces import LatticeSpace

grid = LatticeSpace((4, 4))
sorted(grid.get_tags().system_tags.space)
```

A lattice of 4 by 4 sites has the space tag `lattice`.
"""
    facts = _facts(_family_classes(spaces), 'spaces')
    return _page(
        'Spaces, neighbourhoods, and times',
        intro,
        ['Class', 'Kind', 'Tags'],
        rows,
        f'{facts}\n\n{examples.strip()}',
    )


def _solver_form(solver: BaseSolver | BaseBackend) -> str:
    """Return the form of the problems a solver solves."""
    tags = _runner_tags(solver)
    return tags.form if isinstance(tags, SolverTags) else ''


def _solvers_page() -> str:
    """Return the page of solvers.

    It shows the form and the supported tags of every solver.
    """
    found = [
        variant
        for solver in _public_classes(solvers, BaseSolver)
        if _declares_support(solver)
        for variant in _variants(solver)
    ]
    ordered = sorted(found, key=lambda variant: (_solver_form(variant[1]).lower(), variant[0]))
    rows = [
        [row[0], _solver_form(solver), *row[1:]]
        for (_, solver), row in zip(ordered, _supported_rows(ordered), strict=True)
    ]
    intro = """
A solver steps a system through time, or solves a static system at once. `get_tags()` of a solver returns its form
and the times, spaces, and law forms it runs in `solver_tags`. `prepare` compares them with the tags the laws of the
system show, and raises a `TagError` when the solver lacks one. Leave the solver out and the tags of the compiled system
choose the default solver. The table lists the tags of every solver, and of every method of a solver that takes
several, grouped by the mathematical form it solves.
"""
    examples = """
## A compatible solver

A rate with a noise term returns a `rate` and a `noise` law, which together form a stochastic differential equation.
`SDESolver` supports both.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import SDESolver
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
laws = lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x, noise=0.1)]
decay = Interaction('decay', roles={'target': 'tank'}, laws=laws)
system = System(elements=[tank], interactions=[decay], solver=SDESolver(), random_state=0).prepare()
system.form_, sorted(SDESolver().get_tags().solver_tags.law_forms)
round(system.simulate(horizon=1).get_values('tank.x')[-1], 2)
```

The system is a stochastic differential equation, and the solver runs the law forms `boundary`, `constraint`, `event`,
`jump`, `noise`, `rate`, and `renewal`. With the seed 0 the tank holds 6.15 after one time unit, near the 6.07 of the
decay without noise.

## An incompatible solver

`RungeKuttaSolver` integrates deterministic equations and does not run noise laws, so `prepare` raises a `TagError`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import TagError
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
laws = lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x, noise=0.1)]
decay = Interaction('decay', roles={'target': 'tank'}, laws=laws)
try:
    System(elements=[tank], interactions=[decay], solver=RungeKuttaSolver()).prepare()
except TagError as error:
    message = str(error)
message
assert 'does not fit the law forms noise' in message
```

The message names `RungeKuttaSolver`, the law form it does not run, the law forms it runs, and the solvers whose tags
fit the laws.
"""
    return _page('Solvers', intro, ['Solver', 'Form', 'Time', 'Space', 'Law forms'], rows, examples)


def _backends_page() -> str:
    """Return the page of backends, with the supported tags of every backend."""
    found = [backend for backend in _public_classes(backends, BaseBackend) if _declares_support(backend)]
    rows = _supported_rows([variant for backend in found for variant in _variants(backend)])
    intro = """
A backend turns the compiled laws of a system into numeric functions, with NumPy, Numba, or JAX.
`get_tags()` of a backend returns the times, spaces, and law forms it can write functions for in `backend_tags`.
`simulate` raises a `TagError` for a backend that lacks a tag of the system, and uses the NumPy backend when you leave
it out. The table lists the supported tags of every backend.
"""
    examples = """
## A compatible backend

`NumbaBackend` supports every tag of a decay, so it runs the system.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import NumbaBackend
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
decay = Interaction(
    'decay', roles={'target': 'tank'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
system = System(elements=[tank], interactions=[decay], backend=NumbaBackend()).prepare()
round(system.simulate(horizon=1).get_values('tank.x')[-1], 2)
```

The tank holds 6.07 after one time unit, which is `10 exp(-0.5)`.

## An incompatible backend

`JaxBackend` writes deterministic functions only, so `prepare` rejects a noise term and names it.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import JaxBackend
from skcomplex.errors import TagError
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
laws = lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x, noise=0.1)]
decay = Interaction('decay', roles={'target': 'tank'}, laws=laws)
sorted(JaxBackend().get_tags().backend_tags.law_forms)
try:
    System(elements=[tank], interactions=[decay], backend=JaxBackend()).prepare()
except TagError as error:
    message = str(error)
message
assert 'The backend JaxBackend does not fit' in message
```

The law forms of `JaxBackend` are `constraint`, `map`, and `rate`. The message names the backend and the noise law form
it does not run.
"""
    return _page('Backends', intro, ['Backend', 'Time', 'Space', 'Law forms'], rows, examples)


def _summary(item: object) -> str:
    """Return the first line of the docstring of a function or a class."""
    return (inspect.getdoc(item) or '').split('\n', maxsplit=1)[0]


def _analysis_functions() -> list[Callable[..., object]]:
    """Return the analysis functions of the core, sorted by name.

    The binding of settings is left out.
    """
    named = [getattr(analysis, name) for name in analysis.__all__]
    return sorted((item for item in named if inspect.isfunction(item)), key=lambda item: item.__name__)


def _needs(tags: AnalysisTags) -> list[str]:
    """Return the data kind and the time, space, and randomness an analysis needs.

    They are `any` where it needs nothing.
    """
    randomness = 'any' if tags.randomness is None else f'`{tags.randomness}`'
    return [f'`{tags.data}`', _values(tags.time), _values(tags.space), randomness]


def _kind_cell(tags: AnalysisTags) -> str:
    """Return the kinds of an analysis that read another kind of data, each with the data it reads."""
    cells = [f'`{kind}`: data `{data}`' for kind, data in sorted(tags.kinds.items())]
    return '<br>'.join(cells) or 'none'


def _analyses_page() -> str:
    """Return the page of analyses.

    It shows the data and the capability tags every analysis function needs.
    """
    rows = []
    for function in _analysis_functions():
        try:
            tags = get_tags(function).analysis_tags
        except ValidationError:
            tags = None
        if tags is None:
            rows.append([f'`{function.__name__}`', 'any source', 'any', 'any', 'any', 'none'])
            continue
        rows.append([f'`{function.__name__}`', *_needs(tags), _kind_cell(tags)])
    intro = """
An analysis is a function of a source, which is a system, a trajectory, or measured data, and it returns a frozen
result. Each analysis reads one kind of data, such as a series, a field, or a network, and may need a capability tag of
the system behind the source. Lyapunov exponents, for instance, need the randomness `deterministic`. Every analysis
carries its tags, which `get_tags` reads, and checks the system behind the source before it does any work, and raises a
`TagError` that names the tag it lacks. Measured data carries no tags, so its readers alone check it. The table lists
what every analysis needs, and the kinds of an analysis that read another kind of data.
"""
    examples = """
## A compatible analysis

The logistic map at `r=4` is deterministic, so `lyapunov` measures its largest exponent, the mean rate at which nearby
runs separate. In theory it is `log 2`.

```python
from skcomplex.analysis import lyapunov
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

logistic = Interaction(
    'logistic',
    roles={'target': 'map'},
    laws=lambda s: [DynamicLaw(target=s.target.x, update=4 * s.target.x * (1 - s.target.x))],
)
system = System(elements=[Element('map', values={'x': 0.2})], interactions=[logistic])
system.prepare().get_tags().system_tags.randomness
round(float(lyapunov(system, kind_params={'until': 20000}).exponents[0]), 2)
```

The randomness is `deterministic`, and the estimate rounds to 0.69, which is `log 2`.

## An incompatible analysis

An SIR epidemic written with jump laws has random events, so nearby runs do not separate at a rate of their own.
`lyapunov` raises a `TagError` that names the randomness it needs.

```python
from skcomplex.analysis import lyapunov
from skcomplex.errors import TagError
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def epidemic(s):
    infections = 0.3 * s.target.S * s.target.I / 1000
    recoveries = 0.1 * s.target.I
    infection = {'frequency': infections, 'change': {s.target.S: -1, s.target.I: 1}}
    recovery = {'frequency': recoveries, 'change': {s.target.I: -1, s.target.R: 1}}
    return [DynamicLaw(jumps={'infection': infection, 'recovery': recovery})]


people = Element('people', values={'S': 990, 'I': 10, 'R': 0})
system = System(elements=[people], interactions=[Interaction('epidemic', roles={'target': 'people'}, laws=epidemic)])
system.prepare().get_tags().system_tags.randomness
try:
    lyapunov(system)
except TagError as error:
    message = str(error)
message
assert 'randomness deterministic' in message
```

The system has the randomness `stochastic`, and the message says that `lyapunov` needs the randomness deterministic.
The same epidemic written with rate laws, as in the next block, passes the check.

A network measure needs a system on a network. A trajectory of the SIR epidemic with rate laws carries the tags of its
system, whose space is `none`.

```python
from skcomplex.analysis import network_measures
from skcomplex.errors import TagError
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def epidemic(s):
    infections = 0.3 * s.target.S * s.target.I / 1000
    recoveries = 0.1 * s.target.I
    return [
        DynamicLaw(target=s.target.S, rate=-infections),
        DynamicLaw(target=s.target.I, rate=infections - recoveries),
        DynamicLaw(target=s.target.R, rate=recoveries),
    ]


people = Element('people', values={'S': 990.0, 'I': 10.0, 'R': 0.0})
system = System(elements=[people], interactions=[Interaction('epidemic', roles={'target': 'people'}, laws=epidemic)])
trajectory = system.prepare().simulate(horizon=10)
try:
    network_measures(trajectory)
except TagError as error:
    message = str(error)
message
assert 'space network' in message
```

The message says that `network_measures` needs the space network, while the system has the space none. Simulate a
system on a network to measure its network.
"""
    header = ['Analysis', 'Data', 'Time', 'Space', 'Randomness', 'Kinds that differ']
    return _page('Analyses', intro, header, rows, examples)


def _experiments_page() -> str:
    """Return the page of experiments.

    It shows what every experiment function needs of a system.
    """
    named = [getattr(experiments, name) for name in experiments.__all__]
    found = [item for item in named if inspect.isfunction(item)]
    rows = [
        [f'`{item.__name__}`', _summary(item), EXPERIMENT_NEEDS.get(item.__name__, 'any system')]
        for item in sorted(found, key=lambda item: item.__name__.lower())
    ]
    intro = """
An experiment runs a system many times through `simulate`, over values of its parameters, over random streams, over
scenarios, or over initial states. Experiments are functions of a system that return frozen results. `calibrate` fits
the model parameters of a system to observed series and returns the fitted system in its result. An experiment that
repeats a system needs randomness to repeat, and the analyses an experiment applies to its runs check their own tags,
as the [analyses](analyses.md) page lists. The table lists what every experiment needs of a system.
"""
    examples = """
## A compatible experiment

An SIR epidemic written with jump laws draws its events at random, so `ensemble` runs it once per seed.

```python
from skcomplex.experiments import ensemble
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def epidemic(s):
    infections = 0.3 * s.target.S * s.target.I / 1000
    recoveries = 0.1 * s.target.I
    infection = {'frequency': infections, 'change': {s.target.S: -1, s.target.I: 1}}
    recovery = {'frequency': recoveries, 'change': {s.target.I: -1, s.target.R: 1}}
    return [DynamicLaw(jumps={'infection': infection, 'recovery': recovery})]


people = Element('people', values={'S': 990, 'I': 10, 'R': 0})
system = System(elements=[people], interactions=[Interaction('epidemic', roles={'target': 'people'}, laws=epidemic)])
result = ensemble(system, replicates=3, horizon=10, random_state=0)
result['replicate'].tolist()
```

The result holds one run for each of the replicates 0, 1, and 2, each with its own seed in `random_state`.

## An incompatible experiment

The same epidemic written with rate laws is deterministic and repeats one run, so `ensemble` raises a `TagError`
that names the randomness it needs.

```python
from skcomplex.errors import TagError
from skcomplex.experiments import ensemble
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def epidemic(s):
    infections = 0.3 * s.target.S * s.target.I / 1000
    recoveries = 0.1 * s.target.I
    return [
        DynamicLaw(target=s.target.S, rate=-infections),
        DynamicLaw(target=s.target.I, rate=infections - recoveries),
        DynamicLaw(target=s.target.R, rate=recoveries),
    ]


people = Element('people', values={'S': 990.0, 'I': 10.0, 'R': 0.0})
system = System(elements=[people], interactions=[Interaction('epidemic', roles={'target': 'people'}, laws=epidemic)])
try:
    ensemble(system, replicates=3, horizon=10)
except TagError as error:
    message = str(error)
message
assert 'randomness stochastic' in message
```

The message says that `ensemble` needs the randomness stochastic, while the system has the randomness deterministic.
Run it once with `simulate`, or give it a component or a solver that draws.

## A compatible calibration

`calibrate` fits the model parameters of a logistic growth, `growth__r` and `growth__K`, to a series computed from its
closed form with `r = 0.5` and `K = 100`.

```python
import numpy as np

from skcomplex.experiments import calibrate
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 150.0},
    laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])

times = np.arange(0, 21.0)
values = 100 / (1 + 9 * np.exp(-0.5 * times))
bounds = {'growth__r': (0.1, 2.0), 'growth__K': (50, 200)}
estimates = calibrate(system, {'population.x': (times, values)}, bounds).estimates
round(estimates['growth__r'], 2), round(estimates['growth__K'])
```

The fit recovers `r = 0.5` and `K = 100`.

## An incompatible calibration

Calibration fits model parameters, which `set_params` takes. An initial state is a dotted path, not a model
parameter, so `calibrate` raises a `ValidationError`.

```python
import numpy as np

from skcomplex.errors import ValidationError
from skcomplex.experiments import calibrate
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 150.0},
    laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])

times = np.arange(0, 21.0)
values = 100 / (1 + 9 * np.exp(-0.5 * times))
try:
    calibrate(system, {'population.x': (times, values)}, {'population.x': (1, 20)})
except ValidationError as error:
    message = str(error)
message
assert 'population.x' in message
```

The message says that calibration fits model parameters, which `set_params` takes, and not the dotted path
`population.x`.
"""
    return _page('Experiments', intro, ['Experiment', 'What it does', 'What it needs'], rows, examples)


def _core_systems() -> list[type[BaseSystem]]:
    """Return the system classes of the core that can be built."""
    found = _public_classes(systems, BaseSystem)
    return sorted(found, key=lambda system: system.__name__)


def _systems_page() -> str:
    """Return the page of systems.

    It shows the system classes of the core.
    """
    rows = [
        [f'`{system.__name__}`', f'`from {systems.__name__} import {system.__name__}`', _summary(system)]
        for system in _core_systems()
    ]
    intro = """
A system is a component that holds elements, interactions, nested systems, a space, and a time. `BaseSystem` is the base
of every system. A subclass takes the parameters of its model in `__init__`, builds its components from them in
`_build_system`, and derives its capability tags from its components, which `get_tags()` returns. `System` builds one
from components passed to it directly, as the examples below do. The gallery examples build their models of every
field the same way, from these classes. The table lists the system classes of the core.
"""
    examples = """
## A compatible system

A system of random arrivals has jump laws, which `GillespieSolver` draws one event at a time.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GillespieSolver
from skcomplex.systems import System

queue = Element('queue', values={'x': 0.0})
arrive = Interaction(
    'arrive',
    roles={'target': 'queue'},
    laws=lambda s: [DynamicLaw(jumps={'arrive': {'frequency': 2.0, 'change': {s.target.x: 1}}})],
)
system = System(elements=[queue], interactions=[arrive], solver=GillespieSolver(), random_state=0).prepare()
system.form_
system.simulate(horizon=5).get_values('queue.x')[-1]
```

The system is a jump process, and with the seed 0 the queue holds 11 after five time units.

## An incompatible system

A system of a decay has rate equations, which `GillespieSolver` does not draw, so `prepare` raises a `TagError` that
names the law form.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GillespieSolver
from skcomplex.errors import TagError
from skcomplex.systems import System

tank = Element('tank', values={'x': 10.0})
decay = Interaction(
    'decay', roles={'target': 'tank'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
try:
    System(elements=[tank], interactions=[decay], solver=GillespieSolver(), random_state=0).prepare()
except TagError as error:
    message = str(error)
message
assert 'law forms rate' in message
```

The message says that `GillespieSolver` does not fit the law form `rate`. Leave the solver out and the tags choose
one that integrates rates.
"""
    facts = _facts(_family_classes(systems), 'systems')
    return _page('Systems', intro, ['System', 'Import', 'Description'], rows, f'{facts}\n\n{examples.strip()}')


def main() -> None:
    """Write the page of every kind of component into the documentation."""
    pages = {
        'elements': _elements_page,
        'interactions': _interactions_page,
        'laws': _laws_page,
        'spaces': _spaces_page,
        'solvers': _solvers_page,
        'backends': _backends_page,
        'systems': _systems_page,
        'analyses': _analyses_page,
        'experiments': _experiments_page,
    }
    for name, page in pages.items():
        with mkdocs_gen_files.open(f'{FAMILIES}/{name}.md', 'w') as file:
            file.write(page())


main()
