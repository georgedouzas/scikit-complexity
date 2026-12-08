"""Write the source of a system module from the sorted variables of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pysd.translators.structures.abstract_expressions import ArithmeticStructure

from ._expressions import SAGE_MODULE, UTILITIES_MODULE, _ExpressionWriter
from ._system_variables import _SystemVariables

LINE_LENGTH = 120
INDENT = '    '
TIME_TOLERANCE = 1e-9
ELEMENTS_MODULE = 'skcomplex.core.components.elements'
INTERACTIONS_MODULE = 'skcomplex.core.components.interactions'
LAWS_MODULE = 'skcomplex.core.components.laws'
SYSTEMS_MODULE = 'skcomplex.core.systems'
TYPES_MODULE = 'skcomplex.core.types'
BASE_IMPORTS = frozenset(
    {
        (SAGE_MODULE, 'Expression'),
        (ELEMENTS_MODULE, 'Element'),
        (SYSTEMS_MODULE, 'BaseSystem'),
        (SYSTEMS_MODULE, 'System'),
        (TYPES_MODULE, 'Observable'),
    },
)
ELEMENT_CLASS = '''class {name}(Element):
    """Hold the stocks and the constants of the system, the stocks being the values its laws change.

    Args:
        label:
            The label of the element.

{arguments}
    """

    def __init__(
        self,
        label: str,
        *,
{declarations}
    ) -> None:
        """Store the label, the stocks, and the constants."""
        super().__init__(label{n_members})
{assignments}'''
FLOWS = """                FlowInteraction(
                    {name!r},
                    target={label!r},
                    flows={{
{flows}
                    }},
                ),"""
FLOW = "{indent}{name!r}: ({leaves!r}, {enters!r}, _amount__{name}),"
RATE = """                Interaction(
                    {name!r},
                    roles={{'target': {label!r}}},
                    laws=_laws__{stock},
                ),"""
GROUP = """                {name}(
                    {label!r},
{values}
                    n_members={n_members},
                ),"""
SYSTEM_CLASS = '''class {name}(BaseSystem):
    """Run the stock-and-flow system translated from the file `{stem}`.

    `simulate()` runs to the end time of the file in frames `SAVE_EVERY` apart by default.

    Args:
{arguments}
    """

    _horizon = {horizon}

    def __init__(
        self,
        *,
{declarations}
    ) -> None:
        """Store the constants, the label, and the settings."""
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            backend=backend,
        )
{assignments}

    def _build_system(self) -> System:
        """Return the element of the stocks and the constants and the interactions of the flows and rates."""
        return System(
            self.label,
            elements=[
{element}
            ],
            interactions=[
{interactions}
            ],
        )'''
STOCK_FLOW_CLASS = '''class {name}(StockFlowSystem):
    """Run the stock-and-flow system translated from the file `{stem}`.

    `simulate()` runs to the end time of the file in frames `SAVE_EVERY` apart by default.

    Args:
{arguments}
    """

    _horizon = {horizon}

    def __init__(
        self,
        *,
{declarations}
    ) -> None:
        """Store the constants, the label, and the settings."""
        super().__init__(
            element={label!r},
            label=label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            backend=backend,
        )
{assignments}

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock."""
        return {{
{stocks}
        }}

    def _get_parameters(self) -> dict[str, object]:
        """Return the constants of the file."""
        return {{
{parameters}
        }}

    def _get_flows(self) -> FlowTable:
        """Return the stock every flow leaves and enters, and the function of its amount."""
        return {{
{flows}
        }}'''
STOCK_FLOW_MODULE = 'skcomplex.systems.general.dynamics'
SOLVERS_MODULE = 'skcomplex.core.engine.solvers'
BACKENDS_MODULE = 'skcomplex.core.engine.backends'


@dataclass(frozen=True)
class _RunSettings:
    """Run settings of a model file: its start, length, and steps.

    Args:
        start:
            The time of the file at the start of a run.

        until:
            The length of a run, the end time of the file minus `start`.

        dt:
            The time step.

        save_every:
            The time between saved values.
    """

    start: float
    until: float
    dt: float
    save_every: float


class _ModuleWriter:
    """Writer of the source of a system module, one block of source per component."""

    def __init__(
        self,
        variables: _SystemVariables,
        settings: _RunSettings,
        label: str,
        stem: str,
        expressions: _ExpressionWriter,
    ) -> None:
        self.variables = variables
        self.settings = settings
        self.label = label
        self.stem = stem
        self.expressions = expressions

    @staticmethod
    def _write_return(source: str) -> str:
        """Return the return statement of a function body.

        It spans several lines when it does not fit on one.
        """
        line = f'{INDENT}return {source}'
        if len(line) <= LINE_LENGTH:
            return line
        lines = textwrap.wrap(
            source,
            width=LINE_LENGTH - 2 * len(INDENT),
            break_long_words=False,
            break_on_hyphens=False,
        )
        body = '\n'.join(f'{INDENT * 2}{item}' for item in lines)
        return f'{INDENT}return (\n{body}\n{INDENT})'

    @staticmethod
    def _write_function(signature: str, summary: str, *body: str) -> str:
        """Return the source of a function with one line of documentation."""
        return '\n'.join([f'def {signature}:', f'{INDENT}"""{summary}"""', *body])

    @staticmethod
    def _write_bindings(source: str) -> list[str]:
        """Return the lines that bind the namespace of the target and the time.

        They bind those a source reads.
        """
        lines = [f'{INDENT}s = namespace.target'] if re.search(r'\bs\b', source) else []
        return [*lines, f'{INDENT}t = namespace.t'] if re.search(r'\bt\b', source) else lines

    def _get_original(self, name: str) -> str:
        """Return a name of the file without what a docstring of the module cannot hold."""
        return self.variables.originals[name].replace('\\', '').replace('"', '').strip()

    def _get_label(self, base: str) -> str:
        """Return a label of a generated interaction that no variable of the file holds."""
        label = base
        while label in self.variables.originals:
            label = f'{label}_generated'
        return label

    def _get_class_name(self) -> str:
        """Return the name of the element class, after the label of the element."""
        return ''.join(word.capitalize() for word in self.label.split('_')) + 'Element'

    def _get_stock_values(self, name: str) -> list[float]:
        """Return the first value of a stock for every member.

        It collects a value not known before a run.
        """
        variables = self.variables
        members = range(len(variables.members) or 1)
        values = [self.expressions.evaluate(variables.stocks[name].initial, member) for member in members]
        if None in values:
            self.expressions.problems.append(f'{variables.originals[name]}: an initial value not known before a run')
        return [0.0 if value is None else value for value in values]

    def _write_choice(self, name: str) -> str:
        """Return the source of an auxiliary.

        It is a choice by the member when a component defines one member alone.
        """
        variables, expressions = self.variables, self.expressions
        components = variables.auxiliaries[name]
        if len(components) == 1:
            return expressions.write(components[0].ast, variables.originals[name])
        where = expressions.add_import(UTILITIES_MODULE, 'where')
        source = '0'
        for component in reversed(components):
            value = expressions.write(component.ast, variables.originals[name])
            for member in variables.get_covered(component) or []:
                source = f'{where}(s.member == {member}, {value}, {source})'
        return source

    def _write_helpers(self) -> list[str]:
        """Return the source of the function of every lookup and every auxiliary."""
        variables, expressions = self.variables, self.expressions
        helpers = []
        for name, table in sorted(variables.lookups.items()):
            series = expressions.add_import(UTILITIES_MODULE, 'series')
            helpers.append(
                self._write_function(
                    f'_{name}(x: Expression) -> Expression',
                    f'Return the lookup `{self._get_original(name)}`.',
                    self._write_return(f'{series}(x, {expressions.write_points(table)})'),
                ),
            )
        for name in variables.get_order_auxiliaries(expressions.problems):
            helpers.append(
                self._write_function(
                    f'_{name}(s: SimpleNamespace, t: Expression) -> Expression',
                    f'Return the auxiliary `{self._get_original(name)}`.',
                    self._write_return(self._write_choice(name)),
                ),
            )
        return helpers

    def _write_element(self) -> str:
        """Return the source of the element class.

        Its states are the stocks and its parameters the constants.
        """
        variables = self.variables
        declared = [(name, self._get_stock_values(name)[0], 'stock') for name in sorted(variables.stocks)]
        declared += [(name, variables.constants[name][0], 'constant') for name in sorted(variables.constants)]
        documented = [
            f'{INDENT * 2}{name}:\n{INDENT * 3}The {kind} `{self._get_original(name)}`.' for name, _, kind in declared
        ]
        annotation = 'float | list[float]' if variables.members else 'float'
        declarations = [f'{INDENT * 2}{name}: {annotation} = {value!r},' for name, value, _ in declared]
        assignments = [f'{INDENT * 2}self.{name} = {name}' for name, _, _ in declared]
        if variables.members:
            declarations.append(f'{INDENT * 2}member: {annotation} = 0.0,')
            assignments.append(f'{INDENT * 2}self.member = member')
            documented.append(f'{INDENT * 2}member:\n{INDENT * 3}The position of the member in the range of the file.')
            declarations.append(f'{INDENT * 2}n_members: int | None = None,')
            documented.append(
                f'{INDENT * 2}n_members:\n{INDENT * 3}The number of members, one per subscript, or `None`.',
            )
        return ELEMENT_CLASS.format(
            name=self._get_class_name(),
            arguments='\n\n'.join(documented),
            declarations='\n'.join(declarations),
            n_members=', n_members=n_members' if variables.members else '',
            assignments='\n'.join(assignments),
        )

    def _write_laws(self, stock: str) -> str:
        """Return the function of the rate law of a stock, reading its rate."""
        self.expressions.imports.update({(INTERACTIONS_MODULE, 'Interaction'), (LAWS_MODULE, 'RateLaw')})
        return self._write_function(
            f'_laws__{stock}(namespace: SimpleNamespace) -> list[RateLaw]',
            f'Return the rate law of the stock `{self._get_original(stock)}`.',
            f'{INDENT}return [RateLaw(namespace.target.{stock}, _rate__{stock}(namespace))]',
        )

    def _write_flows(self, flows: dict[str, tuple[str | None, str | None]]) -> tuple[list[str], list[str]]:
        """Return the functions of the flow amounts and the source of their interaction.

        The interaction is labelled `flows`.

        There is no interaction without flows.
        """
        functions, entries = [], []
        for name, (leaving, entering) in flows.items():
            functions.append(
                self._write_function(
                    f'_amount__{name}(s: SimpleNamespace) -> Expression',
                    f'Return the amount of the flow `{self._get_original(name)}`.',
                    f'{INDENT}return _{name}(SimpleNamespace(**vars(s), **vars(s.target)), s.t)',
                ),
            )
            entries.append(FLOW.format(indent=INDENT * 6, name=name, leaves=leaving, enters=entering))
        if not entries:
            return functions, []
        self.expressions.imports.add((STOCK_FLOW_MODULE, 'FlowInteraction'))
        interaction = FLOWS.format(name=self._get_label('flows'), label=self.label, flows='\n'.join(entries))
        return functions, [interaction]

    def _write_relaxation(self, stock: str, form: tuple[object, object, bool]) -> tuple[list[str], str, str]:
        """Return the functions, rate source, and rate label of a goal-seeking stock.

        The rate is `(goal - stock) / time` of the functions of the goal and the time.
        """
        expressions = self.expressions
        original = self.variables.originals[stock]
        goal_ast, scale_ast, is_time = form
        goal = expressions.write(goal_ast, original)
        scale = expressions.write(scale_ast, original)
        time = scale if is_time else f'1 / ({scale})'
        name = self._get_label(f'{stock}_adjustment')
        functions = [
            self._write_function(
                f'_goal__{stock}(namespace: SimpleNamespace) -> Expression',
                f'Return the goal of the stock `{self._get_original(stock)}`.',
                *self._write_bindings(goal),
                self._write_return(goal),
            ),
            self._write_function(
                f'_time__{stock}(namespace: SimpleNamespace) -> Expression',
                f'Return the adjustment time of the stock `{self._get_original(stock)}`.',
                *self._write_bindings(time),
                self._write_return(time),
            ),
            self._write_function(
                f'_rate__{stock}(namespace: SimpleNamespace) -> Expression',
                f'Return the rate that brings the stock `{self._get_original(stock)}` to its goal.',
                self._write_return(
                    f'(_goal__{stock}(namespace) - namespace.target.{stock}) / _time__{stock}(namespace)',
                ),
            ),
            self._write_function(
                f'_observed__{name}(s: SimpleNamespace) -> Expression',
                f'Return the rate that brings the stock `{self._get_original(stock)}` to its goal.',
                *([f'{INDENT}t = s.t'] if re.search(r'\bt\b', f'{goal} {time}') else []),
                self._write_return(f'(({goal}) - s.{stock}) / ({time})'),
            ),
            self._write_laws(stock),
        ]
        return functions, RATE.format(name=name, label=self.label, stock=stock), name

    def _write_rate(self, stock: str, terms: Sequence[tuple[int, object]]) -> tuple[str, str]:
        """Return the rest of the net rate of a stock, its rate law, and its interaction.

        The functions are those of what remains of the net rate and of the rate law that reads it, and the source is
        that of the interaction that returns the rate law.
        """
        expressions = self.expressions
        pieces = []
        for sign, term in terms:
            source = expressions.write(term, self.variables.originals[stock])
            operand = f'({source})' if isinstance(term, ArithmeticStructure) else source
            pieces.append(f'{"+" if sign > 0 else "-"} {operand}')
        net = ' '.join(pieces).removeprefix('+ ')
        function = self._write_function(
            f'_rate__{stock}(namespace: SimpleNamespace) -> Expression',
            f'Return what remains of the net rate of the stock `{self._get_original(stock)}`.',
            *self._write_bindings(net),
            self._write_return(net),
        )
        interaction = RATE.format(name=self._get_label(f'{stock}_rate'), label=self.label, stock=stock)
        return f'{function}\n\n\n{self._write_laws(stock)}', interaction

    def _write_observable(self, name: str, stock_flow: bool) -> str:
        """Return the source of the observable of a name.

        The observable is of the element, of the system when the flows hold the constants, or reduced over the group.
        """
        if stock_flow:
            return f'{INDENT * 2}Observable({name!r}, _observed__{name}),'
        if not self.variables.members:
            return f'{INDENT * 2}Observable({name!r}, _observed__{name}, element={self.label!r}),'
        reduction = '_member_values' if self.variables.is_per_member(name) else "'mean'"
        return f'{INDENT * 2}Observable({name!r}, _observed__{name}, group={self.label!r}, kind={reduction}),'

    def _write_observables(
        self,
        flows: Mapping[str, object],
        relaxations: Sequence[str],
        stock_flow: bool,
    ) -> tuple[list[str], str]:
        """Return the functions of the observables and the constant `OBSERVABLES`.

        In a subclass of `StockFlowSystem` the interaction of the flows holds the constants, so an observable reads the
        namespace of the system, with the stocks under the label of the element and the constants under `flows`.
        """
        variables = self.variables
        names = [name for name in sorted(variables.auxiliaries) if name not in flows and variables.is_observable(name)]
        read = 's'
        if stock_flow:
            constants = ', **vars(s.flows)' if variables.constants else ''
            read = f'SimpleNamespace(**vars(s.{self.label}){constants})'
        functions = [
            self._write_function(
                f'_observed__{name}(s: SimpleNamespace) -> Expression',
                f'Return the auxiliary `{self._get_original(name)}` at a frame.',
                f'{INDENT}return _{name}({read}, s.t)',
            )
            for name in names
        ]
        if variables.members:
            functions.append(
                self._write_function(
                    '_member_values(values: object) -> object',
                    'Return the values of the members of the group, one row per member.',
                    f'{INDENT}return values',
                ),
            )
        written = '\n'.join(self._write_observable(name, stock_flow) for name in [*names, *relaxations])
        return functions, f'OBSERVABLES = (\n{written}\n)' if written else 'OBSERVABLES = ()'

    def _get_system_name(self) -> str:
        """Return the name of the system class, after the label of the element."""
        return self._get_class_name().removesuffix('Element') + 'System'

    def _write_element_call(self) -> str:
        """Return the source of the element of the system.

        It is given the constants of the system.
        """
        variables = self.variables
        name = self._get_class_name()
        if variables.members:
            values: dict[str, str] = {stock: repr(self._get_stock_values(stock)) for stock in sorted(variables.stocks)}
            for key, value in sorted(variables.constants.items()):
                values[key] = f'list(self.{key})' if len(value) > 1 else f'self.{key}'
            values['member'] = repr([float(index) for index in range(len(variables.members))])
            listed = '\n'.join(f'{INDENT * 5}{key}={value},' for key, value in values.items())
            return GROUP.format(label=self.label, name=name, n_members=len(variables.members), values=listed)
        if not variables.constants:
            return f'{INDENT * 4}{name}({self.label!r}),'
        arguments = '\n'.join(f'{INDENT * 5}{key}=self.{key},' for key in sorted(variables.constants))
        return f'{INDENT * 4}{name}(\n{INDENT * 5}{self.label!r},\n{arguments}\n{INDENT * 4}),'

    def _write_horizon(self) -> str:
        """Return the source of the tuned horizon, the frames `SAVE_EVERY` apart up to the end time of the file.

        A saving interval that is not positive gives the end time alone, since the translator rejects it afterwards.
        """
        settings = self.settings
        if not settings.save_every > 0:
            return 'UNTIL'
        self.expressions.imports.add(('numpy', 'arange'))
        steps = round(settings.until / settings.save_every)
        if abs(steps * settings.save_every - settings.until) <= TIME_TOLERANCE * max(1.0, abs(settings.until)):
            return f'arange({steps + 1}) * SAVE_EVERY'
        self.expressions.imports.add(('numpy', 'append'))
        count = math.ceil(settings.until / settings.save_every - TIME_TOLERANCE)
        return f'append(arange({count}) * SAVE_EVERY, UNTIL)'

    def _write_settings_declarations(self) -> list[str]:
        """Return the declarations of the label and the settings of the system."""
        self.expressions.imports.update(
            {
                (SOLVERS_MODULE, 'BaseSolver'),
                (BACKENDS_MODULE, 'BaseBackend'),
                ('numpy.random', 'Generator'),
            },
        )
        return [
            f"{INDENT * 2}label: str = 'system',",
            f'{INDENT * 2}random_state: int | Generator | None = None,',
            f'{INDENT * 2}observables: Sequence[Observable] = OBSERVABLES,',
            f'{INDENT * 2}invariants: Mapping[str, float] | None = None,',
            f'{INDENT * 2}bindings: Mapping[str, tuple[str, str]] | None = None,',
            f'{INDENT * 2}learning: str | None = None,',
            f'{INDENT * 2}learning_params: Mapping[str, object] | None = None,',
            f"{INDENT * 2}solver: BaseSolver | str = 'auto',",
            f"{INDENT * 2}backend: BaseBackend | str = 'auto',",
        ]

    @staticmethod
    def _write_settings_documentation() -> list[str]:
        """Return the entries of the label and the settings of the system in its docstring."""
        entries = {
            'label': 'The label of the system, which names it when it is nested in another one.',
            'random_state': 'The seed or the generator of the random numbers, or `None` for fresh entropy.',
            'observables': 'The observables recorded at every frame, the auxiliaries of the file.',
            'invariants': 'The tolerance of each observable that must stay constant, or `None` for none.',
            'bindings': 'The system variable and the role of data variables, or `None` to bind them by name.',
            'learning': "What `prepare` learns from the history of its data, `None`, `'run'`, or `'nudging'`.",
            'learning_params': 'The settings of the learning option, or `None` for its defaults.',
            'solver': "The solver of the problem, or `'auto'` for the one the system chooses.",
            'backend': "The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.",
        }
        return [f'{INDENT * 2}{name}:\n{INDENT * 3}{text}' for name, text in entries.items()]

    def _write_system(self, interactions: Sequence[str]) -> str:
        """Return the source of the system class.

        Its parameters are the constants of the file.
        """
        variables = self.variables
        declared = []
        for key, value in sorted(variables.constants.items()):
            declared.append((key, f'tuple[float, ...] = {value!r}' if len(value) > 1 else f'float = {value[0]!r}'))
        documented = [
            f'{INDENT * 2}{key}:\n{INDENT * 3}The constant `{self._get_original(key)}`.' for key, _ in declared
        ]
        declarations = [f'{INDENT * 2}{key}: {annotation},' for key, annotation in declared]
        declarations += self._write_settings_declarations()
        documented += self._write_settings_documentation()
        return SYSTEM_CLASS.format(
            horizon=self._write_horizon(),
            name=self._get_system_name(),
            stem=self.stem,
            arguments='\n\n'.join(documented),
            declarations='\n'.join(declarations),
            assignments='\n'.join(f'{INDENT * 2}self.{key} = {key}' for key, _ in declared),
            element=self._write_element_call(),
            interactions='\n'.join(interactions),
        )

    def _write_stock_flow_system(self, flows: dict[str, tuple[str | None, str | None]]) -> str:
        """Return the source of a subclass of `StockFlowSystem`.

        Its parameters are the constants of the file, and its flows read the functions of their amounts.
        """
        variables = self.variables
        documented = [
            f'{INDENT * 2}{key}:\n{INDENT * 3}The constant `{self._get_original(key)}`.'
            for key in sorted(variables.constants)
        ]
        constants = sorted(variables.constants.items())
        declarations = [f'{INDENT * 2}{key}: float = {value[0]!r},' for key, value in constants]
        declarations += self._write_settings_declarations()
        documented += self._write_settings_documentation()
        stocks = '\n'.join(
            f'{INDENT * 3}{name!r}: {self._get_stock_values(name)[0]!r},' for name in sorted(variables.stocks)
        )
        rows = [
            f'{INDENT * 3}{name!r}: ({leaving!r}, {entering!r}, _amount__{name}),'
            for name, (leaving, entering) in flows.items()
        ]
        return STOCK_FLOW_CLASS.format(
            horizon=self._write_horizon(),
            name=self._get_system_name(),
            stem=self.stem,
            arguments='\n\n'.join(documented),
            declarations='\n'.join(declarations),
            assignments='\n'.join(f'{INDENT * 2}self.{key} = {key}' for key in sorted(variables.constants)),
            label=self.label,
            stocks=stocks,
            parameters='\n'.join(f'{INDENT * 3}{key!r}: self.{key},' for key in sorted(variables.constants)),
            flows='\n'.join(rows),
        )

    @staticmethod
    def _write_import(module: str, names: Sequence[str]) -> str:
        """Return the import of names of a module.

        It spans several lines when it does not fit on one.
        """
        line = f'from {module} import {", ".join(names)}'
        if len(line) <= LINE_LENGTH:
            return line
        listed = '\n'.join(f'{INDENT}{name},' for name in names)
        return f'from {module} import (\n{listed}\n)'

    def _write_imports(self) -> str:
        """Return the import block of the module.

        The standard library comes first and the library last.
        """
        modules: dict[str, list[str]] = {}
        for module, name in self.expressions.imports:
            modules.setdefault(module, []).append(name)
        sage = ', '.join(sorted(modules.pop(SAGE_MODULE)))
        library = '\n'.join(self._write_import(module, sorted(names)) for module, names in sorted(modules.items()))
        standard = 'from collections.abc import Mapping, Sequence\nfrom types import SimpleNamespace'
        return f'{standard}\n\nfrom sage.all__sagemath_symbolics import {sage}\n\n{library}'

    def write(self) -> str:
        """Return the source of the module of the system."""
        self.expressions.imports |= BASE_IMPORTS
        variables, settings = self.variables, self.settings
        flows = variables.get_flows()
        helpers = self._write_helpers()
        amounts, interactions = self._write_flows(flows)
        rates, relaxations = [], []
        for stock in sorted(variables.stocks):
            terms = variables.get_remaining_terms(stock, flows)
            form = variables.get_goal_seeking(stock, terms)
            if form is not None:
                functions, interaction, name = self._write_relaxation(stock, form)
                rates += functions
                relaxations.append(name)
                interactions.append(interaction)
            elif terms:
                function, interaction = self._write_rate(stock, terms)
                rates.append(function)
                interactions.append(interaction)
        stock_flow = bool(flows) and not rates and not variables.members
        observed, observables = self._write_observables(flows, relaxations, stock_flow)
        if stock_flow:
            imports = self.expressions.imports
            imports -= BASE_IMPORTS - {(SAGE_MODULE, 'Expression'), (TYPES_MODULE, 'Observable')}
            imports -= {(STOCK_FLOW_MODULE, 'FlowInteraction')}
            imports |= {(STOCK_FLOW_MODULE, 'StockFlowSystem'), (f'{STOCK_FLOW_MODULE}.types', 'FlowTable')}
            blocks = [*helpers, *amounts, *observed, observables, self._write_stock_flow_system(flows)]
        else:
            blocks = [
                *helpers,
                self._write_element(),
                *amounts,
                *rates,
                *observed,
                observables,
                self._write_system(interactions),
            ]
        constants = (
            f'START = {settings.start!r}\nUNTIL = {settings.until!r}\n'
            f'DT = {settings.dt!r}\nSAVE_EVERY = {settings.save_every!r}'
        )
        header = f'"""Define the stock-and-flow system translated from the file `{self.stem}`."""'
        return f'{header}\n\n{self._write_imports()}\n\n{constants}\n\n\n' + '\n\n\n'.join(blocks) + '\n'
