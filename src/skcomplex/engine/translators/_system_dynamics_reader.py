"""Read Vensim and XMILE files with PySD and translate them into system modules."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import keyword
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from pysd.translators.structures.abstract_expressions import IntegStructure, LookupsStructure
from pysd.translators.structures.abstract_model import (
    AbstractComponent,
    AbstractControlElement,
    AbstractElement,
    AbstractLookup,
    AbstractModel,
    AbstractSection,
)
from pysd.translators.vensim.vensim_file import VensimFile
from pysd.translators.xmile.xmile_file import XmileFile

from ...components.elements._element import GenericElement
from ._expressions import INTERPOLATED, _ExpressionWriter
from ._module_writer import _ModuleWriter
from ._run_settings import _RunSettings
from ._system_variables import _SystemVariables

MAIN_SECTION = 'main'
CONTROL_NAMES = ('initial_time', 'final_time', 'time_step', 'saveper')
SYSTEM_NAMES = (
    'prepare',
    'simulate',
    'system_',
    'random_state',
    'observables',
    'invariants',
    'bindings',
    'learning',
    'learning_params',
    'solver',
    'backend',
)
RESERVED_NAMES = frozenset(
    {'t', 'time', 'member', 'label', *CONTROL_NAMES, *dir(GenericElement), *SYSTEM_NAMES},
)


class _SystemDynamicsReader:
    """Reader of the abstract model that PySD parses from a model file.

    It translates the model into the source of a system module.

    Args:
        path:
            The path of the model file, named in the problems it collects.

        model:
            The abstract model PySD reads from the file.
    """

    def __init__(self, path: str | Path, model: AbstractModel) -> None:
        self.path = path
        self.model = model

    @staticmethod
    def read(path: Path, *, vensim: bool) -> AbstractModel:
        """Return the abstract model of a file, read by PySD.

        It reads with the translator of PySD for the format of the file.

        Args:
            path:
                The path of the file.

            vensim:
                Whether the file is a Vensim file, or else an XMILE file.

        Returns:
            model:
                The abstract model of the file.
        """
        reader = VensimFile(path) if vensim else XmileFile(path)
        reader.parse()
        return reader.get_abstract_model()

    @staticmethod
    def _get_ranges(section: AbstractSection) -> Mapping[str, tuple[str, ...]]:
        """Return the subscripts of every range of a section that lists them."""
        return {item.name: tuple(item.subscripts) for item in section.subscripts if isinstance(item.subscripts, list)}

    @staticmethod
    def _is_stock(element: AbstractElement) -> bool:
        """Check that a variable is a stock."""
        return any(isinstance(component.ast, IntegStructure) for component in element.components)

    def _read_range(self, elements: Sequence[AbstractElement], problems: list[str]) -> str:
        """Return the one range the stocks are subscripted over, and collect any other."""
        subscripts = {
            element.name: element.components[0].subscripts[0] for element in elements if self._is_stock(element)
        }
        ranges = {subscript for names in subscripts.values() for subscript in names}
        unsubscripted = [name for name, names in subscripts.items() if not names]
        if ranges and unsubscripted:
            problems += [
                f'{name}: an unsubscripted stock in a system with subscripted stocks' for name in unsubscripted
            ]
        if len(ranges) > 1:
            problems += [f'{name}: a stock subscripted over more than one range' for name in subscripts]
            return ''
        return next(iter(ranges), '')

    @staticmethod
    def _read_constant(element: AbstractElement, members: tuple[str, ...]) -> tuple[float, ...] | None:
        """Return the value or values of a variable that holds only numbers."""
        values: list[float] = []
        for component in element.components:
            ast = component.ast
            if isinstance(ast, np.ndarray) and ast.ndim == 1:
                values += [float(value) for value in ast]
            elif isinstance(ast, int | float | np.number):
                values.append(float(ast))
            else:
                return None
        if not element.components[0].subscripts[0]:
            return tuple(values)
        return tuple(values if len(values) == len(members) else values * len(members))

    @staticmethod
    def _read_lookup(element: AbstractElement, lookups: dict[str, LookupsStructure], problems: list[str]) -> None:
        """Keep the table of a lookup, and collect a lookup that cannot translate."""
        ast = element.components[0].ast
        if len(element.components) > 1 or not isinstance(ast, LookupsStructure):
            problems.append(f'{element.name}: a lookup that is not one table of numbers')
        elif ast.type != INTERPOLATED:
            problems.append(f'{element.name}: a lookup of the type {ast.type}')
        else:
            lookups[_SystemVariables.get_name(element.name)] = ast

    @staticmethod
    def _read_stock(element: AbstractElement, stocks: dict[str, IntegStructure], problems: list[str]) -> None:
        """Keep the integral of a stock, and collect a stock defined apart per subscript."""
        if len(element.components) > 1:
            problems.append(f'{element.name}: a stock defined apart for every subscript')
        else:
            stocks[_SystemVariables.get_name(element.name)] = element.components[0].ast

    def _read_variables(self, problems: list[str]) -> _SystemVariables:
        """Return the variables of the main section sorted by what they become."""
        main = next(section for section in self.model.sections if section.type == MAIN_SECTION)
        problems += [f'{section.name}: a macro' for section in self.model.sections if section.type != MAIN_SECTION]
        elements = [item for item in main.elements if not isinstance(item, AbstractControlElement)]
        ranges = self._get_ranges(main)
        range_name = self._read_range(elements, problems)
        members = ranges.get(range_name, ())
        if range_name and not members:
            problems.append(f'{range_name}: a subscript range that does not list its subscripts')
        constants: dict[str, tuple[float, ...]] = {}
        stocks: dict[str, IntegStructure] = {}
        auxiliaries: dict[str, Sequence[AbstractComponent]] = {}
        lookups: dict[str, LookupsStructure] = {}
        for element in elements:
            name = _SystemVariables.get_name(element.name)
            constant = self._read_constant(element, members)
            if isinstance(element.components[0], AbstractLookup):
                self._read_lookup(element, lookups, problems)
            elif self._is_stock(element):
                self._read_stock(element, stocks, problems)
            elif constant is not None:
                constants[name] = constant
            else:
                auxiliaries[name] = element.components
        return _SystemVariables(
            originals={_SystemVariables.get_name(element.name): element.name for element in elements},
            controls={
                _SystemVariables.get_name(item.name): item.components[0].ast
                for item in main.elements
                if isinstance(item, AbstractControlElement)
            },
            constants=constants,
            stocks=stocks,
            auxiliaries=auxiliaries,
            lookups=lookups,
            ranges=ranges,
            members=members,
            range_name=range_name,
        )

    def _check_subscripts(self, variables: _SystemVariables, problems: list[str]) -> None:
        """Collect the variables subscripted over another range than that of the stocks."""
        for section in self.model.sections:
            for element in section.elements:
                for component in element.components:
                    subscripts = component.subscripts[0]
                    if len(subscripts) > 1:
                        problems.append(f'{element.name}: a variable subscripted over more than one range')
                    elif subscripts and variables.get_covered(component) is None:
                        problems.append(f'{element.name}: a variable subscripted over {subscripts[0]}')

    def _check_names(self, variables: _SystemVariables, label: str, problems: list[str]) -> None:
        """Collect the names that collide, clash with the module, or are no identifiers."""
        seen: dict[str, list[str]] = {}
        for section in self.model.sections:
            for element in section.elements:
                if not isinstance(element, AbstractControlElement):
                    seen.setdefault(_SystemVariables.get_name(element.name), []).append(element.name)
        for name, originals in seen.items():
            if len(originals) > 1:
                problems.append(f'{" and ".join(originals)}: names that both become {name} in Python')
            if name in RESERVED_NAMES or not name.isidentifier() or keyword.iskeyword(name):
                problems.append(f'{originals[0]}: a name that clashes with the system module as {name}')
        if label in variables.auxiliaries:
            original = variables.originals[label]
            problems.append(f'{original}: a name that clashes with the element. Give `name` to rename it')
        if not label.isidentifier() or keyword.iskeyword(label):
            problems.append(f'{self.path}: a file that names the element {label!r}. Give `name` to rename it')

    @staticmethod
    def _read_settings(
        variables: _SystemVariables,
        expressions: _ExpressionWriter,
        problems: list[str],
    ) -> _RunSettings:
        """Return the run settings of the control section."""
        values = {}
        for name in CONTROL_NAMES:
            value = expressions.evaluate(variables.controls[name], 0)
            if value is None:
                problems.append(f'{name}: a control value not known before a run')
            values[name] = 0.0 if value is None else value
        start = values['initial_time']
        return _RunSettings(start, values['final_time'] - start, values['time_step'], values['saveper'])

    def translate(self, name: str | None, problems: list[str]) -> tuple[str, _RunSettings]:
        """Return the source of the system module of the model and its run settings.

        Args:
            name:
                The name of the element and the base of the name of its class, or `None` for the name of the file.

            problems:
                The list the constructs without a counterpart and the names that clash are added to.

        Returns:
            translation:
                The source of the system module and the run settings of the control section.
        """
        variables = self._read_variables(problems)
        stem = Path(self.path).stem
        label = name or _SystemVariables.get_name(stem)
        self._check_subscripts(variables, problems)
        self._check_names(variables, label, problems)
        expressions = _ExpressionWriter(variables, problems, set())
        settings = self._read_settings(variables, expressions, problems)
        return _ModuleWriter(variables, settings, label, stem, expressions).write(), settings
