"""Rewrite the laws of interactions from the namespace of their roles to paths read with `get_value`.

The change `unify-components-as-systems` makes laws name the values they read by path. This script rewrites, in place,
the hook `_prepare(self, s)` of an interaction class and the function a one-off interaction gives as `laws=`. A value
of a role, `s.<role>.<value>`, reads `s.get_value(f'{self.<role>}.<value>')` in a class and
`s.get_value('<label>.<value>')` in a one-off interaction. A role read whole, as `edge` takes it, reads
`s.get_value(self.<role>)`, a constant `s.<name>` reads `s.get_value('<name>')`, and the time `s.t` reads
`s.get_value('time')`. The positions of a cell stay as they are. The mode `drop` also drops `roles` of a one-off
interaction whose laws read only paths, naming a group by its label in `PerMember`, and the mode `cells` also reads a
position of a cell as `s.get_value('<group>.<value>', at='<position>')` and replaces `among`, `along`, `along_params`,
and `within` by a space view. A function the script cannot
rewrite whole, such as one that passes the namespace to a function of another module, stays as it is and is listed in
the report, with the reason. Run it from the root of the repository:

    python openspec/scripts/migrate_laws.py report docs/examples tests
    python openspec/scripts/migrate_laws.py rewrite docs/examples tests
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

MIN_ARGUMENTS = 3
MODES = ('rewrite', 'report', 'drop', 'cells')
SUFFIXES = ('.py', '.md')
BLOCK_SEPARATOR = '\n# migrate-laws block\n'
FENCE = re.compile(r'^```python[^\n]*\n(?P<code>.*?)^```', re.MULTILINE | re.DOTALL)
TIME = 't'
HOOK = '_prepare'
COMPONENT_ROOTS = frozenset({'Interaction', 'BaseInteraction', 'GenericInteraction'})
POSITIONS = frozenset(
    {
        'source',
        'target',
        'edge',
        'first',
        'second',
        'member',
        'others',
        'members',
        'created',
        'hyperedge',
        'i',
        'j',
        'k',
    },
)
CELL_ARGUMENTS = ('among', 'along', 'within')
CREATED = frozenset({'created'})
CELL_NAMES = frozenset({'edge', 'hyperedge'})
EXPRESSION = '\x00'
GETATTR_ARGUMENTS = 2
KEPT_CALLS = frozenset({'_prepare', '_get_constant_symbol', '_get_member'})
LINE_WIDTH = 120
PROMPT_WIDTH = 4
SHORT_CALL = 30
DERIVATIVE = re.compile(r"(\w+)\.get_value\('([^']+)'\)\.diff\(\1\.get_value\('time'\)(?:, (\d+))?\)")
OPENING = frozenset({'(', '[', '{'})
CLOSING = frozenset({')', ']', '}'})
OPERATORS = frozenset({'+', '-', '*', '/', '@', 'and', 'or', 'if', 'else', 'for'})


@dataclass
class _Class:
    """What the script knows of a class: its bases, its roles, and its other arguments."""

    bases: list[str]
    roles: set[str] = field(default_factory=set)
    variadic: set[str] = field(default_factory=set)
    arguments: set[str] = field(default_factory=set)


@dataclass
class _Report:
    """The functions left as they were, each with its reason."""

    entries: list[tuple[str, int, str, str]] = field(default_factory=list)

    def add(self, path: Path, line: int, name: str, reason: str) -> None:
        """Add a function left as it was."""
        self.entries.append((str(path), line, name, reason))


@dataclass
class _OneOff:
    """The law function of a one-off interaction, the roles it binds, and its edits."""

    target: ast.AST
    roles: dict[str, str | None]
    positions: dict[str, str] | None
    edits: list[tuple[int, int, str]] = field(default_factory=list)
    helpers: set[str] = field(default_factory=set)
    calls: Counter[str] = field(default_factory=Counter)
    constants: frozenset[str] = frozenset()


@dataclass
class _Module:
    """A module under rewrite, with what the script knows of every module."""

    path: Path
    code: str
    tree: ast.Module
    report: _Report
    classes: dict[str, _Class]
    shared: frozenset[str]
    offsets: list[int] = field(default_factory=list)
    drop: bool = False
    cells: bool = False
    needs_cells: bool = False


def _get_offsets(code: str) -> list[int]:
    """Return the character offset of the start of every line of a code."""
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _get_span(code: str, offsets: list[int], node: ast.AST) -> tuple[int, int]:
    """Return the character span of a node, whose columns count bytes of UTF-8."""
    lines = code.splitlines(keepends=True)

    def locate(line: int, column: int) -> int:
        return offsets[line - 1] + len(lines[line - 1].encode()[:column].decode())

    return locate(node.lineno, node.col_offset), locate(node.end_lineno or 0, node.end_col_offset or 0)


def _is_role(annotation: ast.expr | None) -> tuple[bool, bool]:
    """Return whether an annotation marks a role, and whether the role holds several labels."""
    if annotation is None:
        return False, False
    text = ast.unparse(annotation)
    if 'Role' not in text:
        return False, False
    return True, any(token in text for token in ('tuple[', 'list[', 'Sequence[', '...'))


def _get_code(path: Path) -> str:
    """Return the code of a file, the Python blocks of a Markdown page joined."""
    text = path.read_text()
    if path.suffix != '.md':
        return text
    return BLOCK_SEPARATOR.join(block.group('code') for block in FENCE.finditer(text))


def index_classes(files: list[Path]) -> dict[str, _Class]:
    """Return what every class of the files declares, by name."""
    classes: dict[str, _Class] = {}
    for path in files:
        try:
            tree = ast.parse(_get_code(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            known = _Class([ast.unparse(base).split('.')[-1] for base in node.bases])
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == '__init__':
                    for argument in [*item.args.args[1:], *item.args.kwonlyargs]:
                        role, variadic = _is_role(argument.annotation)
                        (known.roles if role else known.arguments).add(argument.arg)
                        if variadic:
                            known.variadic.add(argument.arg)
            classes.setdefault(node.name, known)
    for path in files:
        _add_listed_roles(path, classes)
    return classes


def _add_listed_roles(path: Path, classes: dict[str, _Class]) -> None:
    """Mark as variadic a role that a call of its class gives a list or a tuple of labels."""
    try:
        tree = ast.parse(_get_code(path))
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        known = classes.get(ast.unparse(node.func).split('.')[-1])
        if known is None:
            continue
        for keyword in node.keywords:
            if keyword.arg in known.roles and isinstance(keyword.value, ast.List | ast.Tuple | ast.ListComp):
                known.variadic.add(keyword.arg)


def _get_inherited(name: str, classes: dict[str, _Class], seen: frozenset[str] = frozenset()) -> _Class | None:
    """Return the roles and arguments of a class with those of its bases, or `None` for no interaction."""
    if name in COMPONENT_ROOTS:
        return _Class([])
    known = classes.get(name)
    if known is None or name in seen:
        return None
    merged: _Class | None = None
    for base in known.bases:
        inherited = _get_inherited(base, classes, seen | {name})
        if inherited is not None:
            merged = merged or _Class([])
            merged.roles |= inherited.roles
            merged.variadic |= inherited.variadic
            merged.arguments |= inherited.arguments
    if merged is None:
        return None
    merged.roles |= known.roles
    merged.variadic |= known.variadic
    merged.arguments |= known.arguments
    return merged


class _LawRewriter:
    """Rewrite the reads of one law function, or tell why it cannot."""

    def __init__(
        self,
        module: _Module,
        parameter: str,
        *,
        roles: dict[str, str | None],
        variadic: set[str],
        helpers: frozenset[str] = frozenset(),
        positions: dict[str, str] | None = None,
        constants: frozenset[str] = frozenset(),
    ) -> None:
        self.code = module.code
        self.offsets = module.offsets
        self.parameter = parameter
        self.names = {parameter}
        self.helpers = helpers
        self.called: dict[str, int] = {}
        self.calls: Counter[str] = Counter()
        self.roles = roles
        self.positions = positions or {}
        self.constants = constants
        self.variadic = variadic
        self.edits: list[tuple[int, int, str]] = []
        self.reason: str | None = None

    def _get_path(self, role: str, name: str) -> str:
        """Return the source of the path of a value of a role."""
        label = self.roles[role]
        if label is None:
            return f"f'{{self.{role}}}.{name}'"
        if label.startswith(EXPRESSION):
            return f"f'{{{label[1:]}}}.{name}'"
        return repr(f'{label}.{name}')

    def _read(self, node: ast.Attribute, text: str) -> None:
        """Replace a node by a read of the view."""
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        start, end = _get_span(self.code, self.offsets, node)
        self.edits.append((start, end, f'{ast.unparse(root)}.get_value({text})'))

    def _is_root(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id in self.names

    def _find_aliases(self, body: ast.AST) -> set[int]:
        """Add the names bound to the namespace, such as `s = context`, and return the ids of their values."""
        bound: set[int] = set()
        changed = True
        while changed:
            changed = False
            for node in ast.walk(body):
                if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                    continue
                pairs = [(node.targets[0], node.value)]
                if isinstance(node.targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple):
                    pairs = list(zip(node.targets[0].elts, node.value.elts, strict=False))
                for target, value in pairs:
                    if isinstance(target, ast.Name) and self._is_root(value):
                        bound.add(id(value))
                        if target.id not in self.names:
                            self.names.add(target.id)
                            changed = True
        return bound

    def run(self, body: ast.AST) -> None:
        """Collect the edits of the body, or the reason the body is left as it is."""
        parents = {id(child): node for node in ast.walk(body) for child in ast.iter_child_nodes(node)}
        bound = self._find_aliases(body)
        tuples = {id(item) for item in self._get_bound_tuples(body)}
        for node in ast.walk(body):
            if self.reason is not None:
                return
            if not self._is_root(node) or not isinstance(node, ast.Name):
                continue
            if id(node) in bound or isinstance(node.ctx, ast.Store):
                continue
            parent = parents.get(id(node))
            if isinstance(parent, ast.Tuple) and id(parent) in tuples:
                continue
            if isinstance(parent, ast.Call) and self._is_helper_call(parent, node):
                continue
            if isinstance(parent, ast.Call) and self._rewrite_getattr(parent, node, parents):
                continue
            if isinstance(parent, ast.Attribute) and parent.value is node:
                self._rewrite_attribute(parent, parents)
                continue
            if not self._is_kept_use(parent):
                self.reason = f'passes the namespace `{self.parameter}` on'

    def _is_kept_use(self, parent: ast.AST | None) -> bool:
        """Return whether a use of the namespace stays, as a parameter, a kept call, or the target of a law."""
        if isinstance(parent, ast.Call):
            return self._is_kept_call(parent)
        if isinstance(parent, ast.keyword):
            return parent.arg == 'target'
        return isinstance(parent, ast.arguments | ast.Lambda | ast.FunctionDef)

    def _get_bound_tuples(self, body: ast.AST) -> list[ast.Tuple]:
        """Return the tuples of values of tuple assignments."""
        return [
            node.value
            for node in ast.walk(body)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Tuple)
            and isinstance(node.targets[0], ast.Tuple)
        ]

    def _is_helper_call(self, call: ast.Call, node: ast.Name) -> bool:
        """Return whether a call passes the namespace to a helper method of the class, and note its position."""
        key = _get_helper_key(call.func)
        if key not in self.helpers or node not in call.args:
            return False
        self.called[key] = call.args.index(node)
        self.calls[key] += 1
        return True

    def _rewrite_getattr(self, call: ast.Call, node: ast.Name, parents: dict[int, ast.AST]) -> bool:
        """Rewrite `getattr(s, name)` into a read of the view, and `getattr(s, name).<value>` into one path."""
        if not self._is_getattr(call, node):
            return False
        name = call.args[1]
        if isinstance(name, ast.Constant) and name.value == TIME:
            text = repr('time')
        else:
            text = repr(name.value) if isinstance(name, ast.Constant) else ast.unparse(name)
        target: ast.AST = call
        outer = parents.get(id(call))
        quoted = "'" in text or '"' in text
        if isinstance(outer, ast.Attribute) and outer.value is call and not isinstance(name, ast.Constant):
            text, target = (text, call) if quoted else (f"f'{{{text}}}.{outer.attr}'", outer)
        start, end = _get_span(self.code, self.offsets, target)
        self.edits.append((start, end, f'{node.id}.get_value({text})'))
        return True

    @staticmethod
    def _is_getattr(call: ast.Call, node: ast.AST) -> bool:
        """Return whether a call is `getattr(<node>, <name>)`, with no default."""
        named = isinstance(call.func, ast.Name) and call.func.id == 'getattr'
        return named and len(call.args) == GETATTR_ARGUMENTS and not call.keywords and call.args[0] is node

    def _is_kept_call(self, call: ast.Call) -> bool:
        """Return whether a call takes the namespace and stays, such as `super()._prepare(s)`."""
        return isinstance(call.func, ast.Attribute) and call.func.attr in KEPT_CALLS

    def _rewrite_bound(self, node: ast.Attribute, parents: dict[int, ast.AST]) -> None:
        """Rewrite a read of a role or of a position of a cell, whole or of one value."""
        name = node.attr
        parent = parents.get(id(node))
        if isinstance(parent, ast.Call) and self._is_getattr(parent, node) and name in self.roles:
            label = self.roles[name]
            prefix = f'{{self.{name}}}' if label is None else label
            prefix = f'{{{label[1:]}}}' if label is not None and label.startswith(EXPRESSION) else prefix
            value_name = parent.args[1]
            suffix = str(value_name.value) if isinstance(value_name, ast.Constant) else f'{{{ast.unparse(value_name)}}}'
            if name not in self.variadic and "'" not in suffix and '"' not in suffix:
                start, end = _get_span(self.code, self.offsets, parent)
                root = cast(ast.Name, node.value)
                self.edits.append((start, end, f"{root.id}.get_value(f'{prefix}.{suffix}')"))
                return
        value = parent.attr if isinstance(parent, ast.Attribute) and parent.value is node else None
        read = cast(ast.Attribute, parent) if value is not None else node
        if name in self.roles and name in self.variadic:
            self.reason = f'reads the variadic role `{name}`'
        elif name in self.roles and value is not None:
            self._read(read, self._get_path(name, value))
        elif name in self.roles:
            label = self.roles[name]
            whole = label[1:] if label is not None and label.startswith(EXPRESSION) else repr(label)
            self._read(node, f'self.{name}' if label is None else whole)
        else:
            group = self.positions[name]
            if group.startswith(EXPRESSION):
                path = group[1:] if value is None else f"f'{{{group[1:]}}}.{value}'"
            else:
                path = repr(group if value is None else f'{group}.{value}')
            self._read(read, f'{path}, at={name!r}')

    def _rewrite_attribute(self, node: ast.Attribute, parents: dict[int, ast.AST]) -> None:
        """Rewrite `s.<name>` or `s.<role>.<value>`."""
        name = node.attr
        if name == 'get_value':
            return
        if name == TIME:
            self._read(node, repr('time'))
            return
        if name in self.roles or name in self.positions:
            self._rewrite_bound(node, parents)
            return
        if name in POSITIONS and name not in self.constants:
            self.reason = f'reads the position `{name}` of a cell'
            return
        if name.startswith('_'):
            self.reason = f'reads the private name `{name}`'
            return
        parent = parents.get(id(node))
        if isinstance(parent, ast.Call) and parent.func is node:
            self.reason = f'calls `{self.parameter}.{name}`'
            return
        self._read(node, repr(name))


def _get_parameter(function: ast.FunctionDef | ast.Lambda, method: bool) -> str | None:
    """Return the name of the namespace parameter of a law function."""
    arguments = function.args.args[1:] if method else function.args.args
    return arguments[0].arg if arguments else None


def _uses_cells(node: ast.ClassDef) -> bool:
    """Return whether the code of a class names `among`, `along`, or `within`, as a keyword or an attribute."""
    names = {
        item.arg if isinstance(item, ast.keyword | ast.arg) else getattr(item, 'attr', None)
        for item in ast.walk(node)
        if isinstance(item, ast.keyword | ast.arg | ast.Attribute)
    }
    return bool(names & set(CELL_ARGUMENTS))


def _get_class_edits(module: _Module) -> list[tuple[int, int, str]]:
    """Return the edits of the hooks `_prepare` of the interaction classes of a module."""
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(module.tree):
        if not isinstance(node, ast.ClassDef):
            continue
        known = _get_inherited(node.name, module.classes)
        methods = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
        hook = methods.get(HOOK)
        if known is None or hook is None or _get_parameter(hook, method=True) is None:
            continue
        if _uses_cells(node):
            known = _Class([], known.roles - POSITIONS, known.variadic, known.arguments)
        found, reason = _rewrite_hook(module, known, methods)
        if reason is None:
            edits.extend(found)
        else:
            module.report.add(module.path, hook.lineno, f'{node.name}.{HOOK}', reason)
    return edits


def _rewrite_hook(
    module: _Module,
    known: _Class,
    methods: dict[str, ast.FunctionDef],
) -> tuple[list[tuple[int, int, str]], str | None]:
    """Return the edits of a hook and the helper methods it passes the namespace to, or the reason it stays."""
    helpers = frozenset(name for name in methods if name not in {HOOK, '__init__'})
    pending = [(methods[HOOK], str(_get_parameter(methods[HOOK], method=True)))]
    done: set[str] = set()
    found: list[tuple[int, int, str]] = []
    while pending:
        method, name = pending.pop()
        done.add(method.name)
        rewriter = _LawRewriter(
            module,
            name,
            roles=dict.fromkeys(known.roles),
            variadic=known.variadic,
            helpers=helpers,
            constants=frozenset(known.arguments - known.roles),
        )
        rewriter.run(method)
        if rewriter.reason is not None:
            return [], f'{rewriter.reason} in {method.name}'
        found.extend(rewriter.edits)
        if any('{self.' in text or '(self.' in text for *_, text in rewriter.edits):
            found.extend(_get_unstatic(module, method))
        for called, position in rewriter.called.items():
            if _is_called_elsewhere(module, called):
                return [], f'passes the namespace to `{called}`, which other code calls too'
            static = any(ast.unparse(item) == 'staticmethod' for item in methods[called].decorator_list)
            arguments = methods[called].args.args[0 if static else 1 :]
            if called not in done and position < len(arguments):
                pending.append((methods[called], arguments[position].arg))
    return found, None


def _is_called_elsewhere(module: _Module, name: str) -> bool:
    """Return whether code of a module reads a method other than through `self`."""
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == name
        and not (isinstance(node.value, ast.Name) and node.value.id == 'self')
        for node in ast.walk(module.tree)
    )


def _get_unstatic(module: _Module, method: ast.FunctionDef) -> list[tuple[int, int, str]]:
    """Return the edits that turn a static method into a method of the instance, which reads its roles."""
    decorator = next((item for item in method.decorator_list if ast.unparse(item) == 'staticmethod'), None)
    if decorator is None:
        return []
    start, end = _get_span(module.code, module.offsets, decorator)
    line_end = module.code.index('\n', end) + 1
    line_start = module.code.rindex('\n', 0, start) + 1
    first = method.args.args[0] if method.args.args else None
    if first is None:
        return []
    at = _get_span(module.code, module.offsets, first)[0]
    return [(line_start, line_end, ''), (at, at, 'self, ')]


def _get_roles_of(module: _Module, call: ast.Call) -> dict[str, str] | None:
    """Return the labels `roles=` of a call binds, or `None` when they are not known.

    A label is a literal string, or for laws written inline as a lambda, a name or an attribute of a name that the
    scope around the call binds once and outside any loop, kept as its source after `EXPRESSION`, since the lambda
    reads the name when it runs.
    """
    laws = next((item.value for item in call.keywords if item.arg == 'laws'), None)
    for keyword in call.keywords:
        if keyword.arg == 'roles':
            if not isinstance(keyword.value, ast.Dict):
                return None
            roles: dict[str, str] = {}
            for key, value in zip(keyword.value.keys, keyword.value.values, strict=True):
                if not isinstance(key, ast.Constant):
                    return None
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    roles[str(key.value)] = value.value
                elif isinstance(laws, ast.Lambda) and _is_stable(module, call, value):
                    roles[str(key.value)] = EXPRESSION + ast.unparse(value)
                else:
                    return None
            return roles
    return {}


def _is_stable(module: _Module, call: ast.Call, value: ast.expr) -> bool:
    """Return whether an expression names a value bound once in the scope of a call and outside any loop."""
    base = value
    while isinstance(base, ast.Attribute):
        base = base.value
    scope = _get_scope(module, call)
    if not isinstance(base, ast.Name) or scope is None:
        return False
    loops = (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    looped = any(
        isinstance(node, loops) and node.lineno <= call.lineno <= (node.end_lineno or 0) for node in _walk_scope(scope)
    )
    arguments = scope.args if isinstance(scope, ast.FunctionDef) else None
    given = {item.arg for item in [*arguments.args, *arguments.kwonlyargs]} if arguments is not None else set()
    stores = sum(
        isinstance(node, ast.Name) and node.id == base.id and isinstance(node.ctx, ast.Store)
        for node in _walk_scope(scope)
    )
    return not looped and stores + (base.id in given) == 1


def _get_list_edits(module: _Module) -> list[tuple[int, int, str]]:
    """Return the edits that turn a literal list of laws into a function of the view that returns it."""
    if not module.cells:
        return []
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(module.tree):
        if not (isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] == 'Interaction'):
            continue
        laws = next((item.value for item in node.keywords if item.arg == 'laws'), None)
        names = {item.id for item in ast.walk(laws) if isinstance(item, ast.Name)} if laws is not None else set()
        if isinstance(laws, ast.List) and laws.elts and 's' not in names:
            start = _get_span(module.code, module.offsets, laws)[0]
            edits.append((start, start, 'lambda s: '))
    return edits


def _get_element_edits(module: _Module) -> list[tuple[int, int, str]]:
    """Return the edits that replace the literal `on` of an element and its space by a view of the cells."""
    if not module.cells:
        return []
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(module.tree):
        if not isinstance(node, ast.Call) or not ast.unparse(node.func).endswith(('Element', '__init__')):
            continue
        keywords = {item.arg: item for item in node.keywords}
        on, space = keywords.get('on'), keywords.get('space')
        literal = on is not None and isinstance(on.value, ast.Constant) and isinstance(on.value.value, str)
        named = space is not None and isinstance(space.value, ast.Name | ast.Attribute)
        if not (literal and named and on is not None and space is not None) or on.value.value == 'sites':
            continue
        items = sorted([*node.args, *node.keywords], key=lambda item: (item.lineno, item.col_offset))
        view = f'space={ast.unparse(space.value)}.get_cells({on.value.value!r})'
        edits.append((*_get_span(module.code, module.offsets, space), view))
        start = _get_span(module.code, module.offsets, items[items.index(on) - 1])[1]
        edits.append((start, _get_span(module.code, module.offsets, on)[1], ''))
    return edits


def _get_one_off_edits(module: _Module) -> list[tuple[int, int, str]]:
    """Return the edits of the law functions of one-off interactions."""
    functions = {node.name: node for node in module.tree.body if isinstance(node, ast.FunctionDef)}
    uses = Counter(
        node.id for node in ast.walk(module.tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    )
    results: list[_OneOff] = []
    for node in ast.walk(module.tree):
        if not (isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] == 'Interaction'):
            continue
        result = _get_one_off(module, node, functions, uses)
        if result is not None:
            results.append(result)
    return _get_agreed_edits(module, results)


def _get_one_off(
    module: _Module,
    node: ast.Call,
    functions: dict[str, ast.FunctionDef],
    uses: Counter[str],
) -> _OneOff | None:
    """Return the edits of the law function of one one-off interaction, or `None` when it stays.

    The roles go when the laws name every group they bind, and a role of a position, such as `created`, goes when the
    interaction runs on a view of cells, whose laws read the group at that position.
    """
    target, roles = _get_law_function(module, node, functions, uses)
    method = isinstance(target, ast.FunctionDef) and bool(target.args.args) and target.args.args[0].arg == 'self'
    parameter = None if target is None else _get_parameter(target, method=method)
    if target is None or roles is None or parameter is None:
        return None
    cells = any(keyword.arg in CELL_ARGUMENTS for keyword in node.keywords)
    kept = {name: label for name, label in roles.items() if name not in (POSITIONS if cells else CREATED)}
    view = _get_cell_view(module, node, roles) if module.cells and cells else None
    if module.cells and cells and view is None:
        module.report.add(
            module.path,
            node.lineno,
            'Interaction',
            'runs on cells of a space the script cannot name',
        )
    positions = dict.fromkeys(set(POSITIONS) - CELL_NAMES, view[0]) if view is not None else None
    if positions is not None:
        positions.update({name: label for name, label in roles.items() if name in POSITIONS})
    given = next((item.value for item in node.keywords if item.arg == 'constants'), None)
    keys = given.keys if isinstance(given, ast.Dict) else []
    names = frozenset(key.value for key in keys if isinstance(key, ast.Constant) and isinstance(key.value, str))
    result = _OneOff(target, roles=dict(kept), positions=positions, constants=names)
    if isinstance(target, ast.FunctionDef):
        result.helpers.add(target.name)
        result.calls[target.name] += 1
    reason = _rewrite_one_off(module, node, parameter, result)
    if reason is not None:
        module.report.add(module.path, target.lineno, getattr(target, 'name', 'lambda'), reason)
        return None
    if view is not None:
        result.edits.extend(_get_view_edits(module, node, view[1]))
    source = ast.unparse(target) + ''.join(text for *_, text in result.edits)
    named = all(f"'{label}" in source or f'"{label}' in source for label in roles.values())
    given = next((item.value for item in node.keywords if item.arg == 'constants'), None)
    written = (given is None or isinstance(given, ast.Dict)) and all(item.arg is not None for item in node.keywords)
    on_view = any(item.arg == 'space' for item in node.keywords) and set(roles) == CREATED
    by_position = view is not None and not kept
    if module.drop and named and written and ((not cells and (kept == roles or on_view)) or by_position):
        result.edits.extend(_get_dropped_roles(module, node, roles))
    return result


def _get_enclosing_methods(module: _Module, call: ast.Call) -> dict[str, ast.FunctionDef]:
    """Return the methods of the innermost class that holds a call and is no interaction, or none."""
    found: dict[str, ast.FunctionDef] = {}
    line = 0
    for node in ast.walk(module.tree):
        inside = isinstance(node, ast.ClassDef) and node.lineno <= call.lineno <= (node.end_lineno or 0)
        if inside and node.lineno >= line and _get_inherited(node.name, module.classes) is None:
            line = node.lineno
            found = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
    return found


def _rewrite_one_off(module: _Module, call: ast.Call, parameter: str, result: _OneOff) -> str | None:
    """Rewrite the law function of a one-off interaction and the helper methods it passes the view to.

    Returns:
        reason:
            The reason the function stays, or `None`.
    """
    methods = _get_enclosing_methods(module, call)
    table = _get_helper_table(module, methods)
    helpers = frozenset(table)
    pending: list[tuple[ast.AST, str]] = [(result.target, parameter)]
    while pending:
        function, name = pending.pop()
        rewriter = _LawRewriter(
            module,
            name,
            roles=dict(result.roles),
            variadic=set(),
            helpers=helpers,
            positions=result.positions,
            constants=result.constants,
        )
        rewriter.run(function)
        if rewriter.reason is not None:
            where = getattr(function, 'name', None)
            return rewriter.reason if function is result.target else f'{rewriter.reason} in {where}'
        result.edits.extend(rewriter.edits)
        result.calls.update(rewriter.calls)
        for called, position in rewriter.called.items():
            method, skip = table[called]
            arguments = method.args.args[skip:]
            elsewhere = called in methods and _is_called_elsewhere(module, called)
            if position >= len(arguments) or elsewhere:
                return f'passes the namespace to `{called}`, which other code calls too'
            if called not in result.helpers:
                result.helpers.add(called)
                pending.append((method, arguments[position].arg))
    return None


def _get_helper_key(func: ast.expr) -> str:
    """Return the name a helper call goes by: `<method>` for `self.<method>`, or the source of the callee."""
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == 'self':
        return func.attr
    return ast.unparse(func)


def _get_helper_table(
    module: _Module,
    methods: dict[str, ast.FunctionDef],
) -> dict[str, tuple[ast.FunctionDef, int]]:
    """Return the helpers a one-off law may pass the view to, and the number of their arguments to skip.

    They are the methods of the class around it, the functions of the module, and the static methods of its classes.
    """
    static = 'staticmethod'
    table: dict[str, tuple[ast.FunctionDef, int]] = {}
    functions = Counter(node.name for node in ast.walk(module.tree) if isinstance(node, ast.FunctionDef))
    for node in ast.walk(module.tree):
        if isinstance(node, ast.FunctionDef) and functions[node.name] == 1:
            table[node.name] = (node, 0)
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                decorators = [ast.unparse(name) for name in getattr(item, 'decorator_list', [])]
                if isinstance(item, ast.FunctionDef) and static in decorators:
                    table[f'{node.name}.{item.name}'] = (item, 0)
    for name, method in methods.items():
        if name != '__init__':
            table[name] = (method, 0 if any(ast.unparse(item) == static for item in method.decorator_list) else 1)
    return table


def _get_agreed_edits(module: _Module, results: list[_OneOff]) -> list[tuple[int, int, str]]:
    """Return the edits of the one-off interactions whose helpers every caller binds alike.

    A helper method is rewritten once for all its callers, so they must bind the same roles, and no other code may
    call it.
    """
    roles: dict[str, set[str]] = {}
    calls: Counter[str] = Counter()
    for result in results:
        for name in result.helpers:
            roles.setdefault(name, set()).add(repr(sorted(result.roles.items())) + repr(result.positions))
        calls.update(result.calls)
    sites = Counter(
        _get_helper_key(node)
        for node in ast.walk(module.tree)
        if isinstance(node, ast.Attribute) or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))
    )
    edits: dict[tuple[int, int, str], None] = {}
    for result in results:
        clash = next((name for name in result.helpers if len(roles[name]) > 1 or calls[name] != sites[name]), None)
        if clash is not None:
            reason = f'passes the namespace to `{clash}`, which other code calls too'
            module.report.add(module.path, result.target.lineno, getattr(result.target, 'name', 'lambda'), reason)
            continue
        edits.update(dict.fromkeys(result.edits))
    return list(edits)


def _get_literal(call: ast.Call, name: str) -> object:
    """Return the literal value of a keyword of a call, or `None` when it is missing or not literal."""
    keyword = next((item for item in call.keywords if item.arg == name), None)
    if keyword is None:
        return None
    try:
        return ast.literal_eval(keyword.value)
    except ValueError:
        return None


def _get_scope(module: _Module, call: ast.Call) -> ast.AST | None:
    """Return the innermost function that holds a call, the module, or `None` for a call inside a lambda."""
    scope: ast.AST = module.tree
    for node in ast.walk(module.tree):
        if isinstance(node, ast.FunctionDef | ast.Lambda) and node.lineno <= call.lineno <= (node.end_lineno or 0):
            inner = scope is module.tree or node.lineno >= getattr(scope, 'lineno', 0)
            scope = node if inner and node is not call else scope
    return None if isinstance(scope, ast.Lambda) else scope


def _walk_scope(scope: ast.AST) -> list[ast.AST]:
    """Return the nodes of a scope, without those of the functions it defines."""
    found: list[ast.AST] = []
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        found.append(node)
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            pending.extend(ast.iter_child_nodes(node))
    return found


def _is_bound_before(scope: ast.AST, name: str, line: int) -> bool:
    """Return whether a scope binds a name, as an argument or before a line."""
    if isinstance(scope, ast.FunctionDef) and name in {item.arg for item in [*scope.args.args, *scope.args.kwonlyargs]}:
        return True
    return any(
        isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store) and node.lineno < line
        for node in _walk_scope(scope)
    )


def _get_space_of(module: _Module, call: ast.Call, label: str) -> str | None:
    """Return the source of the space a group lives in, a name bound before the call, or `None`."""
    scope = _get_scope(module, call)
    if scope is None:
        return None
    found: set[str] = set()
    for node in _walk_scope(scope):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func).split('.')[-1]
        space = next((item.value for item in node.keywords if item.arg == 'space'), None)
        first = node.args[0] if node.args else None
        if name == 'Element' and isinstance(first, ast.Constant) and first.value == label:
            named = isinstance(space, ast.Name) and _is_bound_before(scope, space.id, call.lineno)
            return space.id if named and isinstance(space, ast.Name) else None
        if name == 'System' and isinstance(space, ast.Name) and _is_bound_before(scope, space.id, call.lineno):
            found.add(space.id)
    return found.pop() if len(found) == 1 else None


def _get_settings(given: ast.expr | None) -> dict[str, str] | None:
    """Return the source of each setting of `along_params`, or `None` for settings that are no dict of names."""
    if given is None or (isinstance(given, ast.Constant) and given.value is None):
        return {}
    if not isinstance(given, ast.Dict) or not all(isinstance(key, ast.Constant) for key in given.keys):
        return None
    return {
        str(cast(ast.Constant, key).value): ast.unparse(value)
        for key, value in zip(given.keys, given.values, strict=True)
    }


def _get_cell_view(module: _Module, call: ast.Call, roles: dict[str, str]) -> tuple[str, str] | None:
    """Return the group at the ends of the cells of a call and the source of its space view, or `None`.

    With no `among`, the group is the one the role `created` or `target` binds. With no space in reach, the view is
    `CellSpace(kind=...)`, the cells of the space of the system.
    """
    among, along = _get_literal(call, 'among'), _get_literal(call, 'along')
    given = next((item.value for item in call.keywords if item.arg == 'along_params'), None)
    settings = _get_settings(given)
    within = next((item.value for item in call.keywords if item.arg == 'within'), None)
    among = among if among is not None else roles.get('created', roles.get('target'))
    if not isinstance(among, str) or (along is None) == (within is None):
        return None
    if within is not None:
        return among, ast.unparse(within)
    space = _get_space_of(module, call, among)
    if not isinstance(along, str) or settings is None:
        return None
    params = ''.join(f', {key}={value}' for key, value in settings.items())
    if space is None:
        module.needs_cells = True
        given_params = ', '.join(f'{key!r}: {value}' for key, value in settings.items())
        return among, f'CellSpace(kind={along!r}' + (f', params={{{given_params}}})' if settings else ')')
    return among, f'{space}.get_cells({along!r}{params})'


def _get_view_edits(module: _Module, call: ast.Call, view: str) -> list[tuple[int, int, str]]:
    """Return the edits that replace `among`, `along`, `along_params`, and `within` of a call by a space view."""
    if any(item.arg == 'space' for item in call.keywords):
        return []
    items = sorted([*call.args, *call.keywords], key=lambda item: (item.lineno, item.col_offset))
    removed = [item for item in call.keywords if item.arg in (*CELL_ARGUMENTS, 'along_params')]
    first = removed[0]
    edits = [(*_get_span(module.code, module.offsets, first), f'space={view}')]
    for keyword in removed[1:]:
        start, end = _get_span(module.code, module.offsets, keyword)
        start = _get_span(module.code, module.offsets, items[items.index(keyword) - 1])[1]
        edits.append((start, end, ''))
    return edits


def _get_dropped_roles(module: _Module, call: ast.Call, roles: dict[str, str]) -> list[tuple[int, int, str]]:
    """Return the edits that drop `roles` of a call whose laws read paths, naming groups in `PerMember` by label."""
    keyword = next((item for item in call.keywords if item.arg == 'roles'), None)
    if keyword is None:
        return []
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(call):
        if not (isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] == 'PerMember' and node.args):
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and first.value in roles):
            return []
        start, end = _get_span(module.code, module.offsets, first)
        edits.append((start, end, repr(roles[first.value])))
    items = sorted([*call.args, *call.keywords], key=lambda item: (item.lineno, item.col_offset))
    index = items.index(keyword)
    start, end = _get_span(module.code, module.offsets, keyword)
    if index > 0:
        start = _get_span(module.code, module.offsets, items[index - 1])[1]
    elif len(items) > 1:
        end = _get_span(module.code, module.offsets, items[1])[0]
    return [*edits, (start, end, '')]


def _get_law_function(
    module: _Module,
    call: ast.Call,
    functions: dict[str, ast.FunctionDef],
    uses: Counter[str],
) -> tuple[ast.FunctionDef | ast.Lambda | None, dict[str, str] | None]:
    """Return the law function of a call of `Interaction` and its roles, or `None` for one the script leaves."""
    laws = next((keyword for keyword in call.keywords if keyword.arg == 'laws'), None)
    roles = _get_roles_of(module, call)
    if laws is None:
        return None, None
    if roles is None:
        module.report.add(module.path, call.lineno, 'Interaction', 'binds roles that are not literal labels')
        return None, None
    target, reason = _find_law_target(module, call, laws.value, functions, uses)
    if reason is not None and roles:
        module.report.add(module.path, call.lineno, 'Interaction', reason)
    return (None, None) if target is None else (target, roles)


def _find_law_target(
    module: _Module,
    call: ast.Call,
    value: ast.expr,
    functions: dict[str, ast.FunctionDef],
    uses: Counter[str],
) -> tuple[ast.FunctionDef | ast.Lambda | None, str | None]:
    """Return the law function a call gives, and the reason it stays when there is none to rewrite."""
    if isinstance(value, ast.Lambda):
        return value, None
    if isinstance(value, ast.List | ast.Tuple) and (module.cells or not value.elts):
        return None, None
    name = value.id if isinstance(value, ast.Name) else None
    if name in module.shared and name in functions:
        return None, 'is a law function other modules import'
    defined = _get_local_function(module, call, name) if name is not None and name not in module.shared else None
    if defined is not None:
        return defined, None
    method = _get_law_method(module, call, value)
    return (method, None) if method is not None else (None, 'gives laws that are not a function of this module')


def _get_local_function(module: _Module, call: ast.Call, name: str) -> ast.FunctionDef | None:
    """Return the function of a name that the innermost scope around a call binds at the call, or `None`.

    It is the last definition before the call, or the only one, as Python binds the name. Interactions may share it,
    and their roles must then agree, as for a helper.
    """
    scopes = [
        node
        for node in ast.walk(module.tree)
        if isinstance(node, ast.Module | ast.FunctionDef)
        and (isinstance(node, ast.Module) or node.lineno <= call.lineno <= (node.end_lineno or 0))
    ]
    for scope in sorted(scopes, key=lambda node: getattr(node, 'lineno', 0), reverse=True):
        nodes = _walk_scope(scope)
        defined = [node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name]
        if not defined:
            continue
        if len(defined) == 1:
            return defined[0]
        before = [node for node in defined if node.lineno < call.lineno]
        return before[-1] if before else None
    return None


def _get_law_method(module: _Module, call: ast.Call, value: ast.expr) -> ast.FunctionDef | None:
    """Return the method `self.<name>` a call gives as laws, when nothing else reads it, or `None`."""
    if not (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.value.id == 'self'):
        return None
    method = _get_enclosing_methods(module, call).get(value.attr)
    reads = sum(isinstance(node, ast.Attribute) and node.attr == value.attr for node in ast.walk(module.tree))
    return method if method is not None and reads == 1 else None


def index_imports(files: list[Path]) -> frozenset[str]:
    """Return the names that any of the files imports from another module."""
    names: set[str] = set()
    for path in files:
        try:
            tree = ast.parse(_get_code(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names.update(alias.name for alias in node.names)
    return frozenset(names)


def rewrite_file(
    path: Path,
    classes: dict[str, _Class],
    report: _Report,
    shared: frozenset[str],
    *,
    mode: str = 'rewrite',
) -> str:
    """Return the text of a file with its law functions rewritten, the blocks of a Markdown page as one module."""
    text = path.read_text()
    if path.suffix == '.md':
        blocks = list(FENCE.finditer(text))
        joined = BLOCK_SEPARATOR.join(block.group('code') for block in blocks)
        rewritten = rewrite_code(path, joined, classes, report, shared, mode=mode).split(BLOCK_SEPARATOR)
        if len(rewritten) != len(blocks):
            return text
        for block, code in reversed(list(zip(blocks, rewritten, strict=True))):
            text = text[: block.start('code')] + code + text[block.end('code') :]
        return text
    text = rewrite_code(path, text, classes, report, shared, mode=mode)
    return _rewrite_doctests(path, text, classes, report, shared, mode=mode)


def _get_docstring_spans(text: str) -> list[tuple[int, int]]:
    """Return the first and last line, counted from 0, of every docstring of a module."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    spans = []
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if not isinstance(body, list) or not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            spans.append((first.lineno - 1, (first.end_lineno or first.lineno) - 1))
    return spans


def _rewrite_doctests(
    path: Path,
    text: str,
    classes: dict[str, _Class],
    report: _Report,
    shared: frozenset[str],
    *,
    mode: str,
) -> str:
    """Return the text of a module with the examples of each docstring rewritten as one module."""
    lines = text.split('\n')
    for first, last in reversed(_get_docstring_spans(text)):
        rewritten = _rewrite_examples(path, lines[first : last + 1], classes, report, shared, mode=mode)
        if rewritten is not None:
            lines[first : last + 1] = rewritten
    return '\n'.join(lines)


def _rewrite_examples(
    path: Path,
    lines: list[str],
    classes: dict[str, _Class],
    report: _Report,
    shared: frozenset[str],
    *,
    mode: str,
) -> list[str] | None:
    """Return the lines of a docstring with its examples rewritten, or `None` when they stay."""
    prompt = re.compile(r'^(?P<indent>\s*)(?P<mark>>>>|\.\.\.)(?: |$)')
    code: list[str] = []
    places: list[int] = []
    indents: list[str] = []
    for index, line in enumerate(lines):
        match = prompt.match(line)
        if match:
            code.append(line[match.end() :])
            places.append(index)
            indents.append(match.group('indent'))
    source = '\n'.join(code) + '\n'
    if not code or ('laws=' not in source and HOOK not in source):
        return None
    new = rewrite_code(path, source, classes, report, shared, mode=mode)
    new = DERIVATIVE.sub(lambda match: f"{match[1]}.get_value('{match[2]}', order={match[3] or 1})", new)
    if new == source:
        return None
    try:
        old_tree, new_tree = ast.parse(source), ast.parse(new)
    except SyntaxError:
        return None
    if len(old_tree.body) != len(new_tree.body):
        return None
    new_lines = new.split('\n')
    result = list(lines)
    for old, fresh in reversed(list(zip(old_tree.body, new_tree.body, strict=True))):
        start, end = places[old.lineno - 1], places[(old.end_lineno or old.lineno) - 1]
        indent = indents[old.lineno - 1]
        body = new_lines[fresh.lineno - 1 : fresh.end_lineno or fresh.lineno]
        width = LINE_WIDTH - len(indent) - PROMPT_WIDTH
        compound = isinstance(fresh, ast.FunctionDef | ast.ClassDef | ast.For | ast.While | ast.If | ast.With | ast.Try)
        if not compound and any(len(item) > width for item in body):
            body = _wrap('\n'.join(body), width)
        written = [
            f'{indent}{">>>" if number == 0 else "..."}{" " + item if item else ""}' for number, item in enumerate(body)
        ]
        result[start : end + 1] = written
    return result


def _wrap(statement: str, width: int) -> list[str]:
    """Return the lines of a statement filled up to a width, broken after commas and brackets and before operators."""
    try:
        tokens = [
            token
            for token in tokenize.generate_tokens(io.StringIO(statement + '\n').readline)
            if token.type not in {tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT}
        ]
    except (tokenize.TokenError, IndentationError):
        return statement.split('\n')
    flat = ''
    breaks: list[tuple[int, int, int]] = []
    depth = 0
    opened: list[int] = []
    previous = None
    for token in tokens:
        if previous is not None:
            same = previous.end[0] == token.start[0]
            gap = (
                token.start[1] - previous.end[1]
                if same
                else int(
                    previous.string not in OPENING and token.string not in CLOSING and token.string not in {',', '.'},
                )
            )
            if depth and token.string in OPERATORS and gap:
                breaks.append((len(flat), len(flat) + gap, depth + 1))
            flat += ' ' * gap
        flat += token.string
        if token.string in OPENING:
            depth += 1
            breaks.append((len(flat), len(flat), depth))
            opened.append(len(flat))
        elif token.string in CLOSING:
            depth -= 1
            where = opened.pop() if opened else None
            if where is not None and len(flat) - where < SHORT_CALL:
                breaks = [item for item in breaks if item[0] != where or item[1] != where]
        elif token.string == ',' and depth:
            breaks.append((len(flat), len(flat) + 1, depth))
        previous = token
    lines: list[str] = []
    start = 0
    prefix = ''
    while len(prefix) + len(flat) - start > width:
        fitting = [item for item in breaks if start < item[0] and len(prefix) + item[0] - start <= width]
        if not fitting:
            break
        filled = [item for item in fitting if len(prefix) + item[0] - start >= width // 2] or fitting
        lowest = min(item[2] for item in filled)
        cut, resume, _ = next(item for item in reversed(filled) if item[2] == lowest)
        lines.append(prefix + flat[start:cut].rstrip())
        start = resume
        while start < len(flat) and flat[start] == ' ':
            start += 1
        prefix = '    '
    lines.append(prefix + flat[start:])
    return lines


def rewrite_code(
    path: Path,
    code: str,
    classes: dict[str, _Class],
    report: _Report,
    shared: frozenset[str],
    *,
    mode: str = 'rewrite',
) -> str:
    """Return a code with its law functions rewritten."""
    if HOOK not in code and 'laws=' not in code:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    module = _Module(
        path,
        code,
        tree,
        report,
        classes,
        shared,
        _get_offsets(code),
        mode in {'drop', 'cells'},
        mode == 'cells',
    )
    edits = _get_class_edits(module) + _get_one_off_edits(module) + _get_element_edits(module)
    edits += _get_list_edits(module)
    if module.needs_cells and any('CellSpace(' in text for *_, text in edits):
        edits += _get_import_edits(module)
    for start, end, text in sorted(set(edits), reverse=True):
        code = code[:start] + text + code[end:]
    return code


def _get_import_edits(module: _Module) -> list[tuple[int, int, str]]:
    """Return the edit that imports `CellSpace` before the first import of the package, or none."""
    imported = any(
        isinstance(node, ast.ImportFrom) and any(alias.name == 'CellSpace' for alias in node.names)
        for node in ast.walk(module.tree)
    )
    first = next(
        (
            node
            for node in module.tree.body
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('skcomplex')
        ),
        None,
    )
    if imported or first is None:
        return []
    start = _get_span(module.code, module.offsets, first)[0]
    return [(start, start, 'from skcomplex.components.spaces import CellSpace\n')]


def get_files(paths: list[str]) -> list[Path]:
    """Return the Python files of the paths."""
    files: list[Path] = []
    for name in paths:
        path = Path(name)
        files.extend(sorted(item for item in path.rglob('*') if item.suffix in SUFFIXES) if path.is_dir() else [path])
    return files


def main() -> int:
    """Rewrite or report the files of the paths given after the mode, `rewrite` or `report`."""
    if len(sys.argv) < MIN_ARGUMENTS or sys.argv[1] not in MODES:
        sys.stdout.write('Usage: python openspec/scripts/migrate_laws.py rewrite|report|drop <paths>\n')
        return 1
    files = get_files(sys.argv[2:])
    classes = index_classes(files)
    shared = index_imports(files)
    report = _Report()
    changed = 0
    for path in files:
        code = rewrite_file(path, classes, report, shared, mode=sys.argv[1])
        if code != path.read_text():
            changed += 1
            if sys.argv[1] != 'report':
                path.write_text(code)
    reasons = Counter(reason.split('`')[0].strip() for *_, reason in report.entries)
    for path, line, name, reason in report.entries:
        sys.stdout.write(f'{path}:{line}: {name} {reason}\n')
    sys.stdout.write(f'{changed} files {"to change" if sys.argv[1] == "report" else "changed"}.\n')
    sys.stdout.write(f'{len(report.entries)} functions left as they were: {dict(reasons.most_common())}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
