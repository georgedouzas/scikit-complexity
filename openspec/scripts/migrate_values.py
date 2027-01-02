"""Rewrite `values` and `n_members` of `Element` calls into `states` and `constants`.

The change `unify-components-as-systems` gives `Element`, `Interaction`, and `System` one signature, so `Element` no
longer takes `values`, whose kind the laws decided, or `n_members`, which becomes the reserved value of that name. The
kind of each value comes from the compiler. The script records every call of `Element` that gives `values` or
`n_members`, prepares the systems that hold it, and reads `states_` and `constants_`. It then rewrites each call with
`states` for the values that a law changes and `constants` for the others, and `n_members` with them. Run it from the
root of the repository in three steps:

    PYTHONPATH=openspec/scripts MIGRATE_VALUES=values.json python -m pytest -p migrate_values tests docs/overview
    python openspec/scripts/migrate_values.py gallery values.json docs/examples
    python openspec/scripts/migrate_values.py rewrite values.json src tests docs README.md

The first step records the tests and the user guide as a pytest plugin. The second runs every gallery script with each
run cut to its first frames, since the kinds come from compiling and not from the run. The third rewrites the calls and
prints every call it cannot rewrite, such as `values` given as a name whose entries have two kinds.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import ast
import atexit
import contextlib
import fcntl
import inspect
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'src' / 'skcomplex'
ENVIRONMENT = 'MIGRATE_VALUES'
SHORT = 'MIGRATE_SHORT'
STATE, CONSTANT = 'state', 'constant'
MEMBERS = 'n_members'
FENCE = re.compile(r'^```python[^\n]*\n(?P<code>.*?)^```', re.MULTILINE | re.DOTALL)
SUFFIXES = ('.py', '.md')
MIN_ARGUMENTS = 3
FRAMES = 3
TIMEOUT = 600
JOBS = 2
DOCTEST_FILE = re.compile(r'<doctest .*\[(?P<index>\d+)\]>')
DOCTEST = re.compile(r'^(?P<indent>[ \t]*)>>> ')
PROMPT = '>>> '
RECORDS: dict[str, dict[str, object]] = {}
LOCAL = threading.local()


def _get_doctest_site(frame: object) -> str | None:
    """Return the place in its file of a call that a doctest example makes, or `None`."""
    test = getattr(LOCAL, 'doctest', None)
    match = DOCTEST_FILE.match(frame.f_code.co_filename)  # type: ignore[attr-defined]
    if test is None or match is None or test.filename is None:
        return None
    example = test.examples[int(match.group('index'))]
    positions = inspect.getframeinfo(frame).positions  # type: ignore[arg-type]
    if positions is None or positions.lineno is None or test.lineno is None:
        return None
    path = Path(test.filename).resolve()
    if not path.is_relative_to(ROOT):
        return None
    line = test.lineno + example.lineno + positions.lineno
    column = example.indent + len(PROMPT) + positions.col_offset
    return f'{path.relative_to(ROOT)}:{line}:{column}'


def _get_site(frame: object) -> str | None:
    """Return the place of the call in a frame as `path:line:column`, or `None` inside the library or sklearn."""
    code = frame.f_code  # type: ignore[attr-defined]
    if code.co_filename.startswith('<doctest '):
        return _get_doctest_site(frame)
    path = Path(code.co_filename)
    if path.is_relative_to(PACKAGE) or 'sklearn' in path.parts or not path.is_relative_to(ROOT):
        return None
    positions = inspect.getframeinfo(frame).positions  # type: ignore[arg-type]
    if positions is None or positions.lineno is None:
        return None
    return f'{path.relative_to(ROOT)}:{positions.lineno}:{positions.col_offset}'


def _get_caller() -> object:
    """Return the frame of the code that calls the constructor of `Element`, a subclass that calls `super().__init__`."""
    return sys._getframe(2)


def install() -> None:
    """Record the calls of `Element` that give `values` or `n_members`, and the kinds every prepare gives them."""
    from skcomplex.base import _BaseParams as BaseComponent
    from skcomplex.systems import Element
    from skcomplex.systems._base import BaseSystem

    initialize = Element.__init__

    def record_init(self: Element, *args: object, **kwargs: object) -> None:
        initialize(self, *args, **kwargs)
        if getattr(LOCAL, 'cloning', False):
            return
        given = kwargs.get('values')
        if given is None and kwargs.get(MEMBERS) is None:
            return
        site = _get_site(_get_caller())
        if site is None:
            return
        self.__dict__['_migration_site'] = site
        entry = RECORDS.setdefault(site, {'values': {}, 'members': None, 'prepared': False})
        for name in given or {}:
            entry['values'].setdefault(str(name), None)  # type: ignore[union-attr]
        if kwargs.get(MEMBERS) is not None and entry['members'] is None:
            entry['members'] = CONSTANT

    record_init.__signature__ = inspect.signature(initialize)  # type: ignore[attr-defined]
    record_init.__wrapped__ = initialize  # type: ignore[attr-defined]
    Element.__init__ = record_init  # type: ignore[method-assign]

    cloned = BaseComponent.__sklearn_clone__

    def record_clone(self: BaseComponent) -> BaseComponent:
        LOCAL.cloning = True
        try:
            copy = cloned(self)
        finally:
            LOCAL.cloning = False
        site = self.__dict__.get('_migration_site')
        if site is not None:
            copy.__dict__['_migration_site'] = site
        return copy

    BaseComponent.__sklearn_clone__ = record_clone  # type: ignore[method-assign]

    prepare = BaseSystem.prepare

    def record_prepare(self: BaseSystem, *args: object, **kwargs: object) -> BaseSystem:
        prepared = prepare(self, *args, **kwargs)
        with contextlib.suppress(Exception):
            _add_kinds(prepared)
        return prepared

    record_prepare.__signature__ = inspect.signature(prepare)  # type: ignore[attr-defined]
    BaseSystem.prepare = record_prepare  # type: ignore[method-assign]
    _install_growth()
    _install_doctests()


def _install_doctests() -> None:
    """Keep the doctest that runs, so a call of one of its examples finds its place in the file."""
    import doctest

    run = doctest.DocTestRunner.run

    def record_run(self: doctest.DocTestRunner, test: doctest.DocTest, *args: object, **kwargs: object) -> object:
        LOCAL.doctest = test
        try:
            return run(self, test, *args, **kwargs)
        finally:
            LOCAL.doctest = None

    doctest.DocTestRunner.run = record_run  # type: ignore[method-assign]


def _mark_growing(component: object) -> None:
    """Mark the number of members of a recorded element as a state."""
    site = getattr(component, '__dict__', {}).get('_migration_site')
    entry = RECORDS.get(site) if site is not None else None
    if entry is not None:
        entry['members'] = STATE


def _install_growth() -> None:
    """Mark as a state the number of members of a group that births and deaths change."""
    import numpy as np

    from skcomplex.components.spaces import NetworkSpace
    from skcomplex.engine.compile import _state_inference
    from skcomplex.systems._base import BaseSystem

    inference = _state_inference._StateInference
    declare = inference._get_declared_elements

    def record_declare(self: object, element: object, *args: object, **kwargs: object) -> object:
        kinds = kwargs.get('kinds', args[2] if len(args) > 2 else frozenset())  # noqa: PLR2004
        if isinstance(getattr(element, 'space', None), NetworkSpace) and kinds & _state_inference.MEMBERSHIP:
            _mark_growing(element)
        return declare(self, element, *args, **kwargs)

    inference._get_declared_elements = record_declare  # type: ignore[method-assign]
    simulate = BaseSystem.simulate

    def record_simulate(self: BaseSystem, *args: object, **kwargs: object) -> object:
        trajectory = simulate(self, *args, **kwargs)
        with contextlib.suppress(Exception):
            for component, paths in _walk(self):
                for path in paths:
                    with contextlib.suppress(Exception):
                        counts = np.asarray(trajectory.get_values(f'{path}.{MEMBERS}'), dtype=float)
                        if counts.size and np.nanmax(counts) != np.nanmin(counts):
                            _mark_growing(component)
        return trajectory

    record_simulate.__signature__ = inspect.signature(simulate)  # type: ignore[attr-defined]
    BaseSystem.simulate = record_simulate  # type: ignore[method-assign]


def _add_kinds(system: object) -> None:
    """Add the kind of every recorded value of a prepared system, a state when any system makes it one."""
    states = {re.sub(r'\[.*?\]', '', name) for name in getattr(system, 'states_', ()) or ()}
    constants = {re.sub(r'\[.*?\]', '', name) for name in getattr(system, 'constants_', ()) or ()}
    for component, paths in _walk(system):
        site = component.__dict__.get('_migration_site')
        entry = RECORDS.get(site) if site is not None else None
        if entry is None:
            continue
        entry['prepared'] = True
        for name in list(entry['values']):  # type: ignore[arg-type]
            found = {f'{path}.{name}' for path in paths}
            kind = STATE if found & states else CONSTANT if found & constants else None
            old = entry['values'][name]  # type: ignore[index]
            if kind == STATE or (kind == CONSTANT and old is None):
                entry['values'][name] = kind  # type: ignore[index]
        if {f'{path}.{MEMBERS}' for path in paths} & states:
            entry['members'] = STATE


def _walk(system: object, prefix: str = '', seen: set[int] | None = None) -> Iterator[tuple[object, set[str]]]:
    """Yield every component a system holds with the paths the trajectory may give it."""
    seen = set() if seen is None else seen
    if id(system) in seen:
        return
    seen.add(id(system))
    label = getattr(system, 'label', None)
    if isinstance(label, str) and not prefix:
        yield system, {label}
    holders = [system, getattr(system, 'system_', None)]
    for holder in holders:
        for component in getattr(holder, 'components', None) or ():
            label = getattr(component, 'label', '')
            path = f'{prefix}/{label}' if prefix else label
            yield component, {path, label, path.replace('/', '__')}
            yield from _walk(component, path, seen)


def save() -> None:
    """Merge the records into the file `MIGRATE_VALUES` names, once."""
    target = os.environ.get(ENVIRONMENT)
    if not target or not RECORDS or getattr(LOCAL, 'saved', False):
        return
    LOCAL.saved = True
    path = Path(target)
    with Path(f'{target}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _merge(path)


def _merge(path: Path) -> None:
    """Merge the records into a file."""
    merged = json.loads(path.read_text()) if path.exists() else {}
    for site, entry in RECORDS.items():
        old = merged.setdefault(site, {'values': {}, 'members': None, 'prepared': False})
        old['prepared'] = old['prepared'] or entry['prepared']
        for name, kind in entry['values'].items():  # type: ignore[union-attr]
            if kind == STATE or old['values'].get(name) is None:
                old['values'][name] = kind if kind is not None else old['values'].get(name)
        if entry['members'] == STATE or old['members'] is None:
            old['members'] = entry['members'] or old['members']
    path.write_text(json.dumps(merged, indent=1, sort_keys=True))


def pytest_configure(config: object) -> None:
    """Record while pytest runs, and save the records when the process ends."""
    install()
    atexit.register(save)
    if os.environ.get(SHORT):
        _install_short()


def _install_short() -> None:
    """Cut every run to its first frames, so a slow run records its calls quickly."""
    import numpy as np

    from skcomplex.systems._base import BaseSystem

    simulate = BaseSystem.simulate

    def short_simulate(self: BaseSystem, *args: object, **kwargs: object) -> object:
        horizon = kwargs.get('horizon', args[0] if args else None)
        if horizon is not None and np.ndim(horizon) == 1 and len(horizon) > FRAMES:
            horizon = np.asarray(horizon)[:FRAMES]
        elif horizon is not None and np.ndim(horizon) == 0:
            horizon = float(horizon) / 1000
        kwargs.pop('observers', None)
        kwargs['horizon'] = horizon
        return simulate(self, *args[1:], **kwargs)

    BaseSystem.simulate = short_simulate  # type: ignore[method-assign]


def run_script(script: str) -> None:
    """Run one gallery script with every run cut to its first frames, recording its calls."""
    install()
    atexit.register(save)
    _install_short()
    import matplotlib

    matplotlib.use('Agg')
    sys.argv = [script]
    sys.path[:0] = [str(ROOT / 'docs' / 'examples'), str(Path(script).parent)]
    tree = ast.parse(Path(script).read_text())
    handler = ast.ExceptHandler(type=ast.Name('BaseException', ast.Load()), name=None, body=[ast.Pass()])
    tree.body = [ast.Try(body=[node], handlers=[handler], orelse=[], finalbody=[]) for node in tree.body]
    ast.fix_missing_locations(tree)
    scope = {'__name__': '__main__', '__file__': script}
    with contextlib.suppress(BaseException):
        exec(compile(tree, script, 'exec'), scope)  # noqa: S102


def run_gallery(record: str, paths: list[str]) -> None:
    """Run every gallery script of the paths in a process of its own."""
    scripts = sorted(str(path.resolve()) for item in paths for path in Path(item).rglob('plot_*.py'))
    environment = {**os.environ, ENVIRONMENT: str(Path(record).resolve()), 'MPLBACKEND': 'Agg'}
    lock = threading.Lock()

    def run(script: str) -> None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run(  # noqa: S603
                [sys.executable, str(Path(__file__).resolve()), 'script', script],
                env={**environment, ENVIRONMENT: f'{environment[ENVIRONMENT]}.{Path(script).stem}'},
                timeout=TIMEOUT,
                capture_output=True,
                check=False,
                cwd=Path(script).parent,
            )
        with lock:
            sys.stdout.write(f'{script}\n')
            sys.stdout.flush()

    with ThreadPoolExecutor(JOBS) as executor:
        list(executor.map(run, scripts))
    merged = Path(record)
    for lock in merged.parent.glob(f'{merged.name}.plot_*.lock'):
        lock.unlink()
    for part in sorted(merged.parent.glob(f'{merged.name}.plot_*')):
        os.environ[ENVIRONMENT] = str(merged)
        RECORDS.clear()
        RECORDS.update(json.loads(part.read_text()))
        LOCAL.saved = False
        save()
        part.unlink()


def _get_offsets(code: str) -> list[int]:
    """Return the offset of the start of every line."""
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _get_span(offsets: list[int], node: ast.AST) -> tuple[int, int]:
    """Return the offsets of the start and the end of a node."""
    start = offsets[node.lineno - 1] + node.col_offset  # type: ignore[attr-defined]
    end = offsets[node.end_lineno - 1] + node.end_col_offset  # type: ignore[attr-defined]
    return start, end


def _get_code(path: Path) -> str:
    """Return the code of a file, the Python blocks of a Markdown page joined."""
    text = path.read_text()
    return text if path.suffix != '.md' else '\n'.join(block.group('code') for block in FENCE.finditer(text))


def index_classes(files: list[Path]) -> set[str]:
    """Return the names of the classes that derive from `Element`, directly or through another such class."""
    bases: dict[str, set[str]] = {}
    for path in files:
        try:
            tree = ast.parse(_get_code(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases.setdefault(node.name, set()).update(ast.unparse(base).split('.')[-1] for base in node.bases)
    found = {'Element'}
    while True:
        more = {name for name, names in bases.items() if names & found} - found
        if not more:
            return found - {'Element'}
        found |= more


def _is_super_init(node: ast.Call) -> bool:
    """Return whether a call is `super().__init__(...)`."""
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == '__init__'
        and isinstance(func.value, ast.Call)
        and isinstance(func.value.func, ast.Name)
        and func.value.func.id == 'super'
    )


def _get_entries(code: str, offsets: list[int], value: ast.Dict) -> list[tuple[str | None, str]]:
    """Return the key and the source of every entry of a dict literal, with `None` for a `**` entry."""
    entries = []
    for key, item in zip(value.keys, value.values, strict=True):
        start, end = _get_span(offsets, item)
        if key is None:
            entries.append((None, f'**{code[start:end]}'))
            continue
        key_start, _ = _get_span(offsets, key)
        name = key.value if isinstance(key, ast.Constant) else None
        entries.append((str(name) if name is not None else None, code[key_start:end]))
    return entries


def _is_none(node: ast.expr) -> bool:
    """Return whether a node is the literal `None`."""
    return isinstance(node, ast.Constant) and node.value is None


def _get_kind(entry: dict[str, object] | None) -> str:
    """Return the name that takes the values of a record, `states` when any is a state."""
    kinds = set((entry or {}).get('values', {}).values())  # type: ignore[union-attr]
    return 'states' if STATE in kinds else 'constants'


def _join(items: list[str]) -> str:
    """Return the dict literal of entries, or the name itself for one `**name`."""
    if len(items) == 1 and items[0].startswith('**'):
        return items[0][2:]
    return '{' + ', '.join(items) + '}'


class _Rewriter:
    """The edits of one block of code."""

    def __init__(
        self,
        code: str,
        path: str,
        records: dict[str, dict[str, object]],
        line_offset: int,
        column_offset: int = 0,
    ) -> None:
        self.code, self.path, self.records, self.line_offset = code, path, records, line_offset
        self.column_offset = column_offset
        self.offsets = _get_offsets(code)
        self.edits: list[tuple[int, int, str]] = []
        self.left: list[str] = []

    def get_site(self, node: ast.AST) -> str:
        """Return the record key of a node."""
        line = node.lineno + self.line_offset  # type: ignore[attr-defined]
        column = node.col_offset + self.column_offset  # type: ignore[attr-defined]
        return f'{self.path}:{line}:{column}'

    def get_source(self, node: ast.AST) -> str:
        """Return the source of a node."""
        start, end = _get_span(self.offsets, node)
        return self.code[start:end]

    def remove(self, call: ast.Call, keyword: ast.keyword, replacement: str = '') -> None:
        """Remove a keyword of a call, or replace it by other arguments."""
        items = sorted([*call.args, *call.keywords], key=lambda item: (item.lineno, item.col_offset))
        start, end = _get_span(self.offsets, keyword)
        if replacement:
            self.edits.append((start, end, replacement))
            return
        index = items.index(keyword)
        if index > 0:
            start = _get_span(self.offsets, items[index - 1])[1]
        elif len(items) > 1:
            end = _get_span(self.offsets, items[1])[0]
        self.edits.append((start, end, ''))

    def find(self, site: str) -> dict[str, object] | None:
        """Return the record of a site, where a doctest record may sit at a column that the docstring indent shortens."""
        if site in self.records or not self.column_offset:
            return self.records.get(site)
        path, line, column = site.rsplit(':', 2)
        for shift in (4, 8, 12):
            found = self.records.get(f'{path}:{line}:{int(column) - shift}')
            if found is not None:
                return found
        return None

    def split(self, call: ast.Call) -> None:
        """Rewrite `values` and `n_members` of a call of `Element` into `states` and `constants`."""
        keywords = {item.arg: item for item in call.keywords}
        values, members = keywords.get('values'), keywords.get(MEMBERS)
        site = self.get_site(call)
        entry = self.find(site)
        if 'states' in keywords or 'constants' in keywords:
            self.left.append(f'{site}: gives states or constants too')
            return
        kinds = {name: kind or STATE for name, kind in ((entry or {}).get('values') or {}).items()}  # type: ignore[union-attr]
        parts: dict[str, list[str]] = {STATE: [], CONSTANT: []}
        if values is not None and isinstance(values.value, ast.Dict):
            for name, source in _get_entries(self.code, self.offsets, values.value):
                if name is None:
                    self.left.append(f'{site}: unpacks a mapping into values')
                    return
                if entry is None or name not in kinds:
                    self.left.append(f'{site}: no run reached the value {name}')
                parts[kinds.get(name, STATE)].append(source)
        elif values is not None and not _is_none(values.value):
            found = set(kinds.values()) or {STATE}
            if entry is None:
                self.left.append(f'{site}: no run reached the call')
            if len(found) > 1:
                self.left.append(f'{site}: gives values as a name whose entries have two kinds')
                return
            parts[found.pop()].append(f'**{self.get_source(values.value)}')
        if members is not None and not _is_none(members.value):
            kind = STATE if entry is not None and entry.get('members') == STATE else CONSTANT
            parts[kind].append(f"'{MEMBERS}': {self.get_source(members.value)}")
        arguments = ', '.join(
            f'{name}={_join(items)}'
            for name, items in (('states', parts[STATE]), ('constants', parts[CONSTANT]))
            if items
        )
        removed = [item for item in (values, members) if item is not None]
        removed.sort(key=lambda item: (item.lineno, item.col_offset))
        self.remove(call, removed[0], arguments)
        for keyword in removed[1:]:
            self.remove(call, keyword)

    def rewrite_init(self, init: ast.FunctionDef, call: ast.Call, renamed: dict[str, str], owner: str) -> None:
        """Rewrite the `super().__init__` call of a subclass, its arguments, and its docstring."""
        keywords = {item.arg: item for item in call.keywords}
        values, members = keywords.get('values'), keywords.get(MEMBERS)
        parameters = {item.arg for item in [*init.args.args, *init.args.kwonlyargs]}
        if (
            values is not None
            and isinstance(values.value, ast.Name)
            and values.value.id == 'values'
            and 'values' in parameters
        ):
            kind = _get_kind(self.find(self.get_site(call)))
            if kind in parameters:
                self.left.append(f'{self.get_site(call)}: takes values and {kind}')
                return
            renamed[owner] = kind
            self.remove(call, values, f'{kind}={kind}')
            for argument in [*init.args.args, *init.args.kwonlyargs]:
                if argument.arg == 'values':
                    start = _get_span(self.offsets, argument)[0]
                    self.edits.append((start, start + len('values'), kind))
            values = None
        if members is not None:
            statement = next(item for item in ast.walk(init) if isinstance(item, ast.Expr) and item.value is call)
            indent = ' ' * statement.col_offset
            self.remove(call, members)
            end = _get_span(self.offsets, statement)[1]
            self.edits.append((end, end, f'\n{indent}self.{MEMBERS} = {self.get_source(members.value)}'))
        if values is not None and not _is_none(values.value):
            self.left.append(f'{self.get_site(call)}: a subclass gives values {self.get_source(values.value)}')

    def rename_calls(self, tree: ast.AST, renamed: dict[str, str]) -> None:
        """Rename `values=` of the calls of a subclass whose argument became `states` or `constants`."""
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kind = renamed.get(ast.unparse(node.func).split('.')[-1])
            keyword = next((item for item in node.keywords if item.arg == 'values'), None)
            if kind is not None and keyword is not None:
                start = _get_span(self.offsets, keyword)[0]
                self.edits.append((start, start + len('values'), kind))


def rewrite_code(
    code: str,
    path: str,
    records: dict[str, dict[str, object]],
    classes: set[str],
    renamed: dict[str, str],
    line_offset: int = 0,
    column_offset: int = 0,
) -> tuple[str, list[str]]:
    """Return the code with the calls rewritten, and the calls it leaves."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    rewriter = _Rewriter(code, path, records, line_offset, column_offset)
    inits = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in classes:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == '__init__':
                    inits[id(item)] = (item, node.name)
    for init, owner in inits.values():
        for call in ast.walk(init):
            if isinstance(call, ast.Call) and _is_super_init(call):
                rewriter.rewrite_init(init, call, renamed, owner)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func).split('.')[-1]
        given = {item.arg for item in node.keywords}
        if name == 'Element' and given & {'values', MEMBERS}:
            rewriter.split(node)
    rewriter.rename_calls(tree, renamed)
    for start, end, text in sorted(set(rewriter.edits), reverse=True):
        code = code[:start] + text + code[end:]
    return code, rewriter.left


def _rename_docstrings(text: str, renamed: dict[str, str]) -> str:
    """Rename the entry `values:` in the docstrings of the renamed classes."""
    for owner, kind in renamed.items():
        pattern = re.compile(rf'(class {owner}\b.*?\n\s*Args:.*?\n)(\s+)values:(\n)', re.DOTALL)
        text = pattern.sub(rf'\1\2{kind}:\3', text, count=1)
    return text


def rewrite_file(
    path: Path,
    records: dict[str, dict[str, object]],
    classes: set[str],
    renamed: dict[str, str],
    *,
    write: bool = True,
) -> list[str]:
    """Rewrite one file in place, or only find the renamed classes, and return the calls it leaves."""
    text = path.read_text()
    name = str(path.resolve().relative_to(ROOT))
    left: list[str] = []
    if path.suffix != '.md':
        code, left = rewrite_code(text, name, records, classes, renamed)
        code = _rename_docstrings(code, renamed)
        code = _rewrite_doctests(code, name, records, classes, renamed, left)
    else:

        def rewrite(match: re.Match[str]) -> str:
            line = text.count('\n', 0, match.start('code'))
            block, found = rewrite_code(match.group('code'), name, records, classes, renamed, line)
            left.extend(found)
            return match.group(0).replace(match.group('code'), _rename_docstrings(block, renamed), 1)

        code = FENCE.sub(rewrite, text)
    if write and code != text:
        path.write_text(code)
    return left


def _rewrite_doctests(
    text: str,
    name: str,
    records: dict[str, dict[str, object]],
    classes: set[str],
    renamed: dict[str, str],
    left: list[str],
) -> str:
    """Return a text whose doctest examples are rewritten one example at a time."""
    lines = text.splitlines(keepends=True)
    result: list[str] = []
    index = 0
    while index < len(lines):
        match = DOCTEST.match(lines[index])
        if not match:
            result.append(lines[index])
            index += 1
            continue
        indent = match.group('indent')
        start = index
        block = [lines[index]]
        index += 1
        while index < len(lines) and (
            lines[index].startswith(f'{indent}... ') or lines[index].rstrip() == f'{indent}...'
        ):
            block.append(lines[index])
            index += 1
        source = ''.join(line[len(indent) + len(PROMPT) :] for line in block)
        if 'values=' not in source and f'{MEMBERS}=' not in source:
            result.extend(block)
            continue
        new, found = rewrite_code(source, name, records, classes, renamed, start, len(indent) + len(PROMPT))
        left.extend(found)
        if new == source:
            result.extend(block)
            continue
        new_lines = new.splitlines(keepends=True)
        result.extend(f'{indent}{">>> " if number == 0 else "... "}{line}' for number, line in enumerate(new_lines))
    return ''.join(result)


def get_files(paths: list[str]) -> list[Path]:
    """Return the Python and Markdown files of the paths."""
    files = []
    for item in paths:
        path = Path(item)
        if path.is_file():
            files.append(path)
            continue
        files += [
            found for found in sorted(path.rglob('*')) if found.suffix in SUFFIXES and 'generated' not in found.parts
        ]
    return files


def main() -> int:
    """Run a gallery script, the gallery, or the rewrite."""
    if len(sys.argv) >= MIN_ARGUMENTS and sys.argv[1] == 'script':
        run_script(sys.argv[2])
        return 0
    if len(sys.argv) <= MIN_ARGUMENTS or sys.argv[1] not in ('gallery', 'rewrite'):
        sys.stdout.write('Usage: python openspec/scripts/migrate_values.py gallery|rewrite <record> <paths>\n')
        return 1
    if sys.argv[1] == 'gallery':
        run_gallery(sys.argv[2], sys.argv[3:])
        return 0
    records = json.loads(Path(sys.argv[2]).read_text())
    files = get_files(sys.argv[3:])
    classes = index_classes(files)
    renamed: dict[str, str] = {}
    for path in files:
        rewrite_file(path, records, classes, renamed, write=False)
    left = [item for path in files for item in rewrite_file(path, records, classes, renamed)]
    for item in left:
        sys.stdout.write(f'{item}\n')
    sys.stdout.write(f'{len(left)} calls left as they were.\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
