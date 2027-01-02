"""Rewrite code written against the components API to the API of one system class with three named uses.

The change `unify-components-as-systems` makes `Element`, `Interaction`, and `System` named uses of `BaseSystem` in
`skcomplex.systems`. This script rewrites Python files and the Python blocks of Markdown files in place, one pass at a
time, and prints every place it cannot rewrite. Run it from the root of the repository:

    python openspec/scripts/migrate_systems.py imports src tests docs README.md
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

SUFFIXES = ('.py', '.md')
MIN_ARGUMENTS = 3
MOVED = {'elements': 'Element', 'interactions': 'Interaction'}
IMPORT = re.compile(
    r'^(?P<lead>[ \t]*(?:(?:>>>|\.\.\.)[ \t]+)?)from skcomplex\.components\.(?P<package>elements|interactions) import '
    r'(?P<names>[A-Za-z_, ]+)$',
    re.MULTILINE,
)


def rewrite_imports(text: str) -> str:
    """Return a text whose imports of `Element` and `Interaction` come from `skcomplex.systems`."""

    def rewrite(match: re.Match[str]) -> str:
        lead, package = match.group('lead'), match.group('package')
        names = [name.strip() for name in match.group('names').split(',') if name.strip()]
        moved = MOVED[package]
        if moved not in names:
            return match.group(0)
        kept = [name for name in names if name != moved]
        lines = [f'{lead}from skcomplex.components.{package} import {", ".join(kept)}'] if kept else []
        return '\n'.join([*lines, f'{lead}from skcomplex.systems import {moved}'])

    return IMPORT.sub(rewrite, text)


GROUPS = ('elements', 'interactions', 'systems')
SYSTEM_CALLS = frozenset({'System'})
DOCTEST = re.compile(r'^(?P<indent>[ \t]*)>>> ')
FENCE = re.compile(r'^```python[^\n]*\n(?P<code>.*?)^```', re.MULTILINE | re.DOTALL)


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


def _is_system_call(node: ast.Call) -> bool:
    """Return whether a call builds a `System`."""
    func = node.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
    return name in SYSTEM_CALLS


def _get_items(code: str, offsets: list[int], value: ast.expr) -> list[str]:
    """Return the source of the components a list of them gives, or one starred item for another expression."""
    if isinstance(value, ast.List | ast.Tuple):
        return [code[slice(*_get_span(code, offsets, item))] for item in value.elts]
    source = code[slice(*_get_span(code, offsets, value))]
    plain = isinstance(value, ast.Name | ast.Attribute | ast.Call | ast.Subscript)
    return [f'*{source}' if plain else f'*({source})']


def _get_grouped(node: ast.AST) -> list[ast.keyword]:
    """Return the keywords `elements`, `interactions`, and `systems` of a call of `System`, or none."""
    if not isinstance(node, ast.Call) or not _is_system_call(node):
        return []
    if any(keyword.arg == 'components' for keyword in node.keywords):
        return []
    return [keyword for keyword in node.keywords if keyword.arg in GROUPS]


def rewrite_components_of(code: str) -> str:
    """Return a code whose calls of `System` take one `components` list, or the code when it does not parse.

    A call nested in another is rewritten first, one round at a time, so no two edits overlap.
    """
    while True:
        new = _rewrite_innermost(code)
        if new == code:
            return code
        code = new


def _rewrite_innermost(code: str) -> str:
    """Return a code whose innermost calls of `System` take one `components` list."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    offsets = _get_offsets(code)
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        grouped = _get_grouped(node)
        if not grouped or any(_get_grouped(inner) for inner in ast.walk(node) if inner is not node):
            continue
        assert isinstance(node, ast.Call)
        ordered = sorted(grouped, key=lambda keyword: GROUPS.index(str(keyword.arg)))
        items = [item for keyword in ordered for item in _get_items(code, offsets, keyword.value)]
        arguments = sorted([*node.args, *node.keywords], key=lambda item: (item.lineno, item.col_offset))
        first = True
        for keyword in grouped:
            start, end = _get_span(code, offsets, keyword)
            if first:
                edits.append((start, end, f'components=[{", ".join(items)}]'))
                first = False
                continue
            index = arguments.index(keyword)
            previous = _get_span(code, offsets, arguments[index - 1])[1]
            edits.append((previous, end, ''))
    for start, end, text in sorted(edits, reverse=True):
        code = code[:start] + text + code[end:]
    return code


def _rewrite_doctests(text: str, rewrite: Callable[[str], str]) -> str:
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
        block = [lines[index]]
        index += 1
        while index < len(lines) and lines[index].startswith(f'{indent}... '):
            block.append(lines[index])
            index += 1
        source = ''.join(line[len(indent) + 4 :] for line in block)
        new = rewrite(source)
        if new == source:
            result.extend(block)
            continue
        new_lines = new.splitlines(keepends=True)
        result.extend(f'{indent}{">>> " if number == 0 else "... "}{line}' for number, line in enumerate(new_lines))
    return ''.join(result)


def _rewrite_fence(match: re.Match[str]) -> str:
    """Return a fenced block of Python whose calls of `System` take one `components` list."""
    code = match.group('code')
    return match.group(0).replace(code, rewrite_components_of(code))


def rewrite_components(text: str) -> str:
    """Return a text whose calls of `System` take one `components` list, in code, doctests, and Markdown blocks."""
    if text.lstrip().startswith(('#', '```')) or '```python' in text:
        return FENCE.sub(_rewrite_fence, text)
    return _rewrite_doctests(rewrite_components_of(text), rewrite_components_of)


PASSES: dict[str, Callable[[str], str]] = {'imports': rewrite_imports, 'components': rewrite_components}


def get_files(paths: list[str]) -> Iterator[Path]:
    """Return the Python and Markdown files under the paths."""
    for name in paths:
        path = Path(name)
        if path.is_file() and path.suffix in SUFFIXES:
            yield path
        elif path.is_dir():
            yield from (item for item in sorted(path.rglob('*')) if item.suffix in SUFFIXES and item.is_file())


def main() -> int:
    """Apply a pass to the files under the paths and print the number of files it changed."""
    if len(sys.argv) < MIN_ARGUMENTS or sys.argv[1] not in PASSES:
        sys.stderr.write(f'Usage: migrate_systems.py {{{"|".join(PASSES)}}} PATH...\n')
        return 2
    rewrite = PASSES[sys.argv[1]]
    changed = 0
    for path in get_files(sys.argv[2:]):
        text = path.read_text(encoding='utf-8')
        new = rewrite(text)
        if new != text:
            path.write_text(new, encoding='utf-8')
            changed += 1
    sys.stdout.write(f'{changed} files changed.\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
