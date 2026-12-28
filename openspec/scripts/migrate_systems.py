"""Rewrite code written against the components API to the API of one system class with three named uses.

The change `unify-components-as-systems` makes `Element`, `Interaction`, and `System` named uses of `BaseSystem` in
`skcomplex.systems`. This script rewrites Python files and the Python blocks of Markdown files in place, one pass at a
time, and prints every place it cannot rewrite. Run it from the root of the repository:

    python openspec/scripts/migrate_systems.py imports src tests docs README.md
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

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


PASSES: dict[str, Callable[[str], str]] = {'imports': rewrite_imports}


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
