"""Rewrite the calls of the seven law classes to `DynamicLaw` and `StaticLaw`.

Usage: python openspec/scripts/rewrite_laws.py [--doctests | --imports | --phases] PATH...

With `--doctests` only the examples of docstrings are rewritten, for the source whose code builds the terms.

Every call of `RateLaw`, `NoiseLaw`, `UpdateLaw`, `JumpLaw`, `EventLaw`, `ConstraintLaw`, or `ObjectiveLaw` in the code
of a Python file, in the examples of its docstrings, and in the Python blocks of a Markdown file becomes the call of the
law that holds the same terms. A call that requests a change of a network, sets a setting that moved to the solvers,
or unpacks its arguments is skipped and listed, to be rewritten by hand. The imports of the laws are updated.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import ast
import io
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

import black

FIELDS = {
    'RateLaw': ('target', 'value'),
    'NoiseLaw': ('target', 'value'),
    'UpdateLaw': ('target', 'value'),
    'JumpLaw': ('rate', 'changes', 'waiting', 'reset'),
    'EventLaw': ('guard', 'reset', 'direction', 'terminal'),
    'ConstraintLaw': ('lhs', 'rhs'),
    'ObjectiveLaw': ('value', 'targets'),
}
NOISE_KEYS = ('convention', 'process', 'conserved', 'hurst')
UPDATE_KEYS = ('source', 'neighborhood', 'rule', 'rule_params', 'reads', 'score', 'arrays', 'stochastic', 'activity')
MOVED = ('schedule', 'schedule_params', 'request', 'request_params')
NAMES = tuple(FIELDS)
DOCTEST_LINE = re.compile(r'^\s*(?:>>>|\.\.\.) (.*)$', re.MULTILINE)
PHASE_USES = 2
DEFAULT_PHASE = re.compile(r'\bphase(: str \| None)?( ?= ?)None\b')
PHASED = re.compile(r'\bphase=')
WIDTH = 120
CODE_LAWS_IMPORT = re.compile(r'^()from skcomplex\.components\.laws import (\([^)]*\)|[^\n]*)', re.MULTILINE)
CODE_UTILS_IMPORT = re.compile(r'^()from skcomplex\.components\.laws\.utils import (\([^)]*\)|[^\n]*)', re.MULTILINE)
DOC_LAWS_IMPORT = re.compile(r'^([ \t]*>>> )from skcomplex\.components\.laws import ([^\n]*)', re.MULTILINE)
DOC_UTILS_IMPORT = re.compile(r'^([ \t]*>>> )from skcomplex\.components\.laws\.utils import ([^\n]*)', re.MULTILINE)
DROP = '\x00drop'
DROPPED = re.compile(r'^[^\n]*\x00drop\n?', re.MULTILINE)
FENCE = re.compile(r'(```python[^\n]*\n)(.*?)(\n```)', re.DOTALL)
DOCTEST = re.compile(r'^(?P<indent>[ \t]*)>>> ', re.MULTILINE)


def get_arguments(call: ast.Call, name: str, source: str) -> dict[str, str] | None:
    """Return the source of every field of a call by its name, or `None` for a call the script skips."""
    if any(isinstance(item, ast.Starred) for item in call.args) or any(item.arg is None for item in call.keywords):
        return None
    fields = FIELDS[name]
    if len(call.args) > len(fields):
        return None
    arguments = {field: ast.get_source_segment(source, item) for field, item in zip(fields, call.args, strict=False)}
    arguments |= {item.arg: ast.get_source_segment(source, item.value) for item in call.keywords if item.arg}
    if any(value is None for value in arguments.values()) or any(key in arguments for key in MOVED):
        return None
    return {key: value for key, value in arguments.items() if value is not None}


def get_dict(items: dict[str, str]) -> str:
    """Return the source of a dict of string keys."""
    return '{' + ', '.join(f'{key!r}: {value}' for key, value in items.items()) + '}'


def get_key(label: str | None, default: str) -> str:
    """Return the source of the key of a jump or an event, its label or a default name."""
    return repr(default) if label is None else label


def get_noise(arguments: dict[str, str]) -> dict[str, str]:
    """Return the fields of the law of a noise."""
    fields = {'target': arguments.pop('target'), 'noise': arguments.pop('value')}
    params = {key: arguments.pop(key) for key in NOISE_KEYS if key in arguments}
    return fields | ({'noise_params': get_dict(params)} if params else {})


def get_update(arguments: dict[str, str]) -> dict[str, str] | None:
    """Return the fields of the law of an update, or `None` for an update the script skips."""
    target, value = arguments.pop('target', None), arguments.pop('value', None)
    increment = arguments.pop('increment', 'False')
    if target in {None, 'None'} or value is None or increment not in {'True', 'False'}:
        return None
    fields = {'target': target, 'increment' if increment == 'True' else 'update': value}
    params = {key: arguments.pop(key) for key in UPDATE_KEYS if key in arguments}
    return fields | ({'update_params': get_dict(params)} if params else {})


def get_jump(arguments: dict[str, str], label: str | None) -> dict[str, str] | None:
    """Return the fields of the law of a jump, or `None` for a jump without a clock."""
    clock = 'waiting' if 'waiting' in arguments else 'rate'
    if clock not in arguments:
        return None
    jump = {'waiting' if clock == 'waiting' else 'frequency': arguments.pop(clock)}
    jump |= {new: arguments.pop(old) for old, new in (('changes', 'change'), ('reset', 'reset')) if old in arguments}
    return {'jumps': '{' + f'{get_key(label, "jump")}: {get_dict(jump)}' + '}'}


def get_event(arguments: dict[str, str], label: str | None) -> dict[str, str]:
    """Return the fields of the law of an event."""
    event = {'when': arguments.pop('guard')}
    event |= {
        new: arguments.pop(old)
        for old, new in (('reset', 'reset'), ('direction', 'direction'), ('terminal', 'stop'))
        if old in arguments
    }
    return {'events': '{' + f'{get_key(label, "event")}: {get_dict(event)}' + '}'}


def get_objective(arguments: dict[str, str]) -> dict[str, str]:
    """Return the fields of the law of an objective, a run objective for one with controls."""
    value = arguments.pop('value')
    if 'controls' in arguments:
        terminal = arguments.pop('terminal', None)
        objective = f'integral({value})' + ('' if terminal in {None, '0', '0.0'} else f' + final({terminal})')
        return {'objective': objective, 'over': arguments.pop('controls')}
    fields = {'objective': value}
    fields |= {new: arguments.pop(old) for old, new in (('targets', 'over'), ('active', 'active')) if old in arguments}
    params: dict[str, str] = {key: arguments.pop(key) for key in ('infeasible', 'duals') if key in arguments}
    return fields | ({'objective_params': get_dict(params)} if params else {})


def get_rate(arguments: dict[str, str]) -> dict[str, str]:
    """Return the fields of the law of a rate."""
    return {'target': arguments.pop('target'), 'rate': arguments.pop('value')}


def get_constraint(arguments: dict[str, str]) -> dict[str, str]:
    """Return the fields of the law of a constraint."""
    lhs, rhs = arguments.pop('lhs'), arguments.pop('rhs', None)
    fields = {'constraint': lhs if rhs is None else f'{lhs} == {rhs}'}
    return fields | ({'over': arguments.pop('target')} if 'target' in arguments else {})


def get_fields(name: str, arguments: dict[str, str], label: str | None) -> dict[str, str] | None:
    """Return the fields of the law that holds the terms of a call, or `None` for one the script skips."""
    if name == 'JumpLaw':
        return get_jump(arguments, label)
    if name == 'EventLaw':
        return get_event(arguments, label)
    getters = {
        'RateLaw': get_rate,
        'NoiseLaw': get_noise,
        'UpdateLaw': get_update,
        'ConstraintLaw': get_constraint,
        'ObjectiveLaw': get_objective,
    }
    return getters[name](arguments)


def get_call(name: str, arguments: dict[str, str]) -> str | None:
    """Return the source of the law that holds the terms of a call, or `None` for one the script skips.

    A law that runs in a phase takes the name of the phase as its label, which the `laws` of the phase in the solver
    lists, so a call with both a phase and another label is skipped.
    """
    label = arguments.pop('label', None)
    phase = arguments.pop('phase', None)
    if phase is not None and label not in {None, phase}:
        return None
    label = phase if phase is not None else label
    fields = get_fields(name, arguments, label)
    if fields is None or arguments:
        return None
    law = 'StaticLaw' if name in {'ConstraintLaw', 'ObjectiveLaw'} else 'DynamicLaw'
    if label is not None and name not in {'JumpLaw', 'EventLaw'}:
        fields['label'] = label
    return f'{law}(' + ', '.join(f'{key}={value}' for key, value in fields.items()) + ')'


def get_phase_dicts(tree: ast.AST) -> list[ast.Dict]:
    """Return the dicts of phases of a tree, the values of `phases=` and of the names that end with `phases`."""
    found: list[ast.expr | None] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == 'phases':
            found.append(node.value)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(item, ast.Name) and item.id.lower().endswith('phases') for item in targets):
                found.append(node.value)
    return [item for item in found if isinstance(item, ast.Dict)]


def add_phase_laws(source: str) -> str:
    """Return a source whose phases list the laws labelled with their names, for the names the source uses again."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    offsets = get_offsets(source)
    inserts: list[tuple[int, str]] = []
    for phases in get_phase_dicts(tree):
        for key, value in zip(phases.keys, phases.values, strict=True):
            if (
                key is None
                or not isinstance(value, ast.Dict)
                or (isinstance(key, ast.Constant) and key.value == 'default')
            ):
                continue
            if any(isinstance(item, ast.Constant) and item.value == 'laws' for item in value.keys):
                continue
            name = ast.get_source_segment(source, key) or ''
            if not isinstance(key, ast.Constant | ast.Name) or source.count(name) < PHASE_USES:
                continue
            start = offsets[value.lineno] + value.col_offset + 1
            inserts.append((start, f"'laws': [{name}]" + (', ' if value.keys else '')))
    for start, text in sorted(inserts, reverse=True):
        source = source[:start] + text + source[start:]
    return DEFAULT_PHASE.sub(lambda match: f"phase{': str' if match.group(1) else ''}{match.group(2)}''", source)


def get_offsets(source: str) -> list[int]:
    """Return the offset of the start of every line of a source, by line number from 1."""
    starts = [0, 0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def rewrite_code(source: str) -> tuple[str, list[int]]:
    """Return a source with its calls rewritten, and the lines of the calls skipped."""
    skipped: list[int] = []
    for _ in range(10):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return source, skipped
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in NAMES
        ]
        offsets = get_offsets(source)
        edits: list[tuple[int, int, str]] = []
        skipped = []
        for call in calls:
            name = call.func.id if isinstance(call.func, ast.Name) else ''
            arguments = get_arguments(call, name, source)
            text = None if arguments is None else get_call(name, arguments)
            if text is None:
                skipped.append(call.lineno)
                continue
            lines = source.splitlines(keepends=True)
            end_line, end_col = call.end_lineno or call.lineno, call.end_col_offset or 0
            start = offsets[call.lineno] + len(lines[call.lineno - 1].encode()[: call.col_offset].decode())
            end = offsets[end_line] + len(lines[end_line - 1].encode()[:end_col].decode())
            edits.append((start, end, text))
        outer = [edit for edit in edits if not any(o[0] <= edit[0] and edit[1] <= o[1] and o != edit for o in edits)]
        if not outer:
            return source, skipped
        for start, end, text in sorted(outer, reverse=True):
            source = source[:start] + text + source[end:]
    return source, skipped


def get_hugged(code: str, width: int) -> str | None:
    """Return a one-line statement with the arguments of its longest law on one line of their own, if they fit."""
    if '\n' in code:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {'DynamicLaw', 'StaticLaw'}
    ]
    if not calls:
        return None
    call = max(calls, key=lambda node: (node.end_col_offset or 0) - node.col_offset)
    name = call.func.id if isinstance(call.func, ast.Name) else ''
    start, end = call.col_offset + len(name) + 1, (call.end_col_offset or 0) - 1
    indent = ' ' * (len(code) - len(code.lstrip()))
    lines = [code[:start], f'{indent}    {code[start:end]},', f'{indent}){code[end + 1 :]}']
    return '\n'.join(lines) if all(len(line) <= width for line in lines) else None


def get_wrapped(code: str, width: int) -> str:
    """Return a statement wrapped to the width, its law arguments on one line if they fit, else by black."""
    if all(len(line) <= width for line in code.split('\n')):
        return code
    hugged = get_hugged(code, width)
    if hugged is not None:
        return hugged
    try:
        mode = black.Mode(line_length=width, string_normalization=False)
        return black.format_str(code, mode=mode).rstrip('\n')
    except black.InvalidInput:
        return code


def get_joined(code: str) -> str:
    """Return a statement on one line, its lines joined inside their brackets."""
    lines = [line.strip() for line in code.split('\n')]
    joined = lines[0]
    for line in lines[1:]:
        if joined.endswith(',') and line[:1] in {')', ']', '}'}:
            joined = joined[:-1]
        glue = '' if joined[-1:] in {'(', '[', '{'} or line[:1] in {')', ']', '}'} else ' '
        joined += glue + line
    return joined


def get_breaks(code: str) -> list[int]:
    """Return the offsets after which a one-line statement may break, after its commas and opening brackets."""
    breaks: list[int] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type == tokenize.OP and token.string in {',', '(', '[', '{'}:
                breaks.append(token.end[1])
    except (tokenize.TokenError, IndentationError):
        return []
    return breaks


def get_line_filled(line: str, width: int) -> str:
    """Return one logical line filled to the width, its continuation lines indented four spaces past it."""
    indent = line[: len(line) - len(line.lstrip())]
    joined = line.strip()
    breaks = get_breaks(joined)
    lines: list[str] = []
    start, prefix = 0, indent
    while len(prefix) + len(joined) - start > width:
        fitting = [item for item in breaks if start < item <= start + width - len(prefix)]
        if not fitting:
            return line
        end = fitting[-1]
        lines.append(prefix + joined[start:end].rstrip())
        start, prefix = end + (joined[end : end + 1] == ' '), indent + '    '
    lines.append(prefix + joined[start:])
    return '\n'.join(lines)


def get_filled(code: str, width: int) -> str:
    """Return a statement filled to the width, broken as late as it fits after commas and opening brackets.

    A simple statement is joined on one line first, and a block, such as a function, has each of its long lines
    filled in place.
    """
    joined = get_joined(code)
    try:
        ast.parse(joined)
        lines = [joined]
    except SyntaxError:
        lines = code.split('\n')
    filled = '\n'.join(get_line_filled(line, width) if len(line) > width else line for line in lines)
    try:
        ast.parse(filled)
    except SyntaxError:
        return code
    return filled


def rewrite_doctests(text: str) -> tuple[str, int]:
    """Return a text with the calls in its doctest statements rewritten, and the number of statements skipped."""
    lines = text.split('\n')
    output: list[str] = []
    index, skipped = 0, 0
    while index < len(lines):
        match = DOCTEST.match(lines[index])
        if match is None:
            output.append(lines[index])
            index += 1
            continue
        indent = match.group('indent')
        statement = [lines[index][len(indent) + 4 :]]
        index += 1
        while index < len(lines) and lines[index].startswith(f'{indent}... '):
            statement.append(lines[index][len(indent) + 4 :])
            index += 1
        while index < len(lines) and lines[index] == f'{indent}...':
            statement.append('')
            index += 1
        code = '\n'.join(statement)
        new, missed = rewrite_code(code)
        skipped += len(missed)
        new = get_filled(new, WIDTH - len(indent) - 4) if new != code else new
        for number, line in enumerate(new.split('\n')):
            output.append(f'{indent}{">>>" if number == 0 else "..."} {line}'.rstrip() if line else f'{indent}...')
    return '\n'.join(output), skipped


def get_names(text: str, *, doctest: bool = False) -> tuple[set[str], set[str]]:
    """Return the law classes and the run helpers a code calls or names, or the statements of a doctest."""
    if doctest:
        names = called = {name for line in DOCTEST_LINE.findall(text) for name in re.findall(r'(\w+)\(', line)}
    else:
        try:
            tree = ast.parse(text)
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            called = {
                node.func.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            }
        except SyntaxError:
            names = called = set(re.findall(r'(?<![\w.])(\w+)\(', text))
    return names & {*NAMES, 'DynamicLaw', 'StaticLaw'}, called & {'integral', 'final'}


def update_imports(text: str, original: str, *, doctest: bool = False) -> str:
    """Return a text whose imports of the laws name the classes it uses and the helpers the rewrite adds."""
    laws_import = DOC_LAWS_IMPORT if doctest else CODE_LAWS_IMPORT
    utils_import = DOC_UTILS_IMPORT if doctest else CODE_UTILS_IMPORT
    laws, helpers = get_names(laws_import.sub('', utils_import.sub('', text)), doctest=doctest)
    helpers = {name for name in helpers if text.count(f'{name}(') > original.count(f'{name}(')}

    def get_listed(match: re.Match[str]) -> set[str]:
        return {item.strip() for item in match.group(2).strip('()').replace('\n', ',').split(',') if item.strip()}

    def replace_laws(match: re.Match[str]) -> str:
        names = get_listed(match)
        kept = {item for item in names if item not in NAMES or item in laws} | (laws & {'DynamicLaw', 'StaticLaw'})
        return f'{match.group(1)}from skcomplex.components.laws import {", ".join(sorted(kept))}' if kept else DROP

    def replace_utils(match: re.Match[str]) -> str:
        names = get_listed(match) | helpers
        return f'{match.group(1)}from skcomplex.components.laws.utils import {", ".join(sorted(names))}'

    text = laws_import.sub(replace_laws, text, count=1)
    if helpers and utils_import.search(text):
        text = utils_import.sub(replace_utils, text, count=1)
    elif helpers:
        match = laws_import.search(text)
        if match is not None:
            line = f'\n{match.group(1)}from skcomplex.components.laws.utils import {", ".join(sorted(helpers))}'
            text = text[: match.end()] + line + text[match.end() :]
    return DROPPED.sub('', text)


def get_segments(text: str, suffix: str) -> list[tuple[int, int]]:
    """Return the spans of the docstrings with examples of a Python text, or of the code blocks of a Markdown text."""
    if suffix != '.py':
        return [match.span(2) for match in FENCE.finditer(text)]
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    offsets = get_offsets(text)
    return [
        (offsets[node.lineno] + node.col_offset, offsets[node.end_lineno or node.lineno] + (node.end_col_offset or 0))
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and '>>>' in node.value
    ]


def update_all_imports(text: str, original: str, suffix: str) -> str:
    """Return a text with the imports of its code, of each docstring, and of each code block updated on their own."""
    spans, before = get_segments(text, suffix), get_segments(original, suffix)
    if len(spans) != len(before):
        return update_imports(text, original)
    for (start, end), (first, last) in sorted(zip(spans, before, strict=True), reverse=True):
        segment = update_imports(text[start:end], original[first:last], doctest=suffix == '.py')
        text = text[:start] + segment + text[end:]
    return update_imports(text, original) if suffix == '.py' else text


def rewrite_file(path: Path, *, doctests: bool = False) -> tuple[bool, list[str]]:
    """Rewrite a Python or Markdown file, and return whether it changed and where calls were skipped."""
    text = path.read_text()
    skipped: list[str] = []
    if path.suffix == '.py':
        new, missed = (text, []) if doctests else rewrite_code(text)
        lines = text.splitlines()
        skipped += [f'{path}:{line}: {lines[line - 1].strip()}' for line in missed]
        new, count = rewrite_doctests(new)
        skipped += [f'{path}: {count} doctest statements'] if count else []
    else:

        def replace(match: re.Match[str]) -> str:
            code, missed = rewrite_code(match.group(2))
            code = get_wrapped(code, WIDTH) if code != match.group(2) else code
            lines = match.group(2).splitlines()
            skipped.extend(f'{path}: {lines[line - 1].strip()}' for line in missed)
            return match.group(1) + code + match.group(3)

        new = FENCE.sub(replace, text)
    if new != text and len(PHASED.findall(new)) < len(PHASED.findall(text)):
        new = add_phase_laws(new)
    if new != text:
        new = update_all_imports(new, text, path.suffix)
        path.write_text(new)
    return new != text, skipped


def fix_imports(path: Path) -> bool:
    """Update the imports of a changed file against its committed version, and return whether it changed."""
    executable = shutil.which('git')
    if executable is None:
        return False
    committed = subprocess.run([executable, 'show', f'HEAD:{path}'], capture_output=True, text=True, check=False)
    text = path.read_text()
    if committed.returncode or committed.stdout == text:
        return False
    new = update_all_imports(text, committed.stdout, path.suffix)
    if new != text:
        path.write_text(new)
    return new != text


def main(paths: list[str]) -> None:
    """Rewrite every Python and Markdown file under the paths, and print the calls skipped."""
    doctests, imports, phases = '--doctests' in paths, '--imports' in paths, '--phases' in paths
    paths = [path for path in paths if path not in {'--doctests', '--imports', '--phases'}]
    files = [
        item
        for path in map(Path, paths)
        for item in ([path] if path.is_file() else sorted([*path.rglob('*.py'), *path.rglob('*.md')]))
    ]
    if phases:
        rephased = [path for path in files if path.read_text() != add_phase_laws(path.read_text())]
        for path in rephased:
            path.write_text(add_phase_laws(path.read_text()))
        print(f"{len(rephased)} files with the laws of their phases listed")  # noqa: T201
        return
    if imports:
        print(f'{sum(fix_imports(path) for path in files)} files with their imports updated')  # noqa: T201
        return
    changed, skipped = 0, []
    for path in files:
        done, missed = rewrite_file(path, doctests=doctests)
        changed += done
        skipped += missed
    print(f'{changed} files rewritten, {len(skipped)} calls skipped')  # noqa: T201
    print('\n'.join(skipped))  # noqa: T201


if __name__ == '__main__':
    main(sys.argv[1:])
