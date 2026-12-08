"""Generate the API pages and navigation.

Each page documents exactly the names that the `__all__` of its module exports, so the reference holds every public
name and no private one.
"""

import ast
from pathlib import Path

import mkdocs_gen_files


def read_exports(path: Path) -> list[str]:
    """Return the names that the `__all__` of a module lists, or none when it has no `__all__`."""
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.AnnAssign | ast.Assign) and node.value is not None:
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            if any(isinstance(target, ast.Name) and target.id == '__all__' for target in targets):
                return list(ast.literal_eval(node.value))
    return []


nav = mkdocs_gen_files.nav.Nav()
exclude_modules: list[str] = []

paths = sorted(Path('src').rglob('*.py'))
paths = [
    path
    for path in paths
    if not any(part.startswith('_') for part in path.parts[:-1])
    and (path.parts[-1] == '__init__.py' or not path.parts[-1].startswith('_'))
]
for path in paths:
    module_path = path.relative_to('src').with_suffix('')
    doc_path = path.relative_to(Path('src', 'skcomplex')).with_suffix('.md')
    full_doc_path = Path('api', doc_path)

    parts = tuple(module_path.parts)

    if parts[-1] == '__init__':
        parts = parts[:-1]
        doc_path = doc_path.with_name('index.md')
        full_doc_path = full_doc_path.with_name('index.md')

    ident = '.'.join(parts)
    if ident not in exclude_modules:
        nav[parts] = doc_path.as_posix()

        with mkdocs_gen_files.open(full_doc_path, 'w') as fd:
            modules = {child.stem for child in path.parent.iterdir()} if path.name == '__init__.py' else set()
            members = ''.join(f'\n        - {name}' for name in read_exports(path) if name not in modules)
            fd.write(f'::: {ident}\n    options:\n      members:{members or " []"}\n')

        mkdocs_gen_files.set_edit_path(full_doc_path, Path('../') / path)
