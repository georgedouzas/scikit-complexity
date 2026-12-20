"""Check that every example the gallery ran has a screenshot as its thumbnail.

The check runs after the gallery is generated.
"""

import ast
import contextlib
import functools
import io
import logging
import os
import pprint
import re
import sys
import warnings
from importlib.machinery import SourceFileLoader
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
from gallery_tools import (
    build_from_environment,
    check_coverage,
    find_examples,
    gallery_jobs,
    is_worker,
    run_stale,
    shared_modules,
    stale_scripts,
)
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.exceptions import PluginError
from mkdocs.plugins import event_priority
from mkdocs.structure.files import Files
from mkdocs.structure.pages import Page
from mkdocs_gallery import glr_path_static

from skcomplex.core.base import BaseConfig
from skcomplex.core.components.base import BaseComponent

LOGGER = logging.getLogger('mkdocs.plugins.skcomplex_gallery')
DOCS = Path(str(files('gallery_tools'))).parent
EXAMPLES = DOCS / 'examples'
GALLERY_PAGES = 'generated/gallery/'
SYSTEMS_NAVIGATION = 'systems/SUMMARY.md'
USER_GUIDE = 'overview/user_guide/'
FAMILIES = 'components/'
SHOW_EXPRESSION = '_show_expression'
PYTHON_BLOCK = re.compile(r'^```python(?P<continuation> continuation)?\n(?P<code>.*?)^```$', re.MULTILINE | re.DOTALL)
RUNNING_TIME = '**Total running time of the script:**'
EMPTY_SUBSECTION = re.compile(r'^## [^\n]*\n\s*<div class="mkd-glr-clear"></div>\s*<!-- \S+ -->\n*', re.MULTILINE)


# mkdocs-gallery 0.10.4, its latest release, still reads docstrings through `ast.Str` and `.s`, which Python 3.12
# deprecates, so every parsed example logs two warnings. Silence only those, only from mkdocs-gallery.
for message in (r'ast\.Str is deprecated', r'Attribute s is deprecated'):
    warnings.filterwarnings('ignore', message=message, category=DeprecationWarning, module=r'mkdocs_gallery\.')


def _without_empty_sections(nav: list[object]) -> list[object]:
    """Return a navigation without the sections that hold no page.

    They are those of the subfields a sample build leaves out.
    """
    kept: list[object] = []
    for item in nav:
        if isinstance(item, dict):
            sections = {
                title: _without_empty_sections(pages) if isinstance(pages, list) else pages
                for title, pages in item.items()
            }
            section = {title: pages for title, pages in sections.items() if pages != []}
            if section:
                kept.append(section)
        else:
            kept.append(item)
    return kept


@functools.cache
def _scripts_of_examples() -> dict[str, Path]:
    """Return the script of every example, by its name."""
    return {example.path.stem: example.path for example in find_examples(EXAMPLES)}


def _write_shared_code(script: Path, repository: str) -> str:
    """Return the section that links the source of every module of `shared` a script imports, or nothing."""
    modules = shared_modules(script, EXAMPLES)
    if not modules:
        return ''
    links = '\n'.join(
        f'- [`{name}`]({repository}/blob/main/{source.relative_to(DOCS.parent).as_posix()})'
        for name, source in modules.items()
    )
    return f'## Shared code\n\nThe script imports these modules of the gallery package `shared`:\n\n{links}\n\n'


def _show_expression(value: object) -> None:
    """Print the value of an expression of a block, as a Python prompt does.

    A step that returns its object is not printed.

    Args:
        value:
            The value of the expression.
    """
    if value is None or isinstance(value, BaseConfig | BaseComponent):
        return
    with np.printoptions(legacy='1.25'):
        text = value if isinstance(value, str) else pprint.pformat(value, width=118, compact=True, sort_dicts=False)
    sys.stdout.write(f'{text}\n')


def _with_shown_expressions(code: str) -> str:
    """Return the source of a block with the values of its expressions shown.

    The values shown are those of every expression statement at its top level.

    Args:
        code:
            The source of the block.

    Returns:
        code:
            The source that shows the expressions.
    """
    tree = ast.parse(code)
    for statement in tree.body:
        if isinstance(statement, ast.Expr):
            statement.value = ast.Call(ast.Name(SHOW_EXPRESSION, ast.Load()), [statement.value], [])
    return ast.unparse(tree)


def _with_executed_code(markdown: str, page: str) -> str:
    """Return the Markdown of a guide or a component page with the values of its expressions.

    The values of the expressions of its Python blocks are shown below them. A block runs in a module of its own,
    registered as a real one because observables pickle the functions of a block, and a block that continues another
    runs in the module of that block. The source stays plain, so it reads and tests as it is.

    Args:
        markdown:
            The Markdown of the page.

        page:
            The path of the page, relative to the documentation.

    Returns:
        markdown:
            The Markdown with a code block of its output after each Python block that shows a value.

    Raises:
        PluginError:
            A block fails, so the page cannot show a result that its code does not give.
    """
    prefix = re.sub(r'\W', '_', page.removesuffix('.md'))
    modules = [ModuleType(f'{prefix}_block_0')]

    def executed(block: re.Match[str]) -> str:
        if not block.group('continuation'):
            modules.append(ModuleType(f'{prefix}_block_{len(modules)}'))
        module = modules[-1]
        sys.modules[module.__name__] = module
        vars(module)[SHOW_EXPRESSION] = _show_expression
        output = io.StringIO()
        with TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(output):
            path = Path(folder) / 'block.py'
            path.write_text(_with_shown_expressions(block.group('code')))
            try:
                SourceFileLoader(module.__name__, str(path)).exec_module(module)
            except Exception as error:
                line = markdown[: block.start()].count('\n') + 1
                error_msg = f'The Python block at line {line} of {page} failed: {error}'
                raise PluginError(error_msg) from error
        printed = output.getvalue().rstrip()
        return f'{block.group(0)}\n\n```\n{printed}\n```' if printed else block.group(0)

    return PYTHON_BLOCK.sub(executed, markdown)


def on_page_markdown(markdown: str, page: Page, config: MkDocsConfig, **kwargs: object) -> str:
    """Run the blocks of a guide or a component page, or tidy a gallery page.

    For an example page, it also links the source of the modules of the gallery package `shared` the script imports.

    Args:
        markdown:
            The Markdown of the page.

        page:
            The page.

        config:
            The configuration of the site, with the URL of the repository.

        **kwargs:
            The other arguments of the event.

    Returns:
        markdown:
            The Markdown without the empty subsections, with the links to the shared code of an example.
    """
    if page.file.src_uri.startswith((USER_GUIDE, FAMILIES)):
        return _with_executed_code(markdown, page.file.src_uri)
    script = _scripts_of_examples().get(Path(page.file.src_uri).stem)
    if script is None or not page.file.src_uri.startswith(GALLERY_PAGES):
        return EMPTY_SUBSECTION.sub('', markdown)
    head, marker, tail = markdown.partition(RUNNING_TIME)
    return f'{head}{_write_shared_code(script, str(config.repo_url).rstrip("/"))}{marker}{tail}'


@event_priority(-200)
def on_files(files: Files, **kwargs: object) -> Files:
    """Remove the navigation file of the systems.

    The build thus does not publish it as a page. The low priority runs this after `literate-nav`, which reads the file
    at priority -100.

    Args:
        files:
            The files of the documentation.

        **kwargs:
            The other arguments of the event.

    Returns:
        files:
            The files without the navigation file of the systems.
    """
    files.remove(files.src_uris[SYSTEMS_NAVIGATION])
    return files


@event_priority(-100)
def on_config(config: MkDocsConfig, **kwargs: object) -> MkDocsConfig:
    """Run the stale gallery examples on worker processes before `mkdocs-gallery` walks the galleries.

    The workers write the pages and checksums of their examples, so the serial pass of `mkdocs-gallery` finds them up
    to date. The checksums of the examples that failed are removed, so the serial pass runs them again and reports the
    error. A worker itself runs no pass.

    Args:
        config:
            The documentation configuration, after `mkdocs-gallery` parsed its own.

        **kwargs:
            The other arguments of the event.

    Returns:
        config:
            The configuration, unchanged.
    """
    if is_worker(os.environ) or 'gallery' not in config.plugins:
        return config
    gallery_conf = config.plugins['gallery'].config
    run_stale(Path(config.config_file_path), stale_scripts(gallery_conf, config), gallery_jobs(os.environ))
    build = build_from_environment(Path(str(files('gallery_tools'))).parent)
    build.forget(build.failed_pages())
    return config


def on_pre_build(config: MkDocsConfig, **kwargs: object) -> None:
    """Fail the build on a failed, unscreenshotted, or orphan example.

    A run example without a screenshot fails it too, and with strict any gap does. The checksums of the failed examples
    and of those without a screenshot are removed first, so the next build runs them again.

    Args:
        config:
            The documentation configuration.

        **kwargs:
            The other arguments of the event.

    Raises:
        PluginError:
            A run example failed or has no screenshot, or an example is an orphan, or, in a strict build, a registered
            system has no example or, when every example runs, an example has no screenshot.
    """
    config['nav'] = _without_empty_sections(config['nav'])
    build = build_from_environment(Path(str(files('gallery_tools'))).parent)
    errors = build.failed_pages()
    build.forget(errors)
    if errors:
        names = ', '.join(example.path.stem for example in errors)
        error_msg = f'These gallery examples failed and show an error on their page: {names}.'
        raise PluginError(error_msg)
    failing, waiting = build.missing_screenshots(Path(glr_path_static()) / 'no_image.png')
    build.forget(failing)
    if failing:
        names = ', '.join(example.path.stem for example in failing)
        error_msg = f'These gallery examples ran but have no screenshot as their thumbnail: {names}.'
        raise PluginError(error_msg)
    coverage = check_coverage(build.examples)
    if coverage.orphans:
        error_msg = f'These gallery examples name no registered system or are misplaced: {", ".join(coverage.orphans)}.'
        raise PluginError(error_msg)
    problems = coverage.problems([example.path.stem for example in waiting] if build.run_all else [])
    if problems and config.get('strict'):
        raise PluginError(' '.join(problems))
    for problem in problems:
        LOGGER.warning(problem)
