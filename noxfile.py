"""Development tasks."""

import argparse
import os
import shutil
import sys
import tomllib
from pathlib import Path

import nox

os.environ.update({'PDM_IGNORE_SAVED_PYTHON': '1'})


PYTHON_VERSIONS: list[str] = ['3.12', '3.13', '3.14']
# mkdocs-gallery reads `ast.Str`, which Python 3.14 removed.
DOCS_PYTHON: str = '3.13'
FILES: list[str] = ['src', 'tests', 'docs', 'noxfile.py']
CONVENTIONS: str = 'openspec/scripts/check_conventions.py'
# Every extra of the package but `all`, which gathers them.
EXTRAS: list[str] = [
    extra
    for extra in tomllib.loads(Path('pyproject.toml').read_text())['project']['optional-dependencies']
    if extra != 'all'
]
ALL_EXTRAS: list[str] = ['-G', 'all']
FAST_GROUPS: list[str] = ['-dG', 'tests', '-dG', 'checks', '-dG', 'formatting']
FAST_WORKERS: str = '2'
MANIFESTS: list[str] = ['pdm.lock', 'pyproject.toml']
SYSTEMS_TESTS: Path = Path('tests/systems')
CATALOG_TESTS: list[str] = ['--slow', 'tests/systems/test_catalog.py']
TEST_GROUPS: dict[str, list[str]] = {
    'core': ['--slow', 'tests', '--ignore=tests/systems'],
    'documents': ['src/skcomplex', 'README.md', 'docs/overview/user_guide'],
    'catalog-runs': [*CATALOG_TESTS, '-k', 'test_system_conforms'],
    'catalog': [*CATALOG_TESTS, 'tests/systems/test_extras.py', '-k', 'not test_system_conforms'],
    **{
        f'systems-{path.name}': ['--slow', path.as_posix()]
        for path in sorted(SYSTEMS_TESTS.iterdir())
        if (path / '__init__.py').exists()
    },
}
# The fields of the gallery, one folder of `docs/examples` each, beside the package `shared` they import.
GALLERY_FIELDS: list[str] = sorted(
    path.name
    for path in Path('docs/examples').iterdir()
    if path.is_dir() and path.name != 'shared' and path.name[0] not in '._'
)
CHANGELOG_ARGS: list[str] = [
    '--convention',
    'conventional',
    '--template',
    'path:.github/changelog.md.jinja',
    '--trailers',
    '--sections',
    'feat,fix,docs,style,refactor,tests,build,chore',
    '.',
]


def check_cli(session: nox.Session, args: list[str], default: str = 'all') -> str:
    """Check the CLI arguments.

    Arguments:
        session: The nox session.
        args: The available CLI arguments.
        default: The subcommand used when none is given.
    """
    available_args = ', '.join([f'`{arg}`' for arg in args])
    msg = f'Available subcommands are one of {available_args}.'
    session_args = list(session.posargs) or [default]
    if len(session_args) > 1 or session_args[0] not in args:
        session.skip(f'{msg} Instead `{" ".join(session_args)}` was given')
    return session_args[0]


@nox.session
def clean(session: nox.Session) -> None:
    """Clean build artifacts, cache files, and the project's virtual environment.

    Arguments:
        session: The nox session.
    """
    dir_paths = [
        '.mypy_cache',
        '.pytest_cache',
        'tests/.pytest_cache',
        'build',
        'dist',
        'htmlcov',
        'pip-wheel-metadata',
        'site',
        '__pycache__',
        'docs/generated',
        '.nox',
        '.venv',
        '.ruff_cache',
    ]
    file_patterns = ['*.rej', '.coverage*', 'coverage.xml']
    if sys.platform == 'win32' and Path(sys.prefix).resolve().is_relative_to(Path('.venv').resolve()):
        dir_paths.remove('.venv')
        session.warn(
            'Kept .venv, since Windows cannot delete the environment this task runs from. Remove it after the '
            'task exits, with `Remove-Item -Recurse -Force .venv` in PowerShell or `rmdir /s /q .venv` in cmd.',
        )
    for dir_path in dir_paths:
        shutil.rmtree(dir_path, ignore_errors=True)
    for cache_path in Path().rglob('__pycache__'):
        shutil.rmtree(cache_path, ignore_errors=True)
    for file_pattern in (*file_patterns, '*.rbl', '*.rrd'):
        for file_path in Path().rglob(file_pattern):
            if file_path.exists():
                file_path.unlink()


@nox.session(python=DOCS_PYTHON)
def docs(session: nox.Session) -> None:
    """Build or serve the documentation.

    Arguments:
        session: The nox session.
    """
    arg = check_cli(session, ['serve', 'build'], default='serve')
    session.run('pdm', 'install', '-dG', 'docs', *ALL_EXTRAS, external=True)
    # mkdocs-gallery imports MkDocs' deprecated `warning_filter` when the plugin loads, before any hook can filter it.
    env = {'PYTHONWARNINGS': "ignore:warning_filter doesn't do anything:DeprecationWarning", 'PYTHONPATH': 'docs'}
    session.run('properdocs', arg, env=env)


@nox.session(python=DOCS_PYTHON)
def gallery(session: nox.Session) -> None:
    """Run the gallery examples, capture their screenshots into the cache, and build the documentation with them.

    Arguments:
        session: The nox session.
    """
    parser = argparse.ArgumentParser(prog='nox -s gallery --')
    parser.add_argument('--backend', choices=['native', 'web'], default='native')
    parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument('--sample', action='store_true', help='run three fast systems per field only')
    arguments = parser.parse_args(session.posargs)
    session.run('pdm', 'install', '-dG', 'docs', '-dG', 'gallery', *ALL_EXTRAS, external=True)
    if arguments.backend == 'web':
        session.run('pdm', 'run', 'python', '-m', 'playwright', 'install', 'chromium', external=True)
    selection = [] if arguments.sample else ['--all']
    env = {
        'PYTHONPATH': 'docs',
        'SKCOMPLEX_GALLERY': '' if arguments.sample else 'all',
        'SKCOMPLEX_GALLERY_BACKEND': arguments.backend,
        'SKCOMPLEX_GALLERY_JOBS': str(arguments.jobs),
    }
    run = ['pdm', 'run', 'python', '-m', 'gallery_tools', 'run', '--backend', arguments.backend]
    session.run(*run, '--jobs', str(arguments.jobs), *selection, env=env, external=True)
    session.run('pdm', 'run', 'properdocs', 'build', '--strict', env=env, external=True)


@nox.session(name='gallery-run', python=DOCS_PYTHON)
@nox.parametrize('field', GALLERY_FIELDS)
def gallery_run(session: nox.Session, field: str) -> None:
    """Run the gallery scripts of one field and their checks, without screenshots or the site.

    Arguments:
        session: The nox session.
        field: The field, a folder of `docs/examples`.
    """
    session.run('pdm', 'install', '-dG', 'gallery', *ALL_EXTRAS, external=True)
    jobs = str(max(1, (os.cpu_count() or 2) // 2))
    run = ['pdm', 'run', 'python', '-m', 'gallery_tools', 'run', '--all', '--no-capture', '--field', field]
    session.run(*run, '--jobs', jobs, env={'PYTHONPATH': 'docs'}, external=True)


@nox.session(python=PYTHON_VERSIONS[-1])
@nox.parametrize('file', FILES)
def formatting(session: nox.Session, file: str) -> None:
    """Format the code.

    Arguments:
        session: The nox session.
        file: The file to be formatted.
    """
    arg = check_cli(session, ['all', 'code', 'docstrings'])
    session.run('pdm', 'install', '-dG', 'formatting', '--no-default', external=True)
    # Docstrings first, so the code formatter has the last word on layout.
    if arg in ['docstrings', 'all']:
        session.run('pydocstringformatter', file)
    if arg in ['code', 'all']:
        session.run('black', file)


@nox.session(python=PYTHON_VERSIONS)
@nox.parametrize('file', FILES)
def checks(session: nox.Session, file: str) -> None:
    """Check code quality, dependencies, type annotations, the conventions, or the specs.

    Arguments:
        session: The nox session.
        file: The file to be checked.
    """
    arg = check_cli(session, ['all', 'quality', 'dependencies', 'types', 'security', 'docs', 'conventions', 'specs'])
    session.run('pdm', 'install', '-dG', 'checks', '--no-default', external=True)
    if arg in ['quality', 'all']:
        session.run('ruff', 'check', file)
        if file == 'src':
            session.run('lint-imports', env={'PYTHONPATH': 'src'})
            session.run('vulture')
    if arg in ['types', 'all']:
        session.run('mypy', file)
    if arg in ['security', 'all']:
        session.run('bandit', '-c', 'pyproject.toml', '-r', file, '-x', 'docs/gallery_tools')
        if file == 'docs':
            # The gallery tools run the installed Rerun viewer in a subprocess.
            session.run('bandit', '-c', 'pyproject.toml', '-r', 'docs/gallery_tools', '-s', 'B101,B404,B603')
    if arg in ['docs', 'all'] and file == 'src':
        session.run('interrogate', file)
        session.run('pydoclint', file)
    if arg in ['dependencies', 'all']:
        requirements_path = (Path(session.create_tmp()) / 'requirements.txt').as_posix()
        # The runtime dependencies are the default group and the extras, so only the development groups leave them out.
        args_groups = [['--prod', *ALL_EXTRAS]]
        args_groups += [['-dG', group, '--no-default'] for group in ['tests', 'docs', 'maintenance']]
        requirements_types = zip(FILES, args_groups, strict=True)
        args = [
            'pdm',
            'export',
            '-f',
            'requirements',
            '--without-hashes',
            '--pyproject',
            '-o',
            requirements_path,
        ]
        session.run(*(args + dict(requirements_types)[file]), external=True)
        config = tomllib.loads(Path('pyproject.toml').read_text())
        ignored = config.get('tool', {}).get('pip-audit', {}).get('ignore-vulns', [])
        ignore_args = [flag for vuln in ignored for flag in ('--ignore-vuln', vuln)]
        session.run('pip-audit', '-r', requirements_path, *ignore_args)
        session.run('deptry', 'src', 'tests')
    if arg in ['conventions', 'all'] and file == 'src' and session.python == PYTHON_VERSIONS[0]:
        session.run('ruff', 'check', CONVENTIONS)
        session.run('mypy', CONVENTIONS)
        # The checks import the package, so they run in the project environment, which keeps its runtime dependencies
        # away from the type checker of this one.
        env = {'PDM_IGNORE_ACTIVE_VENV': '1'}
        session.run('pdm', 'install', '--prod', *ALL_EXTRAS, env=env, external=True)
        session.run('pdm', 'run', 'python', CONVENTIONS, env=env, external=True)
    if arg in ['specs', 'all'] and file == 'src' and session.python == PYTHON_VERSIONS[0]:
        session.run('openspec', 'validate', '--specs', '--strict', external=True)


def is_stale(session: nox.Session) -> bool:
    """Return whether the lock or the manifest changed since the environment of a session was last synced.

    Arguments:
        session: The nox session.

    Returns:
        stale:
            Whether the environment has no stamp, or the stamp is older than `pdm.lock` or `pyproject.toml`.
    """
    stamp = Path(session.virtualenv.location) / 'synced'
    return not stamp.exists() or any(Path(name).stat().st_mtime > stamp.stat().st_mtime for name in MANIFESTS)


@nox.session(python=PYTHON_VERSIONS, reuse_venv=True)
def fast(session: nox.Session) -> None:
    """Run the checks and the fast unit tests of the core, which answer within a minute.

    Arguments:
        session: The nox session.
    """
    # The core with the test, check, and format tools only, synced again only when the lock or the manifest changed.
    if is_stale(session):
        session.run('pdm', 'sync', '--clean', *FAST_GROUPS, external=True)
        (Path(session.virtualenv.location) / 'synced').touch()
    session.run('ruff', 'check', *FILES)
    session.run('black', '--check', '--quiet', *FILES)
    session.run('mypy', 'src')
    session.run('pytest', '-n', FAST_WORKERS, '-p', 'no:cacheprovider')


def run_test_groups(session: nox.Session, groups: list[str]) -> None:
    """Run groups of the tests in the core install with the reference libraries, and coverage.

    Each group runs in workers of its own, since the compiled code of a worker stays in its memory until it exits, and
    a run of every system test in the same workers starves a CI runner of memory.

    Arguments:
        session: The nox session.
        groups: The names of the groups of `TEST_GROUPS` that run.
    """
    session.run('pdm', 'sync', '--clean', '-dG', 'tests', '-dG', 'references', external=True)
    env = {'COVERAGE_FILE': f'.coverage.{session.python}'}
    options = ['-n', 'auto', '--cov=src', '--cov=tests', '--cov-append']
    if session.posargs:
        session.run('pytest', *options, '--slow', '-k', *session.posargs, env=env)
    else:
        for group in groups:
            session.run('pytest', *options, *TEST_GROUPS[group], env=env)


@nox.session(python=PYTHON_VERSIONS)
def tests(session: nox.Session) -> None:
    """Run the tests in the core install, with the tests of the extras skipped, and coverage.

    Arguments:
        session: The nox session.
    """
    run_test_groups(session, list(TEST_GROUPS))
    session.run('coverage', 'combine')
    session.run('coverage', 'report')
    session.run('coverage', 'html')
    session.run('coverage', 'xml')


@nox.session(python=PYTHON_VERSIONS)
@nox.parametrize('group', list(TEST_GROUPS))
def suite(session: nox.Session, group: str) -> None:
    """Run one group of the tests of the `tests` session, as the nightly workflow does in a job per group.

    Arguments:
        session: The nox session.
        group: The group of `TEST_GROUPS` that runs.
    """
    run_test_groups(session, [group])
    session.run('coverage', 'report', env={'COVERAGE_FILE': f'.coverage.{session.python}'})


@nox.session(python=PYTHON_VERSIONS[-1])
@nox.parametrize('extra', EXTRAS)
def extras(session: nox.Session, extra: str) -> None:
    """Run the tests of an extra in the core install with that extra, and coverage.

    Arguments:
        session: The nox session.
        extra: The extra whose tests run.
    """
    session.run('pdm', 'sync', '--clean', '-dG', 'tests', '-G', extra, external=True)
    env = {'COVERAGE_FILE': f'.coverage.{extra}'}
    # A test that hangs fails after 20 minutes with the stacks of its threads, far above the slowest test.
    options = ['-n', 'auto', '--cov=src', '--cov=tests', '--slow', '--extra', extra, '--timeout', '1200']
    session.run('pytest', *options, 'tests', 'src/skcomplex', 'docs/overview/user_guide', *session.posargs, env=env)
    session.run('coverage', 'report', env=env)


def install_changelog(session: nox.Session) -> None:
    """Install the changelog tools without touching a tracked file.

    PDM's uv installer swaps `pyproject.toml` for a generated file while it runs, and leaves that file behind when
    another PDM command in the same checkout overlaps it, so the tools install with PDM's own installer.

    Arguments:
        session: The nox session.
    """
    env = {'PDM_USE_UV': 'false'}
    session.run('pdm', 'install', '-dG', 'changelog', '--no-default', '--frozen-lockfile', env=env, external=True)


@nox.session(python=PYTHON_VERSIONS[-1])
def changelog(session: nox.Session) -> None:
    """Preview the changelog, with the unreleased commits under "Unreleased", or write it with `-- --write`.

    Arguments:
        session: The nox session.
    """
    arg = check_cli(session, ['preview', '--write'], default='preview')
    install_changelog(session)
    output = ['--output', 'CHANGELOG.md'] if arg == '--write' else []
    session.run('git-changelog', *CHANGELOG_ARGS, *output)


@nox.session(python=PYTHON_VERSIONS[-1])
def release(session: nox.Session) -> None:
    """Kick off a release process.

    Arguments:
        session: The nox session.
    """
    install_changelog(session)
    session.run('git-changelog', *CHANGELOG_ARGS, '--bump', 'auto', '--output', 'CHANGELOG.md')
    version = str(session.run('git-changelog', *CHANGELOG_ARGS, '--bump', 'auto', '--bumped-version', silent=True))
    version = version.strip()

    # Create release branch and commit changelog
    session.run('git', 'checkout', '-b', f'release_{version}', external=True)
    session.run('git', 'add', 'CHANGELOG.md', external=True)
    session.run('git', 'commit', '-m', f'chore: Release {version}', '--allow-empty', external=True)
    session.run('git', 'push', '-u', 'origin', f'release_{version}', external=True)

    # Create and merge PR from release branch to main
    session.run(
        'gh',
        'pr',
        'create',
        '--base',
        'main',
        '--title',
        f'chore: Release {version}',
        '--body',
        f'Release {version}. The changes are listed in CHANGELOG.md.',
        external=True,
    )
    session.run('gh', 'pr', 'checks', '--watch', '--fail-fast', external=True)
    session.run('gh', 'pr', 'merge', '--merge', '--delete-branch', external=True)

    # Create and push the release tag, which is what the pipeline reacts to
    session.run('git', 'checkout', 'main', external=True)
    session.run('git', 'pull', '--rebase', external=True)
    session.run('git', 'tag', version, external=True)
    session.run('git', 'push', 'origin', version, external=True)
