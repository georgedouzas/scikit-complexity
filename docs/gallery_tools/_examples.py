"""Scaffold, find, and check the gallery examples.

There is one script per ready-made system, within a budget.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import ast
import functools
import math
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from ._errors import GalleryError
from ._settings import Budget

EXAMPLE_PREFIX = 'plot_'
SHARED_PACKAGE = 'shared'
SHARED_CHECKS = 'shared.checks'
TIME_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Example:
    """Gallery example of one system.

    Args:
        path:
            The path of the script.

        system:
            The name of the system the script sets in its `SYSTEM` constant.
    """

    path: Path
    system: str


def _system_of(path: Path) -> str | None:
    """Return the value of the `SYSTEM` constant of a script.

    It returns `None` when the script sets none.
    """
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        if any(isinstance(target, ast.Name) and target.id == 'SYSTEM' for target in node.targets):
            return str(node.value.value)
    return None


def shared_modules(path: Path, examples: Path) -> dict[str, Path]:
    """Return the modules of the gallery package `shared` a script imports, with their source files.

    The checks every script imports, `shared.checks`, are left out.

    Args:
        path:
            The path of the script.

        examples:
            The root of the examples, which holds the package `shared`.

    Returns:
        modules:
            The source file of every imported module by its dotted name, sorted by name.

    Examples:
        >>> from pathlib import Path
        >>> from gallery_tools import shared_modules
        >>> script = Path('docs/examples/physics/statistical_mechanics/plot_quantum_heisenberg.py')
        >>> list(shared_modules(script, Path('docs/examples')))
        ['shared.physics.quantum']
    """
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    modules = {}
    for name in sorted(names):
        parts = name.split('.')
        if parts[0] != SHARED_PACKAGE or name == SHARED_CHECKS:
            continue
        module = examples.joinpath(*parts).with_suffix('.py')
        package = examples.joinpath(*parts, '__init__.py')
        source = module if module.exists() else package
        if source.exists():
            modules[name] = source
    return modules


def script_sources(path: Path) -> list[Path]:
    """Return the source files that can change the screenshots of a gallery script.

    These are the script, the checks of the gallery package `shared`, the other modules of `shared` the script imports,
    directly or through one another, and the files of the core package, which compiles, runs, and logs every system.
    The root of the examples is the nearest folder above the script that holds `shared`.

    Args:
        path:
            The path of the script.

    Returns:
        paths:
            The script, the shared checks, the other shared modules sorted, and the Python files of the core sorted.

    Examples:
        >>> from pathlib import Path
        >>> from gallery_tools import script_sources
        >>> script = Path('docs/examples/physics/statistical_mechanics/plot_quantum_heisenberg.py')
        >>> sources = script_sources(script)
        >>> sources[0].name, any(source.name == 'quantum.py' for source in sources), sources[-1].parent.name
        ('plot_quantum_heisenberg.py', True, 'core')
    """
    examples = next(parent for parent in path.absolute().parents if (parent / SHARED_PACKAGE).is_dir())
    found: dict[str, Path] = {}
    pending = [path]
    while pending:
        new = {name: source for name, source in shared_modules(pending.pop(), examples).items() if name not in found}
        found.update(new)
        pending.extend(new.values())
    checks = examples.joinpath(*SHARED_CHECKS.split('.')).with_suffix('.py')
    return [path, checks, *sorted(found.values()), *sorted(Path(str(files('skcomplex.core'))).rglob('*.py'))]


@functools.cache
def find_examples(folder: Path) -> list[Example]:
    """Return the gallery examples under a folder, sorted by path.

    Args:
        folder:
            The root of the examples, with one folder per field and subfield.

    Returns:
        examples:
            The scripts named `plot_<name>.py` that set a `SYSTEM` constant.

    Examples:
        >>> from pathlib import Path
        >>> from gallery_tools import find_examples
        >>> examples = find_examples(Path('docs/examples'))
        >>> next(example for example in examples if example.system == 'lorenz').path.parent.name
        'dynamical_systems'
    """
    examples = []
    for path in sorted(folder.rglob(f'{EXAMPLE_PREFIX}*.py')):
        system = _system_of(path)
        if system is not None:
            examples.append(Example(path, system))
    return examples


def gallery_interval(until: float, dt: float, max_frames: int) -> int:
    """Return the logging interval that keeps a run within a number of frames.

    The interval also logs the last frame of the run.

    Args:
        until:
            The simulated time of the run.

        dt:
            The simulated time between frames.

        max_frames:
            The largest number of logged frames, the first one included.

    Returns:
        interval:
            The smallest interval that keeps the frames within the limit, preferring one that divides the number of
            steps so the final state is logged.

    Examples:
        >>> from gallery_tools import gallery_interval
        >>> gallery_interval(50.0, 0.1, 300), gallery_interval(10.0, 1.0, 300)
        (2, 1)
    """
    steps = max(1, math.ceil(until / dt - TIME_TOLERANCE))
    smallest = max(1, math.ceil(steps / (max_frames - 1)))
    for interval in range(smallest, 2 * smallest + 1):
        if steps % interval == 0:
            return interval
    return smallest


def check_budget(name: str, frames: int, size: int, seconds: float | None, budget: Budget) -> None:
    """Raise an error when an example ran beyond its budget.

    Args:
        name:
            The name of the example.

        frames:
            The number of logged frames.

        size:
            The size in bytes of the recording.

        seconds:
            The run time, or `None` when it was not measured.

        budget:
            The budget.

    Raises:
        GalleryError:
            A limit of the budget is exceeded, named with the example.

    Examples:
        >>> from gallery_tools import Budget, check_budget
        >>> check_budget('plot_lorenz', 301, 1000, 1.0, Budget())
        Traceback (most recent call last):
        ...
        gallery_tools._errors.GalleryError: plot_lorenz exceeds the budget: 301 frames, more than 300.
    """
    exceeded = []
    if frames > budget.max_frames:
        exceeded.append(f'{frames} frames, more than {budget.max_frames}')
    if size > budget.max_bytes:
        exceeded.append(f'a recording of {size} bytes, more than {budget.max_bytes}')
    if seconds is not None and seconds > budget.max_seconds:
        exceeded.append(f'a run of {seconds:.1f} seconds, more than {budget.max_seconds:.0f}')
    if exceeded:
        error_msg = f'{name} exceeds the budget: {"; ".join(exceeded)}.'
        raise GalleryError(error_msg)
