"""Load the libraries of the optional extras of the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from importlib import import_module
from importlib.util import find_spec
from types import MappingProxyType, ModuleType

from .errors import MissingExtraError, ValidationError

EXTRAS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        'physics-particles': ('lammps',),
        'physics-quantum': ('qutip',),
        'physics-relativity': ('einsteinpy',),
        'biology-metabolism': ('cobra', 'straindesign', 'micom'),
        'biology-structures': ('Bio', 'mdtraj'),
        'biology-rna': ('RNA',),
        'finite-elements': ('skfem',),
        'algebra': ('passagemath_gap', 'passagemath_groups', 'passagemath_polyhedra', 'pysat'),
        'analysis': ('antropy', 'ordpy', 'nolds', 'powerlaw', 'ennemi', 'mrestimator', 'pydtmc', 'dit', 'igraph'),
        'learning': ('jax', 'optax', 'diffrax', 'pysindy', 'pydmd', 'reservoirpy'),
        'inference': (
            'SALib',
            'optuna',
            'pyabc',
            'numpyro',
            'pypesto',
            'jax',
            'optax',
            'diffrax',
            'pysindy',
            'pydmd',
            'reservoirpy',
        ),
        'optimization': ('pymoo',),
        'exchange': ('pysd',),
    },
)

__all__: list[str] = ['EXTRAS', 'has_extra', 'load_extra']


def _get_modules(extra: str) -> tuple[str, ...]:
    """Return the top-level modules of an extra."""
    if extra not in EXTRAS:
        error_msg = f"There is no extra '{extra}'. The extras are {', '.join(EXTRAS)}."
        raise ValidationError(error_msg)
    return EXTRAS[extra]


def _is_installed(name: str) -> bool:
    """Return whether a top-level module can be found, without importing it."""
    try:
        return find_spec(name) is not None
    except ImportError:
        return False


def has_extra(extra: str) -> bool:
    """Return whether every library of an optional extra is installed.

    It looks the top-level modules of the extra up without importing them, such as `qutip` for the extra
    `physics-quantum`.

    Read more in the user guide, under Install.

    Args:
        extra:
            The name of the extra, such as `'quantum'` or `'particles'`.

    Returns:
        installed:
            Whether every library of the extra is installed.

    Raises:
        ValidationError:
            The extra does not exist.

    See Also:
        load_extra: Imports a module of an extra, naming the extra when it is missing.

    Examples:
        >>> from skcomplex.core.extras import has_extra
        >>> isinstance(has_extra('physics-quantum'), bool)
        True
    """
    return all(_is_installed(name) for name in _get_modules(extra))


def load_extra(module: str, extra: str, owner: str) -> ModuleType:
    """Return a module that an optional extra installs, importing it.

    When a library of the extra is missing, it raises an error naming the owner, the extra, and the install command. An
    error raised while an installed library imports is raised unchanged.

    Read more in the user guide, under Install.

    Args:
        module:
            The dotted name of the module, such as `'lammps'` or a private module of the package that imports it.

        extra:
            The name of the extra that holds the libraries of the module.

        owner:
            What needs the module, such as `'LammpsSolver'`, for the error message.

    Returns:
        module:
            The imported module.

    Raises:
        MissingExtraError:
            A library of the extra is not installed.

        ValidationError:
            The extra does not exist.

    See Also:
        has_extra: Returns whether every library of an extra is installed.

    Examples:
        >>> from skcomplex.core.extras import has_extra, load_extra
        >>> qutip = load_extra('qutip', 'physics-quantum', 'SpinElement') if has_extra('physics-quantum') else None
        >>> qutip is None or qutip.__name__ == 'qutip'
        True
    """
    if not has_extra(extra):
        error_msg = f"{owner} needs the extra '{extra}'. Install it with `pip install 'scikit-complexity[{extra}]'`."
        raise MissingExtraError(error_msg)
    return import_module(module)
