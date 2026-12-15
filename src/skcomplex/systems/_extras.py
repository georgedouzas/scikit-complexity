"""Import the optional libraries that some systems need."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import ModuleType

from ..core.extras import load_extra


def import_extra(module: str, system: str, extra: str) -> ModuleType:
    """Return a module of an optional extra.

    When the extra is missing, it raises an error naming the system, the extra, and the install command.

    Args:
        module:
            The dotted name of the module.

        system:
            The name of the system that needs the module.

        extra:
            The name of the optional extra that holds the module.

    Returns:
        module:
            The imported module.

    Raises:
        MissingExtraError:
            A library of the extra is not installed.

        ValidationError:
            The extra does not exist.

    Examples:
        >>> from skcomplex.core.extras import has_extra
        >>> from skcomplex.systems import import_extra
        >>> bio = import_extra('Bio', 'structures', 'biology-structures') if has_extra('biology-structures') else None
        >>> bio is None or bio.__name__ == 'Bio'
        True
    """
    return load_extra(module, extra, f'The system {system}')
