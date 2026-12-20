"""Share the small helpers of the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from functools import cache
from importlib import import_module
from types import ModuleType

from ..engine.problems import BaseProblem, CompositeSystem, Problem
from ..engine.runtime._utils import compile_problem
from ..errors import AnalysisError
from ..extras import EXTRAS, load_extra


@cache
def load_module(name: str, owner: str) -> ModuleType:
    """Return a module, importing it on the first call.

    The analyses import heavy optional libraries, such as `dit` or `igraph`, only when they first need them, and later
    calls return the same module at once, such as the `math` module for `load_module('math', 'entropy')`. A library of
    an optional extra raises an error naming the analysis and the extra when the extra is missing.

    Read more in the user guide, under Analyse.

    Args:
        name:
            The dotted name of the module.

        owner:
            The analysis that needs the module, such as `'entropy'`, for the error message.

    Returns:
        module:
            The imported module.

    Raises:
        MissingExtraError:
            The module belongs to an extra that is not installed.

    See Also:
        get_general_problem: Returns the problem of the general compiler of a system.

    Examples:
        >>> from skcomplex.core.analysis._utils import load_module
        >>> load_module('math', 'entropy').sqrt(4.0)
        2.0
    """
    package = name.partition('.')[0]
    extra = next((extra for extra, packages in EXTRAS.items() if package in packages), None)
    return import_module(name) if extra is None else load_extra(name, extra, owner)


def get_general_problem(system: CompositeSystem | BaseProblem, purpose: str) -> Problem:
    """Return the problem of the general compiler of a system, or the problem itself.

    The analyses that read the states, the parameters, and the laws of a system, such as `stability` or `loops`, call
    it to get the compiled problem, such as the problem of ordinary differential equations of a spring. It serves the
    analyses of an epidemic, a circuit, or an economy alike.

    Read more in the user guide, under Analyse.

    Args:
        system:
            A system, or a problem compiled from one.

        purpose:
            What needs the general compiler's problem, such as `'Linear stability'`, for the error message.

    Returns:
        problem:
            The problem of the general compiler.

    Raises:
        AnalysisError:
            A compiler of whole systems compiles the system to a problem of its own, which the work cannot read.

    See Also:
        load_module: Imports a module on the first call.

    Examples:
        >>> from skcomplex.core.analysis._utils import get_general_problem
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> trajectory = system.prepare().simulate(horizon=1.0)
        >>> get_general_problem(trajectory.problem, 'Linear stability').states.names
        ['mass.x', 'mass.x_d1']
    """
    problem = system if isinstance(system, BaseProblem) else compile_problem(system)[0]
    if isinstance(problem, Problem):
        return problem
    error_msg = (
        f'{purpose} reads the problem of the general compiler, but the system compiles to a '
        f'{type(problem).__name__} of the {problem.form} form.'
    )
    raise AnalysisError(error_msg)
