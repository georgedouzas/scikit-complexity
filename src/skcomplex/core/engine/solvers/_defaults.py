"""Name the solver that runs a problem of each form when no solver is passed."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...enums import FormKind
from ._base import BaseSolver
from ._fractional import FractionalSolver
from ._gillespie import GillespieSolver
from ._gradient_descent import GradientDescentSolver
from ._lattice import LatticeSolver
from ._lindblad import LindbladSolver
from ._maps import IterationSolver
from ._mesa import MesaSolver
from ._renewal import RenewalSolver
from ._root import RootSolver
from ._scipy_ode import ScipyODESolver
from ._sde import SDESolver

DEFAULT_SOLVERS: dict[FormKind, type[BaseSolver]] = {
    FormKind.ODE: ScipyODESolver,
    FormKind.SDE: SDESolver,
    FormKind.JUMP: GillespieSolver,
    FormKind.RENEWAL: RenewalSolver,
    FormKind.DISCRETE: IterationSolver,
    FormKind.FRACTIONAL: FractionalSolver,
    FormKind.LATTICE: LatticeSolver,
    FormKind.MONTE_CARLO: LatticeSolver,
    FormKind.AGENT: MesaSolver,
    FormKind.LEARNING: GradientDescentSolver,
    FormKind.STATIC: RootSolver,
    FormKind.OPERATOR: LindbladSolver,
}
