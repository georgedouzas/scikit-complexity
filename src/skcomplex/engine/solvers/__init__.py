"""Define the solvers that move compiled problems forward in time.

A system picks the solver of the form its laws make, such as `ScipyODESolver` for the growth of a population or
`GillespieSolver` for the jumps of a few molecules, and takes another with `solver=`, such as
`LogisticGrowthSystem(solver=RungeKuttaSolver(dt=0.01))`.
"""

from ._base import BaseSolver
from ._cosimulation import CoSimulationSolver
from ._external import ExternalSolver
from ._fractional import FractionalSolver
from ._fractional_euler_maruyama import FractionalEulerMaruyamaSolver
from ._gillespie import GillespieSolver
from ._gradient_descent import GradientDescentSolver
from ._gradient_flow import GradientFlowSolver
from ._jump_trajectories import JumpTrajectoriesSolver
from ._kinetics import KineticSolver
from ._lammps import LammpsSolver
from ._lattice import LatticeSolver
from ._lindblad import LindbladSolver
from ._linear_sde import ExactLinearSDESolver
from ._maps import IterationSolver
from ._mesa import AgentView, MesaSolver, SystemView
from ._metropolis import MetropolisSolver
from ._minimize import MinimizeSolver
from ._operator import OperatorSolver
from ._optimal_control import OptimalControlSolver
from ._renewal import RenewalSolver
from ._root import RootSolver
from ._runge_kutta import RungeKuttaSolver
from ._scipy_ode import ScipyODESolver
from ._sde import SDESolver
from ._semi_lagrangian import SemiLagrangianSolver
from ._solver import Solver
from ._split import SplitSolver
from ._strang_splitting import StrangSplittingSolver
from ._symplectic import SymplecticSolver
from ._unitary import UnitarySolver

__all__: list[str] = [
    'AgentView',
    'BaseSolver',
    'CoSimulationSolver',
    'ExactLinearSDESolver',
    'ExternalSolver',
    'FractionalEulerMaruyamaSolver',
    'FractionalSolver',
    'GillespieSolver',
    'GradientDescentSolver',
    'GradientFlowSolver',
    'IterationSolver',
    'JumpTrajectoriesSolver',
    'KineticSolver',
    'LammpsSolver',
    'LatticeSolver',
    'LindbladSolver',
    'MesaSolver',
    'MetropolisSolver',
    'MinimizeSolver',
    'OperatorSolver',
    'OptimalControlSolver',
    'RenewalSolver',
    'RootSolver',
    'RungeKuttaSolver',
    'SDESolver',
    'ScipyODESolver',
    'SemiLagrangianSolver',
    'Solver',
    'SplitSolver',
    'StrangSplittingSolver',
    'SymplecticSolver',
    'SystemView',
    'UnitarySolver',
]
