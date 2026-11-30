"""Define what a system compiles to: a problem, its kernels, and run frames.

A problem holds the values of a system in flat vectors and the compiled functions of its laws, such as the one state
`'population.x'` of a logistic growth. The bases, the problems of the general compiler and of operator systems, and the
frames stay public for observers, analyses, and system packages that bring a form of their own.
"""

from ._agent_snapshot_result import AgentSnapshotResult
from ._base import BaseKernel, BasePrinter, BaseSearch
from ._base_problem import BaseProblem
from ._base_record import BaseRecord
from ._compiled_element import CompiledElement
from ._diffusive_limit import DiffusiveLimit
from ._expression_printer import ExpressionPrinter
from ._frame import Frame
from ._kernel_scope import KernelScope
from ._kinetic_problem import KineticProblem
from ._layout import Layout
from ._learning_problem import LearningProblem
from ._linear_term import LinearTerm
from ._loop_term import LoopTerm
from ._lowered_kernels import LoweredKernels
from ._network_snapshot_result import NetworkSnapshotResult
from ._operator_kernel import OperatorKernel
from ._operator_problem import OperatorProblem
from ._partition import Partition
from ._problem import Problem
from ._reference import Reference
from ._run_state import RunState
from ._transfer_network import TransferNetwork

__all__: list[str] = [
    'AgentSnapshotResult',
    'BaseKernel',
    'BasePrinter',
    'BaseProblem',
    'BaseRecord',
    'BaseSearch',
    'CompiledElement',
    'DiffusiveLimit',
    'ExpressionPrinter',
    'Frame',
    'KernelScope',
    'KineticProblem',
    'Layout',
    'LearningProblem',
    'LinearTerm',
    'LoopTerm',
    'LoweredKernels',
    'NetworkSnapshotResult',
    'OperatorKernel',
    'OperatorProblem',
    'Partition',
    'Problem',
    'Reference',
    'RunState',
    'TransferNetwork',
]
