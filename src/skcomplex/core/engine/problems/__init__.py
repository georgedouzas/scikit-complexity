"""Define what a system compiles to: a problem, its kernels, and run frames.

A problem holds the values of a system in flat vectors and the compiled functions of its laws, such as the one state
`'population.x'` of a logistic growth. The bases, the problems of the general compiler and of operator systems, and the
frames stay public for observers, analyses, and system packages that bring a form of their own.
"""

from ._agent_snapshot_result import AgentSnapshotResult
from ._base import BaseKernel, BasePrinter, BaseRecord, BaseSearch
from ._base_problem import BaseProblem
from ._cascade_kernel import CascadeRecord
from ._compiled_element import CompiledElement
from ._composite_system import CompositeSystem
from ._declared_element import DeclaredElement
from ._diffusive_limit import DiffusiveLimit
from ._entry import Entry
from ._event_kernel import EventRecord
from ._expression_printer import ExpressionPrinter
from ._field_element import FieldElement
from ._frame import Frame
from ._group_element import GroupElement
from ._kernel_scope import KernelScope
from ._layout import Layout
from ._learning_problem import LearningProblem
from ._linear_term import LinearTerm
from ._lowered_kernels import LoweredKernels
from ._network_snapshot_result import NetworkSnapshotResult
from ._operator_kernel import OperatorKernel
from ._operator_problem import OperatorProblem
from ._partition import Partition
from ._problem import Problem
from ._reference import Reference
from ._run_state import RunState
from ._tensor_entries import TensorEntries
from ._transfer_network import LoopTerm, TransferNetwork

__all__: list[str] = [
    'AgentSnapshotResult',
    'BaseKernel',
    'BasePrinter',
    'BaseProblem',
    'BaseRecord',
    'BaseSearch',
    'CascadeRecord',
    'CompiledElement',
    'CompositeSystem',
    'DeclaredElement',
    'DiffusiveLimit',
    'Entry',
    'EventRecord',
    'ExpressionPrinter',
    'FieldElement',
    'Frame',
    'GroupElement',
    'KernelScope',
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
    'TensorEntries',
    'TransferNetwork',
]
