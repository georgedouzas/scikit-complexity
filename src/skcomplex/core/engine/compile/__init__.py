"""Compile systems into problems that solvers run.

A prepared system hands its components to a compiler, which checks them and turns their laws into one problem with
numeric functions, such as the two equations of `LotkaVolterraSystem`. A system package that brings a kind of problem of
its own writes its compiler on `BaseCompiler`, with passes on `BasePass` and lowerings on `BaseLowering`.
"""

from ._base import BaseCompiler, BaseLowering, BasePass
from ._flatten import FlattenPass
from ._hilbert_space_error import HilbertSpaceError
from ._issue import Issue
from ._laws import LinearRule, LocalRuleLaw, OuterTotalisticRule, TableRule, TotalisticRule
from ._operator_compiler import OperatorCompiler

__all__: list[str] = [
    'BaseCompiler',
    'BaseLowering',
    'BasePass',
    'FlattenPass',
    'HilbertSpaceError',
    'Issue',
    'LinearRule',
    'LocalRuleLaw',
    'OperatorCompiler',
    'OuterTotalisticRule',
    'TableRule',
    'TotalisticRule',
]
