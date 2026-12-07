"""Test the `_base` module of `skcomplex.core.engine.problems`."""

import dataclasses
import enum
import inspect

import numpy as np

from skcomplex.core.components.base import BaseComponent
from skcomplex.core.engine import problems as package
from skcomplex.core.engine.problems import (
    BaseKernel,
    BasePrinter,
    BaseProblem,
    BaseRecord,
    BaseSearch,
    RunState,
)
from skcomplex.core.engine.problems._source_loader import SourceLoader

BASES = (BaseKernel, BaseSearch, BasePrinter, SourceLoader)


def test_public_names_are_classes_under_the_bases():
    """Every public name is a class derived from a base of the package, the source loader, or an enumeration.

    The problems, the records, and the results runs return to users are frozen dataclasses, and the composite system and
    the elements the engine builds are components.
    """
    for name in package.__all__:
        item = getattr(package, name)
        assert inspect.isclass(item), name
        frozen = dataclasses.is_dataclass(item) and item.__dataclass_params__.frozen
        assert issubclass(item, (*BASES, BaseComponent, enum.Enum)) or frozen, name


def test_value_bases_are_plain_frozen_dataclasses():
    """The problem and record bases are frozen dataclasses with no base of their own."""
    for base in (BaseProblem, BaseRecord):
        assert dataclasses.is_dataclass(base)
        assert base.__dataclass_params__.frozen
        assert base.__bases__ == (object,)


def test_kernel_search_and_printer_bases_are_configurable():
    """The kernel, search, and printer bases have the two main public methods of every configurable class."""
    for base in (BaseKernel, BaseSearch, BasePrinter):
        assert all(callable(getattr(base, method)) for method in ('prepare', 'apply'))


def test_public_problems_are_the_bases_frames_and_two_forms():
    """The bases, the shared problems, the operator form and kernel, the frames, and values are public.

    The printer of expressions is public too, for the kernels of system packages, with the composite system and the
    elements the engine builds, which the analyses read.
    """
    expected = {
        'BaseKernel',
        'ExpressionPrinter',
        'BasePrinter',
        'BaseProblem',
        'BaseSearch',
        'CompositeSystem',
        'DeclaredElement',
        'FieldElement',
        'Frame',
        'GroupElement',
        'OperatorKernel',
        'OperatorProblem',
        'Problem',
    }
    assert expected <= set(package.__all__)
    for name in set(package.__all__) - expected:
        item = getattr(package, name)
        assert dataclasses.is_dataclass(item), name
        assert item.__dataclass_params__.frozen, name


def test_public_records_are_the_solver_contract():
    """The public records are the forms, what a backend is run with, their field records, and the run frames.

    The run frames are what runs return to users.
    """
    expected = {
        'AgentSnapshotResult',
        'BaseProblem',
        'BaseRecord',
        'CascadeRecord',
        'CompiledElement',
        'DiffusiveLimit',
        'Entry',
        'EventRecord',
        'Frame',
        'KernelScope',
        'Layout',
        'LearningProblem',
        'LinearTerm',
        'LoopTerm',
        'LoweredKernels',
        'NetworkSnapshotResult',
        'OperatorProblem',
        'Partition',
        'Problem',
        'Reference',
        'RunState',
        'TensorEntries',
        'TransferNetwork',
    }
    assert {name for name in package.__all__ if dataclasses.is_dataclass(getattr(package, name))} == expected


class DecayKernel(BaseKernel):
    """A kernel of the decay rate `-r x`."""

    def __init__(self, rate=1.0):
        self.rate = rate

    def _apply(self, inputs):
        self.values_ = -self.rate * inputs.x


def test_a_kernel_keeps_what_it_computes_at_a_run_state():
    """A kernel keeps the values it computes at a run state in `values_`."""
    state = RunState(0.0, np.array([2.0]), np.zeros(0))
    assert DecayKernel(0.5).prepare().apply(state).values_.tolist() == [-1.0]
