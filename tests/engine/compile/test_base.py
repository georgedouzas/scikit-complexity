"""Test the `base` module."""

import dataclasses
import inspect
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex import extras
from skcomplex.components.laws.terms import RateTerm, UpdateTerm
from skcomplex.components.spaces import CellComplexSpace, Neighborhood
from skcomplex.engine import compile as package
from skcomplex.engine.compile import BaseCompiler, BasePass, Issue, OperatorCompiler, TotalisticRule
from skcomplex.engine.compile._base import _ValidationReport
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.enums import FormKind
from skcomplex.errors import MissingExtraError, RoleElementError, ValidationError, ValidationWarning
from skcomplex.systems import BaseSystem, Element, Interaction, System

from ...conftest import _lorenz


class LorenzSystem(BaseSystem):
    """Ready-made system of the Lorenz flow."""

    def __init__(self, label: str = 'system') -> None:
        super().__init__(label)

    def _build_system(self) -> System:
        """Return the system of the Lorenz flow."""
        return _lorenz(label=self.label)


def test_base_compiler_resolve_backend():
    """Test `BaseCompiler._resolve_backend` on a small case."""
    assert type(BaseCompiler._resolve_backend(None, 10)).__name__ == 'NumpyBackend'


def test_base_pass_get_replaced():
    """Test `BasePass._get_replaced` on a small case."""
    x = var('x')
    assert str(BasePass._get_replaced(RateTerm(x, -x), value=-2 * x).value) == '-2*x'


def test_public_names_are_classes():
    """Every public name is a class."""
    for name in package.__all__:
        assert inspect.isclass(getattr(package, name)), name


def test_public_records_are_the_compiler_contract():
    """The public records are the issue a compiler reports and the local rule law with its rules."""
    expected = {'Issue', 'LinearRule', 'LocalRuleLaw', 'OuterTotalisticRule', 'TableRule', 'TotalisticRule'}
    assert {name for name in package.__all__ if dataclasses.is_dataclass(getattr(package, name))} == expected


def test_bases_and_the_operator_compiler_are_public():
    """The bases, the operator compiler, the flattening pass, and values are public, and the other passes private.

    A compiler of a system package flattens the tree of a system with the flattening pass.
    """
    expected = {'BaseCompiler', 'BasePass', 'BaseLowering', 'FlattenPass', 'HilbertSpaceError', 'OperatorCompiler'}
    assert expected <= set(package.__all__)
    for name in set(package.__all__) - expected:
        item = getattr(package, name)
        assert dataclasses.is_dataclass(item), name
        assert item.__dataclass_params__.frozen, name
    for compiler in (PassCompiler, OperatorCompiler):
        assert issubclass(compiler, package.BaseCompiler)
    assert not hasattr(package, PassCompiler.__name__)
    for name in ('LayoutPass', 'ProblemPass', 'Compilation', 'ObservableEvaluator'):
        assert not hasattr(package, name)


def test_base_compiler_prepares_on_a_system():
    """Test that a compiler compiles a `System` and a ready-made system through their composites."""
    lorenz = LorenzSystem(label='lorenz')
    for system in (lorenz, System(components=[lorenz])):
        assert PassCompiler().prepare(system).apply().problem_.form == FormKind.ODE


def test_compiler_run_raises_every_error_of_its_report():
    """Test that running a compiler raises every error of its report with its path and code, and emits its warnings."""
    compiler = PassCompiler().prepare(_lorenz(label='lorenz'))
    compiler.report_ = _ValidationReport(
        (
            Issue('role', 'growth', 'The role is unbound.', 'Bind it.'),
            Issue('law-domain', 'drift', 'The law targets a categorical state.', 'Use a jump law.'),
            Issue('note', 'system', 'Something to know.', 'Nothing to do.', severity='warning'),
        ),
    )
    with pytest.warns(ValidationWarning, match='Something to know'), pytest.raises(ValidationError) as error:
        compiler.apply()
    assert '2 error(s)' in str(error.value)
    assert 'growth: The role is unbound. Bind it. [role]' in str(error.value)
    assert '[law-domain]' in str(error.value)


class CountingInteraction(Interaction):
    """Growth of a count, whose role accepts only integer values."""

    def __init__(self, label: str, *, target: Annotated[str, 'integer']) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the count."""
        super()._prepare(context)
        self.laws_ = [RateTerm(context.get_value(f'{self.target}.n').diff(context.get_value('time')), 1)]


@pytest.mark.parametrize(('value', 'valid'), [(3, True), (0.5, False)])
def test_compiler_checks_the_domain_a_role_accepts_on_plain_elements(value, valid):
    """Test that a role annotated `Annotated[str, 'integer']` takes an integer count and refuses a real one."""
    system = System(
        components=[Element('tally', states={'n': value}), CountingInteraction('grow', target='tally')],
    )
    if valid:
        assert system.prepare().states_ == ('tally.n',)
        return
    with pytest.raises(RoleElementError, match="accepts the domains integer"):
        system.prepare()


class RuleInteraction(Interaction):
    """Interaction whose law is an update of the group of its target with a given value."""

    def __init__(self, label, *, target: str, rule=None, bound=True):
        super().__init__(label)
        self.target = target
        self.rule = rule
        self.bound = bound

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the bound group, or of a namespace no role binds."""
        super()._prepare(context)
        target = context.get_value(self.target) if self.bound else SimpleNamespace()
        self.laws_ = [UpdateTerm(target, self.rule, phase='move')]


def _shift(agent, system):
    """Add one to the value of an agent."""
    agent.x += 1


def test_update_of_a_group_with_a_function_is_an_agent_rule():
    """Test that an update law whose target is a bound group runs its function for every member of the role."""
    walkers = SimpleNamespace(x=var('x'))
    interaction = RuleInteraction('shift', target='walkers', rule=_shift)
    laws = BasePass.get_laws_of(interaction, SimpleNamespace(target=walkers))
    assert [(law.function, law.members, law.phase) for law in laws] == [(_shift, 'target', 'move')]


class ParityInteraction(Interaction):
    """Interaction whose law sets every cell to the parity of its neighbourhood."""

    def __init__(self, label, *, target: str = 'cells', phase=None):
        super().__init__(label)
        self.target = target
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the parity of the cells as a local rule."""
        super()._prepare(context)
        neighborhood = Neighborhood('radius', {'radius': 1, 'center': True})
        self.laws_ = [
            UpdateTerm(
                context.get_value(f'{self.target}.alive'),
                self._get_parity,
                neighborhood=neighborhood,
                rule='totalistic',
                phase=self.phase,
            ),
        ]

    @staticmethod
    def _get_parity(total):
        """Return the parity of the sums of the neighbours."""
        return total % 2


def test_update_with_a_neighborhood_is_a_local_rule():
    """Test that an update law with a neighbourhood runs as a local rule of the states of the cells."""
    alive = var('alive')
    laws = BasePass.get_laws_of(ParityInteraction('parity'), SimpleNamespace(target=SimpleNamespace(alive=alive)))
    assert [(law.targets, law.label) for law in laws] == [(alive, '')]
    assert isinstance(laws[0].rule, TotalisticRule)


def test_local_rule_with_a_setting_of_one_member_raises():
    """Test that a local rule rejects a phase, which only an update of one member takes."""
    interaction = ParityInteraction('parity', phase='move')
    with pytest.raises(ValidationError, match='neighbourhood and phase'):
        BasePass.get_laws_of(interaction, SimpleNamespace(target=SimpleNamespace(alive=var('alive'))))


def test_prepare_reports_the_missing_extra_of_a_component(monkeypatch):
    """Test that an element on a mesh without scikit-fem stops `prepare` with one issue naming the extra."""
    monkeypatch.setattr(extras, 'find_spec', lambda name: None)
    mesh = CellComplexSpace(points=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), cells=np.array([[0], [1], [2]]))
    system = System(components=[Element('plate', constants={'u': 0.0}, space=mesh)])
    with pytest.raises(
        MissingExtraError,
        match=r"(?s)with 1 error.*A component of system needs the extra 'finite-elements'",
    ):
        system.prepare()


def test_prepare_reports_a_missing_extra_before_compiling(monkeypatch):
    """Test that a backend of an extra that is not installed stops `prepare` with one issue naming the install."""
    monkeypatch.setattr(extras, 'find_spec', lambda name: None)
    with pytest.raises(MissingExtraError, match=r"(?s)with 1 error.*JaxBackend needs the extra 'learning'") as error:
        _lorenz(backend='jax').prepare()
    assert "pip install 'scikit-complexity[learning]' [missing-extra]" in str(error.value)


def test_role_element_fix_shows_the_element_with_the_missing_value():
    """Test that the fix names the element and the value, and keeps at most three values of the element."""
    fix = BaseCompiler._get_role_element_fix(Element('tank', constants={'level': 1.0}), 'S')
    assert fix.startswith('Name an element that has S, give tank the value S')
    assert "`Element('tank', states={'S': 0.0}, constants={'level': 1.0})`" in fix
    crowded = BaseCompiler._get_role_element_fix(
        Element('pond', states={'a': 1.0, 'b': 2.0}, constants={'c': 3.0, 'd': 4.0}),
        'e',
    )
    assert "states={'a': 1.0, 'b': 2.0, 'e': 0.0}, constants={'c': 3.0}" in crowded
