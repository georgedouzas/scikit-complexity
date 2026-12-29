"""Test the static form and the solver of its equations."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, cos, exp, var
from scipy.special import logsumexp

from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.compile import Issue
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.enums import FormKind
from skcomplex.errors import SolverError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, Role

VALUES = {'x': 1.0, 'b': 1.0}
COURNOT = {'q_i': 0.0, 'q_j': 0.0, 'alpha': 10.0, 'c_i': 1.0, 'c_j': 2.0, 'lambda_i': 0.0, 'lambda_j': 0.0}


def _survival(s):
    """Return the survival at a dose."""
    a = s.get_value('a')
    return [StaticLaw(constraint=exp(-a.alpha * a.D - a.beta * a.D**2) == a.S, over=a.S)]


def _fixed_point(s):
    """Return the fixed point of the cosine."""
    x = s.get_value('a.x')
    return [StaticLaw(constraint=x == cos(x), over=x)]


def _no_solution(s):
    """Return an equation without a real solution."""
    x = s.get_value('a.x')
    return [StaticLaw(constraint=x**2 == -1, over=x)]


def _mean_field(s):
    """Return the equation of one member, which reads the total of its group."""
    x = s.get_value('g.x')
    return [StaticLaw(constraint=x == s.get_value('g.b') + reduction(x) / 10, over=x)]


def _softmax_field(s):
    """Return the equation of one member, which reads the log-sum-exp of its group."""
    x = s.get_value('g.x')
    return [StaticLaw(constraint=x == s.get_value('g.b') - reduction(x, kind='logsumexp'), over=x)]


def _scaled_fixed_point(s):
    """Return the fixed point of a scaled cosine, one independent equation per member."""
    x = s.get_value('g.x')
    return [StaticLaw(constraint=x == s.get_value('g.b') * cos(x), over=x)]


def _term(s):
    """Return the first term of the equation, which an interaction adds to."""
    return [StaticLaw(constraint=s.get_value('a.x') == 3.0, over=s.get_value('a.x'))]


def _stray_target(s):
    """Return an equation whose target is not a state."""
    return [StaticLaw(constraint=s.get_value('a.x') == 1, over=var('z'))]


def _no_target(s):
    """Return an equation without a target."""
    return [StaticLaw(constraint=s.get_value('a.x') == 1)]


def _cyclic(s):
    """Return two equations that give each other."""
    x, y = s.get_value('a.x'), s.get_value('a.y')
    return [StaticLaw(constraint=x == y / 2 + 1, over=x), StaticLaw(constraint=y == x / 2 + 1, over=y)]


def _cournot(s):
    """Return the best responses of a duopoly with cross holdings, the conditions of Forrest (2018, equation 21.5)."""
    a = s.get_value('a')
    return [
        StaticLaw(constraint=a.alpha - 2 * a.q_i - a.q_j == a.c_i / (1 + a.lambda_i), over=a.q_i),
        StaticLaw(constraint=a.alpha - 2 * a.q_j - a.q_i == a.c_j / (1 + a.lambda_j), over=a.q_j),
    ]


def _static(laws, values=None, size=None, interactions=()):
    """Return the element `a`, or a group `g` of a size, whose interaction `laws` sets laws of the namespace."""
    label = 'a' if size is None else 'g'
    element = Element(label, states=values or VALUES, constants={'n_members': size})
    own = Interaction('laws', laws=laws)
    return System(components=[element, own, *interactions])


class TermInteraction(Interaction):
    """Interaction that adds a term to the equation of its target."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gain: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gain = gain

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the term of the equation."""
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            StaticLaw(constraint=context.get_value('gain') == 0, over=context.get_value(f'{self.target}.x')),
        ]


def _simulated(system: System) -> TrajectoryResult:
    """Return the trajectory of a static system."""
    return system.prepare().simulate(horizon=1.0)


def _issues(system: System, code: str) -> list[Issue]:
    """Return the issues of a system with a code, read from the composite the compiler checks."""
    return [item for item in PassCompiler().prepare(system._get_composite()).report_.issues if item.code == code]


@pytest.mark.slow
def test_run_survival_at_dose() -> None:
    """Test that a closed form under static time gives one frame with its value."""
    system = _static(_survival, {'S': 0.0, 'alpha': 0.3, 'beta': 0.03, 'D': 2.0})
    frames = _simulated(system).get_values('a.S')
    assert system.prepare()._problem.form == FormKind.STATIC
    assert frames.shape == (1,)
    assert abs(frames[0] - np.exp(-0.72)) < 1e-12


def test_run_without_equations() -> None:
    """Test that a static system without laws runs its observables in one frame on its initial states."""
    group = Element('g', constants={'x': np.arange(1.0, 5.0), 'b': np.ones(4), 'n_members': 4})
    trajectory = _simulated(
        System(components=[group], observables=[Observable('all', group='g', variable='x', kind='sum')]),
    )
    assert trajectory.get_values('g.x').tolist() == [[1.0, 2.0, 3.0, 4.0]]
    assert trajectory.get_values('all').tolist() == [10.0]


def test_compiler_exact_linear_solution() -> None:
    """Test that linear best responses compile to the symbolic solution of Forrest (2018, equation 21.6)."""
    problem = _static(_cournot, COURNOT).prepare()._problem
    names = ('alpha', 'c_i', 'c_j', 'lambda_i', 'lambda_j')
    alpha, c_i, c_j, lambda_i, lambda_j = (problem.symbols[f'a.{name}'] for name in names)
    expected = (alpha - 2 * c_i / (1 + lambda_i) + c_j / (1 + lambda_j)) / 3
    assert (SR(problem.equations['a.q_i']) - expected).simplify_full().is_trivial_zero()
    assert problem.unknowns.size == 0


def test_run_cyclic_equations() -> None:
    """Test that two equations that give each other solve jointly."""
    trajectory = _simulated(_static(_cyclic, {'x': 0.0, 'y': 0.0}))
    assert abs(trajectory.get_values('a.x')[0] - 2) < 1e-12
    assert abs(trajectory.get_values('a.y')[0] - 2) < 1e-12


@pytest.mark.slow
def test_run_adds_equations_of_one_target() -> None:
    """Test that the equations of one target from an element and an interaction add."""
    system = _static(_term, interactions=[TermInteraction('i', target='a')])
    assert abs(_simulated(system).get_values('a.x')[0] - 5.0) < 1e-12


@pytest.mark.slow
def test_run_numerical_solution() -> None:
    """Test that an equation without an explicit solution solves numerically."""
    system = _static(_fixed_point)
    assert system.prepare()._problem.unknowns.tolist() == [0]
    assert abs(_simulated(system).get_values('a.x')[0] - 0.7390851332151607) < 1e-9


def test_run_group_coupled_through_total() -> None:
    """Test that a group target gives one unknown per member, coupled through a reduction."""
    system = _static(_mean_field, {'x': np.ones(5), 'b': np.arange(1.0, 6.0)}, size=5)
    frames = _simulated(system).get_values('g.x')
    assert frames[0].tolist() == pytest.approx([4.0, 5.0, 6.0, 7.0, 8.0], abs=1e-8)


def test_run_group_coupled_through_log_sum_exp() -> None:
    """Test that the Jacobian of a log-sum-exp solves members that read it, from a guess far from the solution."""
    values = {'b': np.arange(1.0, 6.0), 'x': np.full(5, 10.0)}
    x = _simulated(_static(_softmax_field, values, size=5)).get_values('g.x')[0]
    assert x == pytest.approx(np.arange(1.0, 6.0) - logsumexp(x), abs=1e-8)


@pytest.mark.slow
def test_run_large_group_on_the_sparse_jacobian() -> None:
    """Test that thousands of equations with a sparse Jacobian solve to their fixed point."""
    scales = np.linspace(0.1, 1.0, 3000)
    system = _static(_scaled_fixed_point, {'x': np.zeros(3000), 'b': scales}, size=3000)
    x = _simulated(system).get_values('g.x')[0]
    assert x == pytest.approx(scales * np.cos(x), abs=1e-8)


@pytest.mark.slow
def test_run_no_solution() -> None:
    """Test that a solve that does not converge names the equation and the residual."""
    with pytest.raises(SolverError, match=r'x.*largest residual'):
        _simulated(_static(_no_solution))


def test_prepare_compiler_target_not_a_state() -> None:
    """Test that a target that is not a state is reported with the law."""
    found = _issues(_static(_stray_target), 'equation-target')
    assert len(found) == 1
    assert 'z' in found[0].message
    assert found[0].path.startswith('laws')


def test_prepare_compiler_without_target() -> None:
    """Test that an equation without a target under static time is reported."""
    assert len(_issues(_static(_no_target), 'equation-target')) == 1
