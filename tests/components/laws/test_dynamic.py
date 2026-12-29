"""Test the `_dynamic` module of `skcomplex.components.laws`."""

from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import (
    DissipatorTerm,
    EventTerm,
    GeneratorTerm,
    JumpTerm,
    NoiseTerm,
    RateTerm,
    UpdateTerm,
)
from skcomplex.components.laws.utils import draw, final, fractional, integral, local_operator, where
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.systems import Element

from .conftest import Laws, check_same_run

AROUND = Neighborhood('radius', {'radius': 1, 'center': True})
X = var('x')


def _get_ball(s: SimpleNamespace) -> list[object]:
    """Return the laws of a ball that falls and bounces, with the seven classes."""
    h = s.get_value('e.h')
    speed = s.get_value('e.h', order=1)
    return [RateTerm(s.get_value('e.h', order=2), -9.81), EventTerm(h, {speed: -0.8 * speed}, direction=-1)]


def _get_ball_law(s: SimpleNamespace) -> list[object]:
    """Return the law of a ball that falls and bounces, with a dynamic law."""
    h = s.get_value('e.h')
    speed = s.get_value('e.h', order=1)
    bounce = {'when': h, 'reset': {speed: -0.8 * speed}, 'direction': -1}
    return [DynamicLaw(target=s.get_value('e.h', order=2), rate=-9.81, events={'bounce': bounce})]


def _get_infection(s: SimpleNamespace) -> list[object]:
    """Return the jump of an infection, with the seven classes."""
    return [
        JumpTerm(
            0.001 * s.get_value('e.S') * s.get_value('e.I'),
            {s.get_value('e.S'): -1, s.get_value('e.I'): 1},
            label='infection',
        ),
    ]


def _get_infection_law(s: SimpleNamespace) -> list[object]:
    """Return the jump of an infection, with a dynamic law."""
    infection = {
        'frequency': 0.001 * s.get_value('e.S') * s.get_value('e.I'),
        'change': {s.get_value('e.S'): -1, s.get_value('e.I'): 1},
    }
    return [DynamicLaw(jumps={'infection': infection})]


def _save(agent: SimpleNamespace, system: object) -> None:
    """Add the rate of an agent to its savings."""
    del system
    agent.savings += agent.rate


def _get_left(x: float, left: float, right: float, **kwargs: object) -> float:
    """Return the value of the left neighbour of a cell."""
    del x, right, kwargs
    return left


def _get_level(n: object) -> object:
    """Return the activity `0, 1, 2, 0, 3, 0` of a counter at its counts."""
    return sum(where(n == step, value, 0) for step, value in enumerate([0, 1, 2, 0, 3, 0]))


FORMS: dict[str, tuple[Element, Laws, Laws, object]] = {
    'ordinary differential equations': (
        Element('e', states={'h': 1.0}),
        _get_ball,
        _get_ball_law,
        np.linspace(0, 2, 21),
    ),
    'stochastic differential equations': (
        Element('e', states={'x': 1.0}),
        lambda s: [RateTerm(s.get_value('e.x'), -s.get_value('e.x')), NoiseTerm(s.get_value('e.x'), 0.3)],
        lambda s: [DynamicLaw(target=s.get_value('e.x'), rate=-s.get_value('e.x'), noise=0.3)],
        np.linspace(0, 1, 11),
    ),
    'jumps': (Element('e', states={'S': 990.0, 'I': 10.0}), _get_infection, _get_infection_law, np.arange(6.0)),
    'jumps per step': (
        Element('e', states={'n': 0.0}),
        lambda s: [
            UpdateTerm(s.get_value('e.n'), 2 * draw('jump_birth', 'bernoulli', p=0.3), increment=True, label='birth'),
        ],
        lambda s: [DynamicLaw(jumps={'birth': {'probability': 0.3, 'change': {s.get_value('e.n'): 2}}})],
        np.arange(31.0),
    ),
    'map with activity': (
        Element('e', states={'n': 0.0}),
        lambda s: [
            UpdateTerm(
                s.get_value('e.n'),
                s.get_value('e.n') + 1,
                activity=_get_level(s.get_value('e.n')),
                label='avalanche',
            ),
        ],
        lambda s: [
            DynamicLaw(
                target=s.get_value('e.n'),
                update=s.get_value('e.n') + 1,
                update_params={'activity': _get_level(s.get_value('e.n'))},
                label='avalanche',
            ),
        ],
        np.arange(6.0),
    ),
    'map': (
        Element('e', states={'x': 0.2}),
        lambda s: [UpdateTerm(s.get_value('e.x'), 3.2 * s.get_value('e.x') * (1 - s.get_value('e.x')))],
        lambda s: [DynamicLaw(target=s.get_value('e.x'), update=3.2 * s.get_value('e.x') * (1 - s.get_value('e.x')))],
        np.arange(21.0),
    ),
    'agents': (
        Element('e', states={'savings': 0.0, 'rate': 1.0}, constants={'n_members': 3}),
        lambda s: [UpdateTerm(s.get_value('e'), _save)],
        lambda s: [DynamicLaw(target=s.get_value('e'), update=_save)],
        2,
    ),
    'lattice': (
        Element('e', states={'x': [0.0, 1.0, 2.0, 3.0, 4.0]}, space=LatticeSpace(5)),
        lambda s: [UpdateTerm(s.get_value('e.x'), _get_left, neighborhood=AROUND)],
        lambda s: [DynamicLaw(target=s.get_value('e.x'), update=_get_left, update_params={'neighborhood': AROUND})],
        3,
    ),
    'renewal': (
        Element('e', states={'n': 0.0}),
        lambda s: [
            JumpTerm(waiting=draw('wait', 'expon'), reset={s.get_value('e.n'): s.get_value('e.n') + 1}, label='ticks'),
        ],
        lambda s: [
            DynamicLaw(
                jumps={
                    'ticks': {'waiting': draw('wait', 'expon'), 'reset': {s.get_value('e.n'): s.get_value('e.n') + 1}},
                },
            ),
        ],
        np.arange(0.0, 10.25, 0.25),
    ),
    'fractional differential equations': (
        Element('e', states={'x': 1.0}),
        lambda s: [RateTerm(fractional(s.get_value('e.x'), 0.6), -s.get_value('e.x'))],
        lambda s: [DynamicLaw(target=fractional(s.get_value('e.x'), 0.6), rate=-s.get_value('e.x'))],
        np.arange(0, 5.5, 0.5),
    ),
}


@pytest.mark.parametrize('form', sorted(FORMS))
def test_same_system_with_dynamic_laws(form: str) -> None:
    """Test that a system written with dynamic laws has the form, solver, and run of the seven classes."""
    check_same_run(*FORMS[form])


@pytest.mark.parametrize('field', ['rate', 'update'])
def test_run_helpers_belong_to_objectives(field: str) -> None:
    """Test that a dynamic law that holds `integral` or `final` names the field and the objective of a static law."""
    law = DynamicLaw(target=X, **{field: integral(X**2) + final(X)})
    with pytest.raises(ValidationError, match=f'`{field}` holds `integral` or `final`.*objective of a `StaticLaw`'):
        law._check()


def test_operator_rate_and_collapse_jumps_lower_to_the_operator_terms():
    """Test that a rate of local operators lowers to the generator and a collapse jump to a dissipator."""
    q = var('q')
    law = DynamicLaw(
        rate=local_operator(q, 'z'),
        jumps={'decay': {'frequency': 0.5, 'change': local_operator(q, 'minus')}},
    )
    law._check()
    generator, dissipator = law._get_terms()
    assert isinstance(generator, GeneratorTerm)
    assert generator.operator == local_operator(q, 'z')
    assert isinstance(dissipator, DissipatorTerm)
    assert (dissipator.operator, dissipator.rate, dissipator.label) == (local_operator(q, 'minus'), 0.5, 'decay')


def test_collapse_jump_takes_only_a_frequency():
    """Test that a jump whose change is a collapse operator rejects another clock and a reset."""
    q = var('q')
    jump = {'probability': 0.5, 'change': local_operator(q, 'minus')}
    with pytest.raises(ValidationError, match='takes only its rate as `frequency`'):
        DynamicLaw(jumps={'decay': jump})._check()
