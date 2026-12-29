"""Test the `_reduction_lowering` module of `skcomplex.engine.compile`."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import sin

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors, reduction
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember, Role

from ...conftest import _weighted


def _step(x, gain, function, reduce):
    """Return the values after one step of a map coupling over every other member of the group."""

    def laws(s):
        """Return the map of every member to the reduction of the pair terms over the other members."""
        members = s.get_value('members')
        pairs = reduction(function(SimpleNamespace(member=members, other=s.get_value('members.other'))), over=members)
        reduced = pairs - function(SimpleNamespace(member=members, other=members))
        return [
            DynamicLaw(
                target=s.get_value('members.x'),
                update=reduced if reduce == 'sum' else reduced / (reduction(1, kind='count', over=members) - 1),
            ),
        ]

    members = Element('members', states={'x': x}, constants={'gain': gain, 'n_members': len(x)})
    coupling = Interaction('coupling', laws=laws)
    return System(components=[members, coupling]).prepare().simulate(horizon=1).get_values('members.x')[-1]


def _separable(s):
    """Return a pair term that is a sum of products of member and other factors."""
    return s.member.gain * (s.other.x**2 - 3 * s.member.x * s.other.x) + 2


@pytest.mark.parametrize('reduce', ['sum', 'mean'])
def test_run_reduces_separable_pairs_over_the_group(reduce):
    """Test that a pair term of products of member and other factors reduces to its sum or mean over the others."""
    x, gain = np.array([0.5, 1.0, 2.0, 4.0, -1.0]), np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    terms = gain[:, None] * (x[None, :] ** 2 - 3 * x[:, None] * x[None, :]) + 2
    totals = terms.sum(axis=1) - np.diag(terms)
    expected = totals if reduce == 'sum' else totals / (len(x) - 1)
    np.testing.assert_allclose(_step(x, gain, _separable, reduce), expected, rtol=1e-12)


def test_run_reduces_pairs_that_do_not_separate_pair_by_pair():
    """Test that a pair term that does not factor into member and other parts still reduces over every pair."""
    x, gain = np.array([0.5, 1.0, 2.0, 4.0]), np.ones(4)
    terms = np.sin(x[None, :] - x[:, None])
    expected = terms.sum(axis=1) - np.diag(terms)
    np.testing.assert_allclose(_step(x, gain, lambda s: sin(s.other.x - s.member.x), 'sum'), expected, atol=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
@pytest.mark.parametrize('reduce', ['sum', 'mean'])
def test_reduction_lowering_weights_of_a_shaped_constant(backend, reduce):
    """Test that a reduction weighted by a matrix constant gives every reading member its row times the members."""
    weights = np.random.default_rng(0).normal(size=(4, 2))
    inputs = np.array([1.5, -0.5])
    problem = _weighted(weights, inputs, reduce=reduce).set_params(backend=backend()).prepare()._problem
    rate = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    expected = weights @ inputs / (len(inputs) if reduce == 'mean' else 1)
    np.testing.assert_allclose(problem.states.read(rate, 'hidden.x'), expected, atol=1e-12)


@pytest.mark.parametrize(('kind', 'padded'), [('fixed', 'constant'), ('zero-flux', 'symmetric')])
def test_reduction_lowering_reads_a_state_with_its_own_edges_beyond_them(kind, padded):
    """Test that a neighbour sum reads the fixed value, or the mirrored site, beyond the edges of a state."""
    field = np.random.default_rng(0).random(6)
    boundary = {'u': (kind, 0.5) if kind == 'fixed' else kind}
    rule = Interaction(
        'c',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('m.u'), rate=neighbors(s.get_value('m.other').u ** 2, kind='sum')),
        ],
    )
    element = Element('m', states={'u': field}, space=LatticeSpace(6, boundary=boundary))
    problem = System(components=[element, rule]).prepare()._problem
    rate = problem.states.read(problem.drift(0.0, problem.initial_state, problem.initial_constants), 'm.u')
    extended = np.pad(field, 1, mode=padded, **({'constant_values': 0.5} if kind == 'fixed' else {})) ** 2
    assert np.abs(np.ravel(rate) - (extended[:-2] + extended[2:])).max() < 1e-12


class IntakeInteraction(Interaction):
    """Growth `N_i' = N_i sum_b w_b R_b` of every consumer on the energy `w_b` of every resource."""

    def __init__(
        self,
        label: str,
        *,
        consumers: Role,
        resources: Role,
        w: Annotated[object, PerMember('resources')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.consumers = consumers
        self.resources = resources
        self.w = w

    def _prepare(self, context):
        """Set the growth of the consumers on the resources."""
        super()._prepare(context)
        N = context.get_value(f'{self.consumers}.N')
        self.laws_ = [
            DynamicLaw(
                target=N,
                rate=N
                * reduction(context.get_value('w') * context.get_value(f'{self.resources}.R'), weights=np.ones((3, 2))),
            ),
        ]


def test_reduction_reads_a_constant_per_member_of_the_group_it_reduces():
    """Test that a reduction over the resources reads the energy of each resource, held by the interaction."""
    consumers = Element('consumers', states={'N': np.ones(3)}, constants={'n_members': 3})
    resources = Element('resources', constants={'R': [0.5, 0.5], 'n_members': 2})
    intake = IntakeInteraction('intake', consumers='consumers', resources='resources', w=[1.0, 3.0])
    system = System(components=[consumers, resources, intake])
    np.testing.assert_allclose(
        system.prepare().simulate(horizon=np.arange(2.0)).get_values('consumers.N')[-1],
        np.exp(2.0),
        rtol=1e-4,
    )
    trajectory = system.set_params(intake__w=[1.0, 1.0]).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('consumers.N')[-1], np.exp(1.0), rtol=1e-4)
