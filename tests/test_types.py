"""Test the `types` module of `skcomplex`."""

import math
import typing
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from typing import Annotated, Any

import numpy as np
import pytest
from sage.all__sagemath_symbolics import GF, QQ, RR, pi, var

from skcomplex import types as skcomplex_types
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.problems import Entry
from skcomplex.errors import RoleElementError, RoleError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import (
    MatrixGroup,
    Member,
    Observable,
    Period,
    PerMember,
    PowerSeries,
    Preference,
    Quantity,
    Step,
    StructureState,
    Subshift,
    Tensor,
    check_random_state,
)

from .conftest import _horizon, _total, _two_populations

GROUPS = [MatrixGroup('SU', 2), MatrixGroup('SU', 3), MatrixGroup('U', 1), MatrixGroup('U', 2)]
PAIR = Neighborhood('lattice', {'offsets': ((0,), (1,))})


def test_preferences_score_two_agents():
    """Test that a preference is a function of two agents that returns a score."""
    assert typing.get_args(Preference.__value__)[-1] is float


def test_role_is_no_type():
    """No type marks an argument that holds a label, since the paths the laws read find it."""
    assert not hasattr(skcomplex_types, 'Role')


class PullInteraction(Interaction):
    """Interaction with roles declared by type hints, which pulls the value `x` of its target down."""

    def __init__(
        self,
        label: str,
        *,
        target: str = 'ball',
        source: str | None = None,
        switch: Annotated[str, 'boolean'] | None = None,
        inputs: tuple[str, ...] = (),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.switch = switch
        self.inputs = inputs

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull on the target, the sum of the inputs when there are any, minus the level of the switch."""
        super()._prepare(context)
        s = context
        pull = sum((s.get_value(f'{label}.x') for label in self.inputs), 0) if self.inputs else -1
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=pull)]
        if self.switch is not None:
            self.laws_.append(DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=-s.get_value(self.switch).level))


def _prepare(*elements: Element, **roles: Any) -> System:
    """Return the prepared system of a ball, the given elements, and one pull with the given roles."""
    return System(
        components=[Element('ball', states={'x': 1.0}), *elements, PullInteraction('pull', **roles)],
    ).prepare()


def test_label_argument_names_an_element():
    """A string argument the laws read a path through names an element, whose values the laws read and change."""
    assert _prepare().equations_ == {'ball.x': '-1'}
    with pytest.raises(RoleError, match="binds the role 'target' to 'nowhere'"):
        _prepare(target='nowhere')


def test_label_argument_the_laws_do_not_read_names_nothing():
    """A string argument the laws read no path through, such as `source`, names no element."""
    assert _prepare(source=None).states_ == ('ball.x',)
    assert _prepare(source='nowhere').states_ == ('ball.x',)


def test_label_argument_with_words_accepts_these_domains():
    """`Annotated[str, 'boolean']` names an element whose read values are boolean only."""
    assert _prepare(Element('lamp', constants={'level': True}), switch='lamp').states_ == ('ball.x',)
    with pytest.raises(RoleElementError, match="accepts the domains boolean, but the element 'lamp'"):
        _prepare(Element('lamp', constants={'level': 0.5}), switch='lamp')


def test_tuple_of_roles_declares_a_role_that_binds_several_elements():
    """`tuple[str, ...]` declares an argument that names several elements."""
    a, b = Element('a', constants={'x': 2.0}), Element('b', constants={'x': 3.0})
    assert _prepare(a, b, inputs=('a', 'b')).equations_ == {'ball.x': 'a.x + b.x'}


def _is_in(group, matrices):
    """Return whether matrices are unitary, and of unit determinant for a special unitary group."""
    inverse = np.conj(np.swapaxes(matrices, -1, -2))
    unitary = np.allclose(matrices @ inverse, np.eye(group.degree), atol=1e-12)
    return unitary and (group.name == 'U' or np.allclose(np.linalg.det(matrices), 1.0, atol=1e-12))


@pytest.mark.parametrize('group', GROUPS, ids=str)
def test_components_and_matrices_invert_each_other(group):
    """Test that the components of random matrices give back the matrices, with `2 n^2` components each."""
    matrices = group.get_uniform_of(np.random.default_rng(0), 5)
    components = group.get_components_of(matrices)
    assert components.shape == (5, group.size)
    assert np.array_equal(group.get_matrices_of(components), matrices)
    assert np.array_equal(group.get_matrices_of(group.identity), np.eye(group.degree))


@pytest.mark.parametrize('group', GROUPS, ids=str)
def test_draws_stay_in_the_group(group):
    """Test that Haar draws and moves near the identity lie in the group, and moves come close to the identity."""
    random = np.random.default_rng(1)
    assert _is_in(group, group.get_uniform_of(random, 20))
    moves = group.get_near_identity_of(random, 0.01, 20)
    assert _is_in(group, moves)
    assert np.abs(moves - np.eye(group.degree)).max() < 0.2


@pytest.mark.parametrize('group', GROUPS, ids=str)
def test_draws_take_a_seed_or_a_generator(group):
    """Test that a seed draws the same matrices as the generator it seeds."""
    assert np.array_equal(group.get_uniform_of(3, 4), group.get_uniform_of(np.random.default_rng(3), 4))
    near = group.get_near_identity_of(np.random.default_rng(3), 0.1, 4)
    assert np.array_equal(group.get_near_identity_of(3, 0.1, 4), near)


def test_haar_draws_of_su2_have_the_moments_of_the_measure():
    """Test that the trace of 20000 SU(2) draws has mean 0 within 0.02 and mean square 1 within 0.03."""
    traces = np.trace(MatrixGroup('SU', 2).get_uniform_of(np.random.default_rng(2), 20000), axis1=1, axis2=2).real
    assert abs(traces.mean()) < 0.02
    assert abs((traces**2).mean() - 1.0) < 0.03


def test_moves_near_the_identity_are_symmetric():
    """Test that the mean of 20000 moves is Hermitian within 0.01, as a matrix and its inverse are equally likely."""
    moves = MatrixGroup('SU', 3).get_near_identity_of(np.random.default_rng(3), 0.5, 20000)
    mean = moves.mean(axis=0)
    assert np.abs(mean - np.conj(mean.T)).max() < 0.01


@pytest.mark.parametrize('group', GROUPS, ids=str)
def test_projection_returns_matrices_of_the_group_and_keeps_them(group):
    """Test that a perturbed product is projected into the group, and that a matrix of the group stays as it is."""
    random = np.random.default_rng(4)
    matrices = group.get_uniform_of(random, 10)
    noisy = matrices + 1e-6 * random.normal(size=matrices.shape)
    projected = group.get_projection_of(noisy)
    assert _is_in(group, projected)
    assert np.abs(projected - matrices).max() < 1e-5
    assert np.allclose(group.get_projection_of(matrices), matrices, atol=1e-12)


def test_holonomy_is_ordered_and_does_not_commute():
    """Test that the holonomy of a path is the ordered product, and reversed paths give a different product."""
    group = MatrixGroup('SU', 2)
    links = group.get_uniform_of(np.random.default_rng(5), 3)
    forward = group.get_holonomy_of(links, [0, 1, 2], [1, -1, 1])
    assert np.allclose(forward, links[0] @ np.conj(links[1].T) @ links[2])
    backward = group.get_holonomy_of(links, [2, 1, 0], [-1, 1, -1])
    assert np.allclose(backward, np.conj(forward.T))
    assert not np.allclose(group.get_holonomy_of(links, [1, 0], [1, 1]), group.get_holonomy_of(links, [0, 1], [1, 1]))


def test_holonomy_pads_with_the_identity_and_keeps_the_shape_of_the_paths():
    """Test that a sign of 0 contributes the identity, and that paths of any leading shape give one matrix each."""
    group = MatrixGroup('SU', 3)
    links = group.get_uniform_of(np.random.default_rng(6), 4)
    padded = group.get_holonomy_of(links, [[3, 2, 0], [1, 0, 0]], [[1, 1, 0], [-1, 0, 0]])
    assert padded.shape == (2, 3, 3)
    assert np.allclose(padded[0], links[3] @ links[2])
    assert np.allclose(padded[1], np.conj(links[1].T))


def test_holonomy_trace_is_gauge_invariant():
    """Test that the trace of a closed loop is unchanged by a random gauge transformation of its nodes."""
    group = MatrixGroup('SU', 3)
    random = np.random.default_rng(7)
    links = group.get_uniform_of(random, 4)
    gauge = group.get_uniform_of(random, 4)
    sources, targets = np.arange(4), (np.arange(4) + 1) % 4
    transformed = gauge[sources] @ links @ np.conj(np.swapaxes(gauge[targets], -1, -2))
    loops = [np.trace(group.get_holonomy_of(item, [0, 1, 2, 3], [1, 1, 1, 1])) for item in (links, transformed)]
    assert loops[0] == pytest.approx(loops[1], abs=1e-12)


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [({'name': 'SO'}, 'name of MatrixGroup'), ({'degree': 0}, 'positive integer'), ({'degree': 2.0}, 'positive')],
)
def test_check_rejects_unknown_groups_and_degrees(arguments, match):
    """Test that an unknown group or a degree that is not a positive integer raises an error."""
    with pytest.raises(ValidationError, match=match):
        MatrixGroup(**arguments)._check()


def test_components_of_the_wrong_size_and_paths_of_wrong_signs_raise_an_error():
    """Test that components that are not `2 n^2` per matrix, or signs other than 1, -1, and 0, raise an error."""
    group = MatrixGroup('SU', 2)
    with pytest.raises(ValidationError, match='8 real components'):
        group.get_matrices_of(np.zeros((3, 18)))
    with pytest.raises(ValidationError, match='one sign'):
        group.get_holonomy_of(np.eye(2)[None], [0], [2])


def test_observable_lambda_is_rejected():
    """Test that checking an observable whose expression or reduction is a lambda raises a named error."""
    with pytest.raises(ValidationError, match="expression of the observable 'total'"):
        Observable('total', lambda s: s.a.n + s.b.n)._check()
    with pytest.raises(ValidationError, match='reduction'):
        Observable('spread', group='herd', variable='n', kind=lambda values: values.ptp())._check()


def test_observable_module_function_pickles():
    """Test that a module-level observable pickles and records the same values once restored."""
    observables = [Observable('total', _total)]
    restored = ForkingPickler.loads(ForkingPickler.dumps(observables))
    expected = (
        _two_populations()
        .set_params(observables=observables)
        .prepare()
        .simulate(horizon=_horizon(1, 0.5))
        .get_values('total')
    )
    values = (
        _two_populations()
        .set_params(observables=restored)
        .prepare()
        .simulate(horizon=_horizon(1, 0.5))
        .get_values('total')
    )
    assert np.allclose(values, expected)


def test_product_is_the_truncated_cauchy_product():
    """Test that the product of two series keeps the coefficients below the order of the exact product."""
    ring = PowerSeries(5)
    rng = np.random.default_rng(0)
    first, second = rng.integers(-3, 4, (2, 7, 5)).astype(float)
    product = ring.multiply(first, second)
    for row in range(7):
        exact = ring.get_series_of(first[row]) * ring.get_series_of(second[row])
        np.testing.assert_array_equal(product[row], ring.get_coefficients_of(exact))


def test_prime_field_reduces_coefficients():
    """Test that a ring over a prime field reduces sums and products modulo its characteristic."""
    ring = PowerSeries(3, 'GF(3)')
    assert ring.characteristic == 3
    assert ring.reduce([4, -1, 3]).tolist() == [1.0, 2.0, 0.0]
    assert ring.multiply([2, 1, 0], [2, 2, 0]).tolist() == [1.0, 0.0, 2.0]
    assert ring.sage_field is GF(3)
    assert list(ring.alphabet) == [0, 1, 2]


def test_coefficients_round_trip_through_sage():
    """Test that coefficients become a Sage series of the order and come back unchanged."""
    ring = PowerSeries(4, variable='s')
    series = ring.get_series_of([1, 0, -2, 5])
    assert series.prec() == 4
    assert str(series) == '1 - 2*s^2 + 5*s^3 + O(s^4)'
    assert ring.get_coefficients_of(series).tolist() == [1.0, 0.0, -2.0, 5.0]
    assert ring.get_coefficients_of(1 + ring.ring.gen()).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_fields_and_alphabets():
    """Test that the rationals and the reals are the alphabets of their own coefficients."""
    assert PowerSeries(field='QQ').alphabet is QQ
    assert PowerSeries(field='RR').alphabet is RR
    assert PowerSeries().characteristic == 0


def test_entries_of_power_series_check_coefficients():
    """Test that an entry of a power series state checks its coefficients against the alphabet of the ring."""
    entry = Entry('cells.value', 0, (4, 3), PowerSeries(3, 'GF(2)'), members=4)
    assert entry.contains(np.eye(4, 3))
    assert not entry.contains(np.full((4, 3), 2.0))


@pytest.mark.parametrize(('order', 'field'), [(0, 'QQ'), (2.5, 'QQ'), (True, 'QQ'), (3, 'ZZ'), (3, 'GF(x)')])
def test_invalid_rings_raise(order, field):
    """Test that an order that is not a positive integer or an unknown field raises a validation error."""
    with pytest.raises(ValidationError):
        PowerSeries(order, field)._check()


def test_alphabet_holds_the_values_of_a_cell():
    """Test that the alphabet holds the values 0 to states - 1."""
    assert list(Subshift(PAIR, ((1, 1),), 3).alphabet) == [0, 1, 2]


def test_check_rejects_invalid_patterns():
    """Test that forbidden patterns of different lengths or with values outside the states are rejected."""
    with pytest.raises(ValidationError, match='differ in length'):
        Subshift(PAIR, ((1, 1), (1,)))._check()
    with pytest.raises(ValidationError, match='outside 0 to 1'):
        Subshift(PAIR, ((2, 1),))._check()


def test_member_holds_its_group():
    """Test that a member holds the label of the group it names."""
    assert Member('firms').group == 'firms'


@pytest.mark.parametrize('group', ['', 3])
def test_member_rejects_a_group_that_is_not_a_nonempty_string(group):
    """Test that the check names the expected form of a member."""
    with pytest.raises(ValidationError, match=r"Member\('firms'\)"):
        Member(group)._check()


@pytest.mark.parametrize('role', ['', 3, None])
def test_per_member_rejects_a_role_that_is_not_a_nonempty_string(role):
    """Test that the check names the expected form of a constant per member."""
    with pytest.raises(ValidationError, match=r"PerMember\('target'\)"):
        PerMember(role)._check()


@pytest.mark.parametrize('length', [2 * math.pi, 2 * pi, np.float64(1.5), 3])
def test_period_accepts_a_positive_number_of_python_numpy_or_sage(length):
    """Test that a positive length of Python, NumPy, or Sage, such as `2 * pi` with the `pi` of Sage, is accepted."""
    Period(length)._check()


@pytest.mark.parametrize('length', [0, -1.0, math.inf, True, '2', var('L'), 1j])
def test_period_rejects_a_length_that_is_no_positive_finite_number(length):
    """Test that a length that is not a positive finite number is rejected with the form it suggests."""
    with pytest.raises(ValidationError, match=r'such as Period\(2 \* pi\)'):
        Period(length)._check()


def test_quantity_holds_its_name():
    """Test that a quantity holds the name it is given."""
    assert Quantity('energy').name == 'energy'


@pytest.mark.parametrize('name', ['', 3])
def test_quantity_rejects_a_name_that_is_not_a_nonempty_string(name):
    """Test that the check names the expected form of a quantity."""
    with pytest.raises(ValidationError, match=r"Quantity\('energy'\)"):
        Quantity(name)._check()


class OrderElement(Element):
    """Sites with a symmetric traceless order tensor."""

    def __init__(
        self,
        label: str,
        *,
        Q: Annotated[object, Tensor('traceless')] = 0.0,
        space: LatticeSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.Q = Q


class RelaxationInteraction(Interaction):
    """Relaxation `Q' = -Q (tr(Q^2) - S^2)` of an order tensor towards the order `S`."""

    def __init__(self, label: str, *, target: str, S: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.S = S

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the tensor, which reads it as a matrix."""
        super()._prepare(context)
        Q = context.get_value(f'{self.target}.Q')
        square = (Q * Q).trace()
        self.laws_ = [DynamicLaw(target=Q, rate=-(square - context.get_value('S') ** 2 / 2) * Q)]


def test_tensor_holds_its_symmetry():
    """Test that a tensor holds the symmetry of its matrix."""
    assert Tensor('traceless').symmetry == 'traceless'


def test_tensor_rejects_an_unknown_symmetry():
    """Test that the check names the expected form of a tensor."""
    with pytest.raises(ValidationError, match=r"Tensor\('traceless'\)"):
        Tensor('diagonal')._check()


def test_tensor_state_holds_the_independent_components_and_stays_traceless():
    """Test that a traceless tensor of a field is read as a matrix and relaxes to its order with two components."""
    start = np.tile([0.2, 0.1], (4, 1))
    sites = OrderElement('sites', Q=start, space=LatticeSpace((2, 2)))
    system = System(components=[sites, RelaxationInteraction('relax', target='sites')]).prepare()
    frames = np.asarray(system.simulate(horizon=_horizon(20, 10)).get_values('sites.Q'))
    assert frames.shape == (3, 4, 2)
    order = 2 * (frames[-1] ** 2).sum(axis=1)
    assert np.allclose(order, 0.5, atol=1e-4)
    assert np.allclose(frames[-1, :, 1] / frames[-1, :, 0], 0.5)


def _decay(s):
    """Return the decay of the tensor `Q` at unit rate."""
    Q = s.get_value('film.Q')
    return [DynamicLaw(target=Q, rate=-Q)]


def _smooth(s):
    """Return the relaxation of the tensor `Q` by the Laplacian of every entry of its matrix."""
    Q = s.get_value('film.Q')
    return [DynamicLaw(target=Q, rate=Q.apply_map(laplacian))]


def _film(space, laws, **settings):
    """Return a system of an order tensor on a lattice under the laws of one interaction."""
    rate = Interaction('rate', laws=laws)
    film = OrderElement('film', Q=settings.pop('Q', 0.0), space=space)
    return System(components=[film, rate], **settings)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_rate_law_relaxes_a_tensor_state(backend):
    """Test that a decay of the matrix of a tensor gives every independent component its rate."""
    start = np.tile([1.0, 0.5], (9, 1))
    system = _film(LatticeSpace((3, 3)), _decay, Q=start, backend=backend()).prepare()
    final = system.simulate(horizon=_horizon(1, 0.01)).get_values('film.Q')[-1]
    assert np.allclose(final, start * np.exp(-1.0), rtol=1e-4)


def test_tensor_relaxes_to_the_fixed_matrix_of_its_edges():
    """Test that a traceless tensor between edges holding one fixed matrix relaxes to it at every site within 1e-6."""
    anchor = np.array([[0.4, 0.3], [0.3, -0.4]])
    space = LatticeSpace((5, 5), boundary={'Q': ('fixed', anchor)})
    final = _film(space, _smooth).prepare().simulate(horizon=_horizon(60, 0.05)).get_values('film.Q')[-1]
    assert np.allclose(final, np.tile([0.4, 0.3], (25, 1)), atol=1e-6)


def test_tensor_rejects_a_fixed_edge_of_another_symmetry():
    """Test that a fixed matrix without the symmetry of its tensor raises an error that names the tensor."""
    space = LatticeSpace((4, 4), boundary={'Q': ('fixed', [[0.0, 1.0], [2.0, 0.0]])})
    with pytest.raises(ValidationError, match=r'film\.Q'):
        _film(space, _smooth).prepare()


def test_traceless_tensor_holds_five_components_in_three_dimensions():
    """Test that a symmetric traceless tensor on a lattice of three dimensions holds five components per site."""
    system = _film(LatticeSpace((4, 4, 4)), _decay, Q=np.tile([1.0, 0.0, 0.0, 0.5, 0.0], (64, 1))).prepare()
    assert np.shape(system.simulate(horizon=np.arange(2.0)).get_values('film.Q')) == (2, 64, 5)


def test_step_holds_the_state_and_the_time_to_advance_to():
    """Test that a step holds the state, the constants, and the time to advance to."""
    step = Step(0.0, np.ones(1), np.zeros(0), 2.0)
    assert (step.t, step.until, step.x.tolist()) == (0.0, 2.0, [1.0])


def test_structure_state_starts_without_structures_or_reporters():
    """Test that a structure state holds no structures and no reporters by default."""
    state = StructureState()
    assert (state.structures, state.reporters) == ({}, {})


def test_check_random_state_returns_a_generator_as_it_is():
    """Test that a generator is returned as it is, so its draws go on where they stopped."""
    generator = np.random.default_rng(0)
    assert check_random_state(generator) is generator


@pytest.mark.parametrize('random_state', [0, np.int64(3), None])
def test_check_random_state_starts_a_generator_from_a_seed_or_none(random_state):
    """Test that a seed or `None` starts a NumPy generator, and the same seed gives the same draws."""
    generator = check_random_state(random_state)
    assert isinstance(generator, np.random.Generator)
    if random_state is not None:
        assert generator.random() == np.random.default_rng(random_state).random()


@pytest.mark.parametrize('random_state', [0.5, '0', True])
def test_check_random_state_rejects_other_values(random_state):
    """Test that a random state that is neither a whole number, a generator, nor `None` raises an error."""
    with pytest.raises(ValidationError, match='A random state is a seed, a NumPy generator, or None'):
        check_random_state(random_state)
