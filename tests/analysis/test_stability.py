"""Test the stability analysis: fixed points, Jacobians, stability, nullclines, divergence, and dispersion."""

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, Expression, sin

from skcomplex.analysis import stability
from skcomplex.analysis._stability import _Dynamics, _read_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import divergence, laplacian, neighbors, reduction
from skcomplex.components.spaces import LatticeSpace, NetworkSpace
from skcomplex.errors import AnalysisError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember, Role

from ..conftest import _logistic_growth, _logistic_map, _lorenz, _lotka_volterra, _sir
from .conftest import _adler, _generalized_lotka_volterra, _harmonic_oscillator, _kuramoto_sivashinsky

CASCADE_POINT = [1.199, -0.633, -0.967, -0.997]
FOLD = math.sqrt(4 / 27)


def _stability(source, **settings):
    """Return the stability of a source."""
    return stability(source, **settings)


def _equations(
    states: Mapping[str, float],
    rate: Callable[[SimpleNamespace], Expression],
    params: Mapping[str, float] | None = None,
) -> System:
    """Return the element `state` moved by one rate law per state, written as the interaction `equations`."""
    equations = Interaction(
        'equations',
        constants=params,
        laws=lambda s: [DynamicLaw(target=s.get_value(f'state.{name}'), rate=rate(s)) for name in states],
    )
    return System(components=[Element('state', states=states), equations])


def _cusp_form(beta1: float, beta2: float) -> System:
    """Return the cusp normal form `x' = beta1 + beta2 x - x^3` of the element `form`."""
    cusp = Interaction(
        'cusp_form',
        constants={'beta1': beta1, 'beta2': beta2},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('form.x'),
                rate=s.get_value('beta1') + s.get_value('beta2') * s.get_value('form.x') - s.get_value('form.x') ** 3,
            ),
        ],
    )
    return System(components=[Element('form', states={'x': 0.5}), cusp])


def _cascade_push(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the tipping of every element, pushed by its neighbours `d (x_j + 1)` and its control `c`."""
    x = s.get_value('elements.x')
    push = neighbors(s.get_value('d') * (s.get_value('elements.other').x + 1))
    return [DynamicLaw(target=x.diff(s.get_value('time')), rate=-(x**3) + x + FOLD * s.get_value('c') + push)]


def _tipping_cascade(c: Sequence[float], d: float) -> System:
    """Return the tipping elements `elements` on the path of four nodes, coupled by the interaction `coupling`."""
    elements = Element('elements', states={'x': np.full(4, -1.0)}, space=NetworkSpace(nx.path_graph(4)))
    cascade = Interaction(
        'coupling',
        constants={'d': d, 'c': PerMember('elements', np.asarray(c, dtype=float))},
        laws=_cascade_push,
    )
    return System(components=[elements, cascade])


def _coupled_logistic_maps(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the logistic map of every node mixed with the mean map of its neighbours."""
    x, other = s.get_value('maps.x'), s.get_value('maps.other').x
    mean = neighbors(s.get_value('r') * other * (1 - other), kind='mean')
    return [
        DynamicLaw(
            target=x,
            update=(1 - s.get_value('epsilon')) * (s.get_value('r') * x * (1 - x)) + s.get_value('epsilon') * mean,
        ),
    ]


def _rate(label, state, rate, target='cells'):
    """Return an interaction that adds a rate, a function of the view, to a state of its target."""
    return Interaction(
        label,
        laws=lambda s: [DynamicLaw(target=s.get_value(f'{target}.{state}', order=1), rate=rate(s))],
    )


class _BrusselatorFieldElement(Element):
    """Field of the Brusselator that holds its supplies `a` and `b` and its diffusivities beside `u` and `v`."""

    def __init__(self, label, *, u=1.0, v=3.0, a=1.0, b=3.0, Du=1.0, Dv=8.0, space=None):
        super().__init__(label, space=space)
        self.u = u
        self.v = v
        self.a = a
        self.b = b
        self.Du = Du
        self.Dv = Dv


def _autocatalysis(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the cubic autocatalysis `v + 2 u -> 3 u` of the cells."""
    propensity = SR(s.get_value('k')) * s.get_value('cells.v') * s.get_value('cells.u') ** 2
    return [
        DynamicLaw(target=s.get_value('cells.v'), rate=-1 * propensity),
        DynamicLaw(target=s.get_value('cells.u'), rate=1 * propensity),
    ]


def _brusselator(b, *, discretization='spectral', boundary='periodic'):
    """Return a one-dimensional Brusselator field at its uniform state `(1, b)`."""
    space = LatticeSpace((128,), spacing=0.5, boundary=boundary, discretization=discretization)
    cells = _BrusselatorFieldElement('cells', u=1.0, v=b, a=1.0, b=b, Du=1.0, Dv=8.0, space=space)
    reactions = [
        _rate('feed', 'u', lambda s: s.get_value('cells.a')),
        _rate('loss', 'u', lambda s: -s.get_value('cells.b') * s.get_value('cells.u')),
        _rate('gain', 'v', lambda s: s.get_value('cells.b') * s.get_value('cells.u')),
        Interaction('autocatalysis', constants={'k': 1.0}, laws=_autocatalysis),
        _rate('decay', 'u', lambda s: -s.get_value('cells.u')),
    ]
    diffusions = [
        _rate('u_diffusion', 'u', lambda s: s.get_value('cells.Du') * laplacian(s.get_value('cells.u'))),
        _rate('v_diffusion', 'v', lambda s: s.get_value('cells.Dv') * laplacian(s.get_value('cells.v'))),
    ]
    return System(components=[cells, *reactions, *diffusions])


@pytest.mark.slow
def test_lotka_volterra_centre():
    """Test that the predator-prey interior point is `(d / b, r / a)` with purely imaginary eigenvalues, a centre."""
    system = _lotka_volterra()
    analysis = _stability(system)
    d, b, r, a = (SR.var(name) for name in ('d_death', 'b_predation', 'r_growth', 'a_predation'))
    index = next(index for index, point in enumerate(analysis.fixed_points) if point['prey.x'] != 0)
    interior = analysis.fixed_points[index]
    assert bool(interior['prey.x'] == d / b)
    assert bool(interior['predators.x'] == r / a)
    assert analysis.classifications[index] == 'centre'
    assert abs(analysis.eigenvalues[index].real).max() < 1e-9
    assert _stability(system, kind_params={'points': [{'prey.x': 0, 'predators.x': 0}]}).classifications == ['saddle']


def test_logistic_map_fixed_point_is_stable():
    """Test that the logistic map's fixed point `1 - 1 / r` is stable at r = 2.5 and 0 is unstable."""
    analysis = _stability(_logistic_map(r=2.5))
    classes = {
        round(float(point['map.x'].subs({SR.var('r_logistic'): 2.5})), 9): classification
        for point, classification in zip(analysis.fixed_points, analysis.classifications, strict=True)
    }
    assert classes == {0.6: 'stable', 0.0: 'unstable'}


def test_constants_substitute_before_solving():
    """Test that constant values given by path give numeric fixed points."""
    points = _stability(
        _lorenz(),
        kind_params={'constants': {'flow.rho': 28.0, 'flow.beta': 8 / 3}},
    ).fixed_points
    assert sorted(round(float(point['lorenz.z']), 6) for point in points) == [0.0, 27.0, 27.0]


@pytest.mark.slow
def test_volume_preservation():
    """Test that the frictionless harmonic oscillator has divergence 0 and Lorenz contracts volumes."""
    assert _stability(_harmonic_oscillator()).divergence == 0
    sigma, beta = SR.var('sigma_flow'), SR.var('beta_flow')
    assert bool(_stability(_lorenz()).divergence == -sigma - beta - 1)


def test_jacobian_and_nullclines():
    """Test the Jacobian's shape and the nullclines of a two-state system."""
    analysis = _stability(_lotka_volterra())
    assert analysis.jacobian.dimensions() == (2, 2)
    assert set(analysis.nullclines) == {'prey.x', 'predators.x'}


def test_jump_process_has_no_vector_field():
    """Test that stochastic jump systems are rejected."""
    with pytest.raises(AnalysisError, match='jump process'):
        _stability(_sir(mode='jump'))


def _hawks_and_doves(V=2.0, C=3.0, size=2):
    """Return replicator dynamics of hawks and doves as the members of a group."""
    payoff = np.array([[(V - C) / 2, V], [0.0, V / 2]])

    def replication(s):
        """Return the replicator dynamics of the members."""
        x = s.get_value('population.x')
        return [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=x * (reduction(x, weights=payoff) - reduction(x * reduction(x, weights=payoff))),
            ),
        ]

    return System(
        components=[
            Element('population', states={'x': [1 / size] * size}, constants={'n_members': size}),
            Interaction('replication', laws=replication),
        ],
    )


def test_hawks_and_doves_as_group():
    """Test that hawks and doves, two members of a group, have the stable fixed point with `V / C` hawks."""
    analysis = _stability(_hawks_and_doves())
    index = next(index for index, point in enumerate(analysis.fixed_points) if point['population.x[0]'] not in {0, 1})
    interior = analysis.fixed_points[index]
    assert float(interior['population.x[0]']) == pytest.approx(2 / 3)
    assert float(interior['population.x[1]']) == pytest.approx(1 / 3)
    assert analysis.classifications[index] == 'stable node'


def test_group_above_limit():
    """Test that the Jacobian of a group of 1000 members that reads reductions states the limit of 64 members."""
    group = Element('group', states={'x': 0.0}, constants={'n_members': 1000})
    system = System(
        components=[
            group,
            _rate('pull', 'x', lambda s: reduction(s.get_value('group.x')) - s.get_value('group.x'), 'group'),
        ],
    )
    with pytest.raises(AnalysisError, match=r'limit of 64 members.*smaller group'):
        _stability(system)


def test_points_are_the_given_points():
    """Test that given points replace the fixed points found by solving."""
    analysis = _stability(
        _lotka_volterra(),
        kind_params={'points': [{'prey.x': 0, 'predators.x': 0}]},
    )
    assert analysis.fixed_points == [{'prey.x': 0, 'predators.x': 0}]
    assert len(analysis.eigenvalues) == 1


def test_dispersion_relation_finds_the_turing_band():
    """Test that the Brusselator above its Turing threshold grows on the analytic band within one grid wavenumber."""
    relation = _stability(_brusselator(1.9), kind='dispersion')
    gap = np.sqrt(6.2**2 - 32)
    low, high = np.sqrt((6.2 - gap) / 16), np.sqrt((6.2 + gap) / 16)
    step = 2 * np.pi / (128 * 0.5)
    assert relation.uniform == pytest.approx({'u': 1.0, 'v': 1.9})
    assert relation.band.min() == pytest.approx(low, abs=step)
    assert relation.band.max() == pytest.approx(high, abs=step)
    assert relation.growth_rates[relation.magnitudes == 0] < 0


@pytest.mark.slow
def test_dispersion_relation_of_finite_differences_and_below_threshold():
    """Test that finite differences agree with spectral modes at long waves, and that no mode grows below threshold."""
    spectral = _stability(_brusselator(1.9), kind='dispersion')
    stencil = _stability(_brusselator(1.9, discretization='finite-difference'), kind='dispersion')
    long = spectral.magnitudes < 0.3
    assert stencil.growth_rates[long] == pytest.approx(spectral.growth_rates[long], abs=1e-2)
    assert _stability(_brusselator(1.7), kind='dispersion').band.size == 0


def test_dispersion_relation_rejects_an_interaction_on_another_component():
    """Test that an interaction binding a component other than the field has no place in the dispersion relation."""
    system = _brusselator(1.9)
    system.components.append(
        _rate('elsewhere', 'u', lambda s: s.get_value('other.Du') * laplacian(s.get_value('other.u')), 'other'),
    )
    with pytest.raises(AnalysisError, match='other than the field'):
        _stability(system, kind='dispersion')


def test_dispersion_relation_rejects_non_periodic_fields_and_data():
    """Test that a field with walls has no Fourier modes, and that an array is not a system."""
    with pytest.raises(AnalysisError, match='periodic lattice'):
        _stability(_brusselator(1.9, boundary='fixed'), kind='dispersion')
    with pytest.raises(AnalysisError, match='from a system'):
        _stability(np.zeros(4), kind='dispersion')


def test_dispersion_relation_of_kuramoto_sivashinsky():
    """Test that the spectral derivatives of Kuramoto Sivashinsky give the growth rate `q^2 - q^4`."""
    relation = _stability(_kuramoto_sivashinsky(), kind='dispersion')
    q = relation.magnitudes
    assert relation.growth_rates == pytest.approx(q**2 - q**4, abs=1e-9)
    assert relation.band.max() < 1


def test_dispersion_relation_of_a_central_difference():
    """Test that the flux `u^2 / 2` around `u = 2` carries a mode at the frequency `-2 sin(k h) / h`."""
    space = LatticeSpace(32, spacing=0.5, discretization='finite-difference')
    line = Element('line', states={'u': np.full(32, 2.0)}, space=space)
    transport = _rate('transport', 'u', lambda s: -divergence([s.get_value('line.u') ** 2 / 2]), 'line')
    relation = stability(
        System(components=[line, transport]),
        kind='dispersion',
        kind_params={'at': {'u': 2.0}},
    )
    assert relation.growth_rates == pytest.approx(0.0, abs=1e-12)
    assert relation.frequencies == pytest.approx(-2 * np.sin(relation.wavenumbers[:, 0] * 0.5) / 0.5)


def test_stability_checks_its_kind_and_settings():
    """Test that an unknown kind and a setting the kind ignores raise errors."""
    with pytest.raises(AnalysisError, match='fixed-points, dispersion'):
        stability(_lotka_volterra(), kind='unknown')
    with pytest.raises(AnalysisError, match="does not read 'points'"):
        stability(_lotka_volterra(), kind='dispersion', kind_params={'points': [{'x': 0.0}]})


class _Fisher(Interaction):
    """Interaction of Fisher's equation, `u' = r u (1 - u) + D laplacian(u)`."""

    def __init__(self, label, *, target: Role = 'plate', D=1.0, r=0.5):
        super().__init__(label)
        self.target = target
        self.D = D
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        u, t = context.get_value(f'{self.target}.u'), context.get_value('time')
        self.laws_ = [
            DynamicLaw(
                target=u.diff(t),
                rate=context.get_value('r') * u * (1 - u) + context.get_value('D') * laplacian(u),
            ),
        ]


def test_dispersion_relation_of_a_system_of_a_plain_element():
    """Test that the modes of Fisher's equation around `u = 1` decay at `r + 2 - 2 cos(k)` on a unit lattice."""
    plate = Element('plate', states={'u': np.full(16, 0.9)}, space=LatticeSpace(16))
    relation = stability(System(components=[plate, _Fisher('fisher')]), kind='dispersion')
    assert relation.uniform == pytest.approx({'u': 1.0})
    assert relation.growth_rates == pytest.approx(-0.5 - (2 - 2 * np.cos(relation.magnitudes)))


def test_dispersion_relation_reads_the_params_of_a_one_off_interaction():
    """Test that Fisher's equation written as a one-off interaction with `params` has the same dispersion relation."""
    plate = Element('plate', states={'u': np.full(16, 0.9)}, space=LatticeSpace(16))
    fisher = Interaction(
        'fisher',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('plate.u').diff(s.get_value('time')),
                rate=s.get_value('r') * s.get_value('plate.u') * (1 - s.get_value('plate.u'))
                + s.get_value('D') * laplacian(s.get_value('plate.u')),
            ),
        ],
        constants={'D': 1.0, 'r': 0.5},
    )
    relation = stability(System(components=[plate, fisher]), kind='dispersion')
    assert relation.growth_rates == pytest.approx(-0.5 - (2 - 2 * np.cos(relation.magnitudes)))


def _spread(s):
    """Return the diffusion of the plate at the coefficient `D` of the interaction `growth`."""
    return [
        DynamicLaw(
            target=s.get_value('plate.u').diff(s.get_value('time')),
            rate=s.get_value('growth').D * laplacian(s.get_value('plate.u')),
        ),
    ]


def test_dispersion_relation_reads_a_constant_of_another_interaction():
    """Test that a diffusion that reads `s.growth.D` gives the dispersion relation of Fisher's equation."""
    plate = Element('plate', states={'u': np.full(16, 0.9)}, space=LatticeSpace(16))
    growth = Interaction(
        'growth',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('plate.u').diff(s.get_value('time')),
                rate=s.get_value('r') * s.get_value('plate.u') * (1 - s.get_value('plate.u')),
            ),
        ],
        constants={'D': 1.0, 'r': 0.5},
    )
    spread = Interaction('spread', laws=_spread)
    relation = stability(System(components=[plate, growth, spread]), kind='dispersion')
    assert relation.growth_rates == pytest.approx(-0.5 - (2 - 2 * np.cos(relation.magnitudes)))


@pytest.mark.slow
def test_stability_gives_exact_multipliers_of_float_constants():
    """Test that the multiplier `2 - r` of the logistic map at `r = 3.2` is exactly -1.2, after the point at 0."""
    result = stability(_logistic_map(r=3.2))
    assert [str(point['map.x']) for point in result.fixed_points] == ['0', '(r_logistic - 1)/r_logistic']
    assert [complex(item[0]) for item in result.eigenvalues] == [3.2, -1.2]


@pytest.mark.slow
def test_stability_of_a_normal_form_written_as_a_dynamical_system():
    """Test that the pitchfork normal form gives two stable branches around an unstable origin, in order."""
    pitchfork = _equations(
        {'m': 0.1},
        lambda s: s.get_value('a') * s.get_value('state.m') - s.get_value('b') * s.get_value('state.m') ** 3,
        {'a': 1.0, 'b': 4.0},
    )
    result = stability(pitchfork)
    assert [float(SR(point['state.m']).subs(a_equations=1.0, b_equations=4.0)) for point in result.fixed_points] == [
        -0.5,
        0.0,
        0.5,
    ]
    assert result.classifications == ['stable node', 'unstable node', 'stable node']


@pytest.mark.slow
def test_stability_differentiates_the_lotka_volterra_interaction():
    """Test that one species of generalized Lotka-Volterra has the Jacobian `b + 2 a x` and a stable node at 2."""
    system = _generalized_lotka_volterra(x=[0.5], b=[1.0], a=[[-0.5]])
    analysis = stability(system, kind_params={'constants': {'growth.b': [1.0]}})
    points = sorted(float(point['species.x[0]']) for point in analysis.fixed_points)
    assert points == pytest.approx([0.0, 2.0])
    at_two = stability(system, kind_params={'points': [{'species.x[0]': 2.0}]})
    assert complex(at_two.eigenvalues[0][0]).real == pytest.approx(-1.0)
    assert at_two.classifications == ['stable node']


@pytest.mark.parametrize(
    ('a', 'point', 'expected'),
    [
        ([[-1.0, 0.0], [0.0, -1.0]], (1.0, 2.0), [-2.0, -1.0]),
        ([[-1.0, -0.5], [-0.5, -1.0]], (0.0, 2.0), [-2.0, 0.0]),
    ],
)
def test_stability_keeps_per_member_interaction_constants(a, point, expected):
    """Test that every species reads its own growth rate, as `diag(b + A x) + diag(x) A` of NumPy gives."""
    b, x = np.array([1.0, 2.0]), np.array(point)
    system = _generalized_lotka_volterra(x=[0.5, 0.5], b=b.tolist(), a=a)
    analysis = stability(system, kind_params={'points': [{'species.x[0]': x[0], 'species.x[1]': x[1]}]})
    jacobian = np.diag(b + np.asarray(a) @ x) + np.diag(x) @ np.asarray(a)
    eigenvalues = sorted(complex(value).real for value in analysis.eigenvalues[0])
    assert eigenvalues == pytest.approx(sorted(np.linalg.eigvals(jacobian).real))
    assert eigenvalues == pytest.approx(expected)


def test_stability_finds_the_fixed_points_of_per_member_growth_rates():
    """Test that two independent species with growth rates 1 and 2 have the fixed points of both rates."""
    system = _generalized_lotka_volterra(x=[0.5, 0.5], b=[1.0, 2.0], a=[[-1.0, 0.0], [0.0, -1.0]])
    analysis = stability(system, kind_params={'constants': {'growth.b': [1.0, 2.0]}})
    names = ('species.x[0]', 'species.x[1]')
    points = {tuple(round(float(point[name]), 9) for name in names) for point in analysis.fixed_points}
    assert points == {(0.0, 0.0), (0.0, 2.0), (1.0, 0.0), (1.0, 2.0)}


def test_stability_reads_the_control_of_every_node():
    """Test that every node of a tipping cascade reads its own control `c`, not the control of the first node."""
    system = _tipping_cascade([1.2, 0.0, 0.0, 0.0], 0.17)
    dynamics = _Dynamics._get_dynamics_of(_read_system(system))
    controls = {str(item): value for item, value in dynamics.constants.items() if str(item).startswith('c_')}
    assert controls == {'c_coupling__0': 1.2, 'c_coupling__1': 0.0, 'c_coupling__2': 0.0, 'c_coupling__3': 0.0}
    assert all(f'c_coupling__{node}' in str(rate) for node, rate in enumerate(dynamics.rates))


def _cascade_jacobian(x, d=0.17):
    """Return the Jacobian `diag(1 - 3 x_i^2) + d A` of the tipping cascade on the path of four elements."""
    return np.diag(1 - 3 * np.asarray(x) ** 2) + d * nx.to_numpy_array(nx.path_graph(4))


def test_stability_includes_neighbour_sums():
    """Test that the Jacobian of a tipping cascade holds the coupling `d A` of the neighbour sum."""
    system = _tipping_cascade([1.2, 0.0, 0.0, 0.0], 0.17)
    point = {f'elements.x[{node}]': value for node, value in enumerate(CASCADE_POINT)}
    result = stability(system, kind_params={'points': [point]})
    substitution = {SR.var(f'x_elements__{node}'): value for node, value in enumerate(CASCADE_POINT)}
    substitution[SR.var('d_coupling')] = 0.17
    jacobian = np.array([[float(entry) for entry in row] for row in result.jacobian.subs(substitution).rows()])
    np.testing.assert_allclose(jacobian, _cascade_jacobian(CASCADE_POINT))
    expected = np.sort(np.linalg.eigvalsh(_cascade_jacobian(CASCADE_POINT)))
    np.testing.assert_allclose(np.sort(result.eigenvalues[0].real), expected, atol=1e-9)
    assert expected[-1] == pytest.approx(-0.175, abs=1e-3)
    assert result.classifications == ['stable node']


@pytest.mark.slow
def test_stability_finds_fixed_points_of_a_network():
    """Test that the fixed points of a tipping cascade are found without points, each with zero rates."""
    system = _tipping_cascade([1.2, 0.0, 0.0, 0.0], 0.17)
    result = stability(system)
    assert result.fixed_points
    controls = np.array([1.2, 0.0, 0.0, 0.0]) * np.sqrt(4 / 27)
    adjacency = nx.to_numpy_array(nx.path_graph(4))
    for point in result.fixed_points:
        x = np.array([float(point[f'elements.x[{node}]']) for node in range(4)])
        rates = -(x**3) + x + controls + 0.17 * adjacency @ (x + 1)
        np.testing.assert_allclose(rates, 0.0, atol=1e-8)


def test_stability_writes_out_a_neighbour_mean():
    """Test that coupled logistic maps with a neighbour mean get the Jacobian of their closed form."""
    graph = nx.path_graph(3)
    x = np.array([0.2, 0.5, 0.7])
    maps = Element('maps', states={'x': list(x)}, space=NetworkSpace(graph))
    coupling = Interaction(
        'coupling',
        constants={'r': 3.5, 'epsilon': 0.3},
        laws=_coupled_logistic_maps,
    )
    result = stability(System(components=[maps, coupling]), kind_params={'points': [{'maps.x': list(x)}]})
    adjacency = nx.to_numpy_array(graph)
    slopes = 3.5 * (1 - 2 * x)
    expected = 0.7 * np.diag(slopes) + 0.3 * adjacency / adjacency.sum(axis=1, keepdims=True) * slopes[None, :]
    np.testing.assert_allclose(
        np.sort(result.eigenvalues[0].real),
        np.sort(np.linalg.eigvals(expected).real),
        atol=1e-9,
    )


def _maximum_push(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the push of every element by the largest state of its neighbours."""
    x = s.get_value('elements.x')
    return [
        DynamicLaw(
            target=x.diff(s.get_value('time')),
            rate=-x + neighbors(s.get_value('elements.other').x, kind='max'),
        ),
    ]


def test_stability_rejects_a_neighbour_maximum():
    """Test that a neighbour maximum, which has no explicit sum, raises an error naming it."""
    elements = Element('elements', states={'x': [0.0, 0.1, 0.2]}, space=NetworkSpace(nx.path_graph(3)))
    push = Interaction('push', laws=_maximum_push)
    system = System(components=[elements, push])
    with pytest.raises(AnalysisError, match="kind 'max'"):
        stability(system)


def test_stability_reads_a_group_state_by_name():
    """Test that a point may give a group state by its name, with one value per member."""
    system = _tipping_cascade([1.2, 0.0, 0.0, 0.0], 0.17)
    by_name = stability(system, kind_params={'points': [{'elements.x': CASCADE_POINT}]})
    point = {f'elements.x[{node}]': value for node, value in enumerate(CASCADE_POINT)}
    by_component = stability(system, kind_params={'points': [point]})
    assert by_name.fixed_points == [point]
    np.testing.assert_allclose(by_name.eigenvalues[0], by_component.eigenvalues[0])


def test_stability_rejects_a_wrong_number_of_member_values():
    """Test that a group state given with too few values raises an error naming it and its components."""
    system = _tipping_cascade([1.2, 0.0, 0.0, 0.0], 0.17)
    with pytest.raises(AnalysisError, match=r'3 values of elements\.x, which has 4 components'):
        stability(system, kind_params={'points': [{'elements.x': [1.0, 0.0, -1.0]}]})


@pytest.mark.slow
@pytest.mark.parametrize(
    ('beta1', 'beta2', 'expected'),
    [(0.5, 1.0, pytest.approx(1.191487883)), (0.0, -1.0, pytest.approx(0.0, abs=1e-12))],
)
def test_stability_drops_complex_roots(beta1, beta2, expected):
    """Test that the cusp keeps its one real fixed point and drops the two complex roots of its cubic."""
    result = stability(_cusp_form(beta1, beta2))
    values = {SR.var('beta1_cusp_form'): beta1, SR.var('beta2_cusp_form'): beta2}
    assert [complex(SR(point['form.x']).subs(values)).real for point in result.fixed_points] == [expected]
    assert result.classifications == ['stable node']


@pytest.mark.slow
def test_stability_keeps_real_roots_written_with_complex_numbers():
    """Test that the three real roots of the cusp in its bistable region are kept, though Cardano writes them with I."""
    result = stability(_cusp_form(0.1, 1.0))
    assert len(result.fixed_points) == 3
    assert result.classifications == ['stable node', 'unstable node', 'stable node']


@pytest.mark.slow
def test_stability_returns_no_fixed_points_when_every_root_is_complex():
    """Test that `x' = a + x^2` with `a > 0`, whose roots are `±i sqrt(a)`, has no fixed points."""
    system = _equations({'x': 0.0}, lambda s: s.get_value('a') + s.get_value('state.x') ** 2, {'a': 1.0})
    result = stability(system)
    assert result.fixed_points == []
    assert result.classifications == []


@pytest.mark.slow
@pytest.mark.parametrize(
    ('constants', 'expected'),
    [
        (None, ['-arcsin(detuning_locking/epsilon_locking)', 'pi + arcsin(detuning_locking/epsilon_locking)']),
        ({'locking.detuning': 0.5}, ['-1/6*pi', '7/6*pi']),
    ],
)
def test_stability_finds_both_branches_of_a_periodic_equation(constants, expected):
    """Test that the Adler equation has the unstable branch `-arcsin(Δω/ε)` and the stable branch `π + arcsin(Δω/ε)`."""
    result = stability(
        _adler(detuning=0.5),
        kind_params={'constants': constants},
    )
    assert [str(point['difference.phi']) for point in result.fixed_points] == expected
    assert result.classifications == ['unstable node', 'stable node']


@pytest.mark.slow
def test_stability_has_no_fixed_points_outside_the_locking_range():
    """Test that the Adler equation with a detuning above the coupling has no fixed points."""
    result = stability(_adler(detuning=2.0))
    assert result.fixed_points == []


@pytest.mark.slow
def test_stability_reads_periodic_states():
    """Test that the Adler phase is periodic, while the logistic population keeps its two fixed points 0 and K."""
    adler = stability(_adler(detuning=0.5))
    values = {SR.var('detuning_locking'): 0.5, SR.var('epsilon_locking'): 1.0}
    phases = [float(SR(point['difference.phi']).subs(values)) for point in adler.fixed_points]
    assert phases == pytest.approx([-np.pi / 6, 7 * np.pi / 6])
    logistic = stability(_logistic_growth())
    assert [str(point['population.x']) for point in logistic.fixed_points] == ['0', 'K_growth']


@pytest.mark.slow
def test_stability_finds_every_fixed_point_in_one_period():
    """Test that `x' = sin(2 x)` has four fixed points in one period, alternately stable and unstable."""
    system = _equations({'x': 0.1}, lambda s: sin(2 * s.get_value('state.x')))
    result = stability(system)
    values = [float(SR(point['state.x'])) for point in result.fixed_points]
    assert values == pytest.approx([-np.pi / 2, 0.0, np.pi / 2, np.pi], abs=1e-6)
    assert result.classifications == ['stable node', 'unstable node', 'stable node', 'unstable node']
