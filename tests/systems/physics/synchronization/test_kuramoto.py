"""Test the `_kuramoto` module of `skcomplex.systems.physics.synchronization`."""

import math

import numpy as np
import pytest

from skcomplex.core.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.physics.common.oscillators import PhaseOscillatorElement, SitedOscillatorElement
from skcomplex.systems.physics.synchronization import (
    KuramotoCouplingInteraction,
    KuramotoSakaguchiChimeraSystem,
    KuramotoSystem,
    NonlocalRingChimeraSystem,
    OttAntonsenSystem,
)

from ....conftest import _horizon
from ..conftest import ACCURATE, _run, _run_observed, _series
from .conftest import _random_drift

THETA = np.array([0.1, 1.3, 2.9, -2.1, -0.8])


def test_delayed_kuramoto_synchronizes():
    """Test that strongly coupled delayed oscillators lock their phases, all to all and along a ring."""
    system = KuramotoSystem(n_oscillators=5, K=2.0, omega=1.0, sigma=0.06, tau=1.0, random_state=0)
    order = system.prepare().simulate(_horizon(50, 0.1)).get_values('order')
    assert order[-1] > 0.99
    ring = KuramotoSystem(
        n_oscillators=6,
        K=2.0,
        sigma=0.0,
        tau=0.5,
        graph='watts_strogatz',
        degree=2,
        rewiring=0.0,
        random_state=0,
    )
    assert len(ring.prepare().system_.interactions) == 6 + 12


@pytest.mark.parametrize(('K', 'synchronized'), [(0.3, False), (5.0, True)])
def test_kuramoto_on_networks_synchronizes_above_the_critical_coupling(K, synchronized):
    """Test that oscillators on a small-world network stay incoherent at weak coupling and synchronize at strong."""
    system = KuramotoSystem(n_oscillators=200, graph='watts_strogatz', K=K, sigma=0.5, random_state=0)
    order = np.asarray(_run_observed(system, 40.0, 0.5).get_values('order'))
    assert order[0] < 0.15
    assert bool(order[-10:].mean() > 0.8) is synchronized


@pytest.mark.parametrize('graph', ['watts_strogatz', 'erdos_renyi', 'barabasi_albert'])
def test_kuramoto_on_networks_builds_its_network(graph):
    """Test that every generator gives a valid system of oscillators on the nodes of its network."""
    system = KuramotoSystem(n_oscillators=40, graph=graph, degree=4, random_state=0).prepare().system_
    space = system.elements[0].space
    phases = system.simulate(horizon=0).get_values('oscillators.theta')[0]
    assert np.size(phases) == space.graph.number_of_nodes() == 40


@pytest.mark.parametrize(
    ('settings', 'name'),
    [({'graph': 'lattice'}, 'graph'), ({'n_oscillators': 1}, 'n_oscillators'), ({'tau': -1.0}, 'tau')],
)
def test_kuramoto_rejects_invalid_parameters(settings, name):
    """Test that an invalid parameter raises an error naming the system and the parameter."""
    with pytest.raises(ValidationError, match=f"The {name} of KuramotoSystem 'system'"):
        KuramotoSystem(**settings).prepare()


@pytest.mark.parametrize(('K', 'synchronized'), [(4.0, True), (0.5, False)])
def test_kuramoto_synchronizes_above_the_critical_coupling(K, synchronized):
    """Test that the Kuramoto order parameter grows above the critical coupling and stays small below it."""
    trajectory = _run(
        KuramotoSystem(n_oscillators=100, K=K, random_state=0),
        40.0,
        1.0,
        solver=ScipyODESolver(),
    )
    order = _series(trajectory, 'order')[0]
    assert (order[-10:].mean() > 0.8) == synchronized
    assert (order[-10:].mean() < 0.3) == (not synchronized)


def test_kuramoto_in_linear_time():
    """Test that Kuramoto has no space and no interaction along pairs, and its drift is the all-to-all sum."""
    system = KuramotoSystem(n_oscillators=50)
    components = system.prepare().system_
    assert components.space is None
    assert all(interaction.along is None for interaction in components.interactions)
    problem, theta, rates = _random_drift(system)
    omega = problem.parameters.read(problem.initial_parameters, 'rotation.omega')
    expected = omega + 4.0 / 50 * np.sin(theta[np.newaxis, :] - theta[:, np.newaxis]).sum(axis=1)
    np.testing.assert_allclose(rates, expected, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize(('factor', 'synchronized'), [(0.5, False), (2.0, True)])
def test_kuramoto_transition(factor, synchronized):
    """Test that 2000 oscillators stay incoherent at half the critical coupling and synchronize at twice it."""
    critical = 2 * math.sqrt(2 / math.pi)
    system = KuramotoSystem(
        n_oscillators=2000,
        K=factor * critical,
        solver=ScipyODESolver(method='RK45'),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=100)
    order = _series(trajectory, 'order')[0][trajectory.times >= 50].mean()
    assert (order > 0.6) == synchronized
    assert (order < 0.1) == (not synchronized)


def test_kuramoto_sakaguchi_populations_form_a_chimera():
    """Test that every population reads both populations and that one synchronizes while the other drifts."""
    system = KuramotoSakaguchiChimeraSystem(random_state=0)
    assert {(item.target, item.source) for item in system.prepare().system_.interactions} == {
        (target, source) for target in ('first', 'second') for source in ('first', 'second')
    }
    trajectory = _run(system, 200.0, 5.0, solver=ScipyODESolver())
    first, second = _series(trajectory, 'first_order', 'second_order')
    coherent, incoherent = max(first[-1], second[-1]), min(first[-1], second[-1])
    assert coherent > 0.99
    assert 0.3 < incoherent < 0.95


def test_nonlocal_ring_rotates_rigidly_when_synchronized():
    """Test that a synchronized ring turns at `omega - (2R + 1) sin(alpha) / (2R)`, counting every neighbour once."""
    system = NonlocalRingChimeraSystem(n_oscillators=30, R=4, omega=1.0, random_state=0).prepare().system_
    system.elements[0].theta = np.zeros(30)
    trajectory = system.set_params(solver=ACCURATE).prepare().simulate(horizon=_horizon(2, 0.5))
    theta = _series(trajectory, 'ring.theta')[0]
    assert np.allclose(theta[-1], theta[-1][0])
    assert theta[-1][0] == pytest.approx(2.0 * (1.0 - 9 * math.sin(1.46) / 8), rel=1e-6)


@pytest.mark.parametrize(('K', 'expected'), [(2.0, math.sqrt(0.5)), (0.8, 0.0)])
def test_ott_antonsen_order_parameter_reaches_its_fixed_point(K, expected):
    """Test that the order parameter settles at `sqrt(1 - 2 Delta / K)` above `K_c = 2 Delta` and at 0 below."""
    trajectory = _run(OttAntonsenSystem(K=K), 80.0, 1.0)
    x, y = _series(trajectory, 'field.x', 'field.y')
    assert math.hypot(x[-1], y[-1]) == pytest.approx(expected, abs=1e-4)


def _rate(element, coupling):
    """Return the rate of the phases of an element at its initial state."""
    problem = System(elements=[element], interactions=[coupling]).prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
    return problem.states.read(drift, f'{element.label}.theta')


@pytest.mark.parametrize('include_self', [False, True])
@pytest.mark.parametrize('reduce', ['sum', 'mean'])
def test_group_coupling_is_the_lagged_sine_sum(include_self, reduce):
    """Test that the group coupling, read from the group sums, is the sum of `K sin(theta_j - theta_i - alpha)`."""
    phases = PhaseOscillatorElement('phases', theta=THETA, n_members=5)
    coupling = KuramotoCouplingInteraction(
        'coupling',
        target='phases',
        K=0.7,
        alpha=0.4,
        reduce=reduce,
        include_self=include_self,
    )
    terms = 0.7 * np.sin(THETA[np.newaxis, :] - THETA[:, np.newaxis] - 0.4)
    if not include_self:
        np.fill_diagonal(terms, 0.0)
    expected = terms.sum(axis=1) / (1 if reduce == 'sum' else 5 - (0 if include_self else 1))
    np.testing.assert_allclose(_rate(phases, coupling), expected, atol=1e-12)


def test_coupling_within_a_radius_on_a_periodic_ring():
    """Test that oscillators on a periodic ring couple to their neighbours within the radius and to themselves."""
    ring = SitedOscillatorElement(
        'ring',
        theta=THETA,
        x=np.arange(5, dtype=float).reshape(-1, 1),
        n_members=5,
        space=ContinuousSpace((5.0,), boundary='periodic'),
    )
    coupling = KuramotoCouplingInteraction(
        'coupling',
        target='ring',
        K=0.7,
        alpha=0.4,
        include_self=True,
        neighborhood=Neighborhood('radius', {'radius': 1.5}),
    )
    expected = 0.7 * sum(np.sin(np.roll(THETA, shift) - THETA - 0.4) for shift in (-1, 0, 1))
    np.testing.assert_allclose(_rate(ring, coupling), expected, atol=1e-12)


def test_coupling_rejects_an_unknown_reduction():
    """Test that a reduction other than a sum or a mean is named in the error."""
    phases = PhaseOscillatorElement('phases', theta=THETA, n_members=5)
    coupling = KuramotoCouplingInteraction('coupling', target='phases', reduce='max')
    with pytest.raises(ValidationError, match="'max'"):
        System(elements=[phases], interactions=[coupling]).prepare()


def _natural_frequencies(system: KuramotoSystem) -> np.ndarray:
    """Return the natural frequencies of the rotation of a Kuramoto system without delay."""
    return np.asarray(system.prepare().system_.interactions[0].omega, dtype=float)


def test_kuramoto_normal_frequencies_are_unchanged():
    """Test that normal frequencies, named or by default, are the draws of before the option existed."""
    _, states = np.random.default_rng(0).spawn(2)
    states.uniform(0, 2 * math.pi, 50)
    expected = states.normal(0.0, 1.0, 50)
    np.testing.assert_array_equal(_natural_frequencies(KuramotoSystem(n_oscillators=50, random_state=0)), expected)
    named = KuramotoSystem(n_oscillators=50, frequencies='normal', random_state=0)
    np.testing.assert_array_equal(_natural_frequencies(named), expected)


def test_kuramoto_lorentzian_and_uniform_frequencies():
    """Test that Lorentzian frequencies are scaled Cauchy draws and uniform ones lie in their interval."""
    _, states = np.random.default_rng(1).spawn(2)
    states.uniform(0, 2 * math.pi, 20)
    expected = 1.0 + 0.5 * states.standard_cauchy(20)
    lorentzian = KuramotoSystem(n_oscillators=20, omega=1.0, sigma=0.5, frequencies='lorentzian', random_state=1)
    np.testing.assert_array_equal(_natural_frequencies(lorentzian), expected)
    uniform = _natural_frequencies(KuramotoSystem(n_oscillators=1000, omega=1.0, sigma=0.5, frequencies='uniform'))
    assert np.all((uniform >= 0.5) & (uniform <= 1.5))


def test_kuramoto_given_frequencies():
    """Test that given frequencies reach the rotation, and a number other than one per oscillator is an error."""
    system = KuramotoSystem(n_oscillators=3, frequencies='given', frequencies_params={'values': [0.1, 0.2, 0.3]})
    assert _natural_frequencies(system).tolist() == [0.1, 0.2, 0.3]
    with pytest.raises(ValidationError, match='n_oscillators=3'):
        system.set_params(frequencies_params={'values': [0.1, 0.2, 0.3, 0.4]}).prepare()


@pytest.mark.parametrize(
    'settings',
    [
        {'frequencies': 'cauchy'},
        {'frequencies': [0.1, 0.2, 0.3]},
    ],
)
def test_kuramoto_rejects_unknown_frequencies(settings):
    """Test that a distribution that is no option, an array included, raises an error naming the options."""
    with pytest.raises(ValidationError, match="'normal', 'lorentzian', 'uniform', 'given'"):
        KuramotoSystem(n_oscillators=3, **settings).prepare()


def test_kuramoto_rejects_frequency_settings_of_another_option():
    """Test that settings of a drawn distribution or other settings of given frequencies raise errors."""
    with pytest.raises(ValidationError, match='frequencies_params'):
        KuramotoSystem(n_oscillators=3, frequencies_params={'values': [0.1, 0.2, 0.3]}).prepare()
    with pytest.raises(ValidationError, match='frequencies_params'):
        KuramotoSystem(n_oscillators=3, frequencies='given', frequencies_params={'value': [0.1]}).prepare()


@pytest.mark.slow
@pytest.mark.parametrize(('factor', 'synchronized'), [(0.5, False), (2.0, True)])
def test_kuramoto_lorentzian_transition(factor, synchronized):
    """Test that 2000 oscillators of Lorentzian quantiles synchronize only above the critical coupling `2 sigma`."""
    size, sigma = 2000, 0.5
    quantiles = sigma * np.tan(np.pi * ((np.arange(size) + 0.5) / size - 0.5))
    system = KuramotoSystem(
        n_oscillators=size,
        K=factor * 2 * sigma,
        sigma=sigma,
        frequencies='given',
        frequencies_params={'values': quantiles},
        solver=ScipyODESolver(method='RK45'),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=100)
    order = _series(trajectory, 'order')[0][trajectory.times >= 50].mean()
    assert (order > 0.6) == synchronized
    assert (order < 0.1) == (not synchronized)


def test_kuramoto_without_delay_couples_through_the_mean_field():
    """Test that a delay of 0 builds one group with the mean-field coupling, and a negative delay is an error."""
    system = KuramotoSystem(n_oscillators=5, tau=0.0).prepare().system_
    assert [element.n_members for element in system.elements] == [5]
    assert [type(interaction).__name__ for interaction in system.interactions] == [
        'PhaseRotationInteraction',
        'KuramotoCouplingInteraction',
    ]
    assert system.interactions[1].reduce == 'mean'
    with pytest.raises(ValidationError, match='tau'):
        KuramotoSystem(tau=-1.0).prepare()
