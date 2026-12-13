"""Test the `_tipping_types` module of `skcomplex.systems.physics.climate`."""

import math

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.physics.climate import (
    LeadingFollowingCascadeSystem,
    RampedStochasticFoldSystem,
    SuteraFraedrichTippingSystem,
)

from ....conftest import _horizon
from ..conftest import _run_default


def _final(system):
    """Return the trajectory of a cascade run with a fixed seed to time 500."""
    return system.set_params(random_state=0).prepare().simulate(horizon=_horizon(500, 0.5))


def test_sutera_fraedrich_tipping_has_a_critical_rate():
    """Test that a slow ramp keeps the warm state and a fast one tips it, around the critical rate 0.175."""
    solver = SuteraFraedrichTippingSystem().prepare().system_.solver
    slow = _run_default(
        SuteraFraedrichTippingSystem(tipping='rate', rho=0.16),
        until=300.0,
        dt=1.0,
        solver=solver,
    ).get_values(
        'earth.T',
    )
    fast = _run_default(
        SuteraFraedrichTippingSystem(tipping='rate', rho=0.2),
        until=300.0,
        dt=1.0,
        solver=solver,
    ).get_values(
        'earth.T',
    )
    assert slow.min() > 290
    assert slow[-1] > 300
    assert 240 < fast[-1] < 260


def _temperatures(system, horizon=None):
    """Return the temperatures and the controls of a run of a tipping system to a horizon."""
    trajectory = system.prepare().simulate(horizon)
    return np.ravel(trajectory.get_values('earth.T')), np.ravel(trajectory.get_values('earth.mu'))


@pytest.mark.parametrize(
    ('params', 'until', 'final'),
    [
        ({'tipping': 'noise', 'random_state': 0}, 3000, 249.7),
        ({'tipping': 'rate', 'rho': 0.25}, 300, 249.7),
    ],
    ids=['noise', 'rate'],
)
def test_sutera_fraedrich_tipping_settles_at_the_cold_equilibrium(params, until, final):
    """Test that a noise- or rate-tipped state stays finite and above 100 K and ends near the cold equilibrium."""
    temperatures, _ = _temperatures(SuteraFraedrichTippingSystem(**params), np.arange(2 * until + 1) * 0.5)
    assert np.isfinite(temperatures).all()
    assert temperatures.min() > 100
    assert temperatures[-1] == pytest.approx(final, abs=5.0)


def test_sutera_fraedrich_bifurcation_falls_to_the_ice_covered_equilibrium():
    """Test that the state past the fold stays above 100 K and ends near `(c1 mu ice_coalbedo)^(1/4)`."""
    system = SuteraFraedrichTippingSystem(tipping='bifurcation')
    temperatures, controls = _temperatures(system, np.arange(401) * 2.0)
    balance = system.prepare().system_.interactions[0]
    assert np.isfinite(temperatures).all()
    assert temperatures.min() > 100
    cold = (balance.c1 * controls[-1] * balance.ice_coalbedo) ** 0.25
    assert temperatures[-1] == pytest.approx(cold, abs=5.0)


@pytest.mark.parametrize(
    ('params', 'floor'),
    [({'tipping': 'bifurcation'}, 0.05), ({'tipping': 'rate'}, 0.4), ({'tipping': 'rate', 'ice_coalbedo': 0.3}, 0.3)],
    ids=['bifurcation', 'rate', 'given'],
)
def test_sutera_fraedrich_tipping_passes_the_ice_coalbedo_to_its_balance(params, floor):
    """Test that the floor of the coalbedo is the value of the type of tipping unless one is given."""
    system = SuteraFraedrichTippingSystem(**params).prepare()
    assert system.system_.interactions[0].ice_coalbedo == floor


def test_sutera_fraedrich_rate_tipping_starts_at_the_warm_equilibrium():
    """Test that the floor leaves the warm start of rate-induced tipping at 291.6 K."""
    system = SuteraFraedrichTippingSystem(tipping='rate').prepare()
    assert round(system.system_.elements[0].values['T'], 1) == 291.6


def test_ramped_stochastic_fold_tips_late_for_fast_ramps():
    """Test that the state tips after the control passes the static fold, later for faster ramps."""
    fold = 2 / (3 * np.sqrt(3))
    solver = RampedStochasticFoldSystem().prepare().system_.solver
    controls = []
    for rate in (0.004, 0.02, 0.1):
        x = _run_default(RampedStochasticFoldSystem(rate=rate), until=2.0 / rate, dt=0.1, solver=solver).get_values(
            'system.x',
        )
        controls.append(-1 + rate * 0.1 * np.argmax(x > 0))
    assert fold < controls[0] < controls[1] < controls[2]


@pytest.mark.parametrize(('coupling', 'tips'), [(0.4, True), (0.2, False)])
def test_fold_follower_tips_only_when_the_tipped_leader_pushes_it_past_its_fold(coupling, tips):
    """Test that the follower tips when `coupling x` of the tipped leader exceeds `2 / (3 √3)`, a domino cascade."""
    trajectory = _final(LeadingFollowingCascadeSystem(coupling=coupling))
    leader, follower = (np.ravel(trajectory.get_values(name)) for name in ('leader.x', 'follower.y'))
    assert leader[0] < -1
    assert leader[-1] > 1
    assert (coupling * 1.32 > 2 / (3 * math.sqrt(3))) == tips
    assert (follower[-1] > 0) == tips


def test_hopf_follower_oscillates_after_the_leader_tips():
    """Test that the tipped leader carries a Hopf follower onto a cycle of radius `sqrt(coupling x)`."""
    trajectory = _final(LeadingFollowingCascadeSystem(follower='hopf'))
    leader, y, z = (np.ravel(trajectory.get_values(name)) for name in ('leader.x', 'follower.y', 'follower.z'))
    radius = np.hypot(y, z)
    times = np.asarray(trajectory.times)
    assert radius[times < 50].max() < 0.15
    assert radius[-50:].mean() == pytest.approx(math.sqrt(0.4 * leader[-50:].mean()), abs=0.03)


def test_ramped_stochastic_fold_with_equal_controls_keeps_a_constant_control():
    """Test that a ramp from `phi0` to the same `phi1` holds the state on the lower branch at `phi0`."""
    system = RampedStochasticFoldSystem(phi0=0.2, phi1=0.2, sigma=0.0)
    x = np.ravel(system.prepare().simulate(horizon=_horizon(50, 0.5)).get_values('system.x'))
    roots = np.roots([-1.0, 0.0, 1.0, 0.2])
    lower = min(root.real for root in roots if abs(root.imag) < 1e-9)
    np.testing.assert_allclose(x, lower, rtol=0, atol=1e-6)


def test_leading_following_cascade_with_equal_controls_prepares():
    """Test that a cascade whose leader has equal initial and final controls prepares."""
    system = LeadingFollowingCascadeSystem(phi0=0.2, phi1=0.2).prepare()
    assert system.system_.interactions[0].phi1 == 0.2


def test_ramped_stochastic_fold_refuses_a_zero_rate():
    """Test that a rate of the ramp that is not positive is refused with the name of the rate."""
    with pytest.raises(ValidationError, match='rate'):
        RampedStochasticFoldSystem(rate=0).prepare()


def test_unknown_follower_is_refused():
    """Test that a follower other than a fold or a Hopf normal form is refused."""
    with pytest.raises(ValidationError, match='The follower of'):
        LeadingFollowingCascadeSystem(follower='saddle').prepare()
