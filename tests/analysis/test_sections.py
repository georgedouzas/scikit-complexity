"""Test the section analysis: Poincaré sections and stroboscopic samples."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import cos

from skcomplex.analysis import section
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.errors import AnalysisError, TagError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role

from ..conftest import _logistic_growth, _logistic_map
from .conftest import _harmonic_oscillator


def _duffing_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the forced Duffing equation `x'' = -delta x' - alpha x - beta x^3 + gamma cos(omega t)`."""
    x = s.get_value('duffing.x')
    acceleration = (
        -s.get_value('delta') * x.diff(s.get_value('time'))
        - s.get_value('alpha') * x
        - s.get_value('beta') * x**3
        + s.get_value('gamma') * cos(s.get_value('omega') * s.get_value('time'))
    )
    return [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=acceleration)]


def _duffing(gamma: float = 0.5) -> System:
    """Return the forced Duffing oscillator `duffing` from `x = 1` at rest, forced at the amplitude `gamma`."""
    settings = {'delta': 0.3, 'alpha': -1.0, 'beta': 1.0, 'gamma': gamma, 'omega': 1.2}
    equations = Interaction('equations', roles={'target': 'duffing'}, constants=settings, laws=_duffing_laws)
    return System(components=[Element('duffing', values={'x': 1.0, "x'": 0.0}), equations])


def _section(kind, source, variables=None, **settings):
    """Return the section of a source for one kind, with the settings of the kind."""
    return section(source, kind=kind, kind_params=settings, variables=variables)


@pytest.mark.slow
def test_forced_duffing_stroboscopic_section_is_fractal():
    """Test that the chaotic forced Duffing section has thousands of distinct points, not a periodic orbit."""
    section = _section('stroboscopic', _duffing(), period=2 * math.pi / 1.2, n_points=2000)
    points = np.round(np.column_stack([section.values['duffing.x'], section.values["duffing.x'"]]), 4)
    assert len(section.times) == 2000
    assert len(np.unique(points, axis=0)) > 1900


@pytest.mark.slow
def test_periodic_duffing_section_is_finite():
    """Test that a weakly forced Duffing oscillator settles on a periodic orbit with a single section point."""
    section = _section(
        'stroboscopic',
        _duffing(gamma=0.1),
        period=2 * math.pi / 1.2,
        n_points=50,
        n_transient=200,
    )
    points = np.column_stack([section.values['duffing.x'], section.values["duffing.x'"]])
    assert np.ptp(points, axis=0) == pytest.approx([0.0, 0.0], abs=1e-4)


def test_harmonic_oscillator_section_crosses_upward():
    """Test that upward crossings of x = 0 by the harmonic oscillator come once per period with the full speed."""
    section = _section(
        'poincare',
        _harmonic_oscillator(),
        state='mass.x',
        direction=1,
        until=20.0,
    )
    assert np.diff(section.times) == pytest.approx(2 * math.pi, abs=1e-5)
    assert section.values["mass.x'"] == pytest.approx(np.ones(len(section.times)), abs=1e-5)
    both = _section('poincare', _harmonic_oscillator(), state='mass.x', direction=0, until=20.0)
    assert len(both.times) == 2 * len(section.times)


def test_section_discards_transient():
    """Test that crossings before the transient are discarded."""
    section = _section(
        'poincare',
        _harmonic_oscillator(),
        state='mass.x',
        until=20.0,
        transient=10.0,
    )
    assert section.times.min() >= 10.0


def test_section_reads_the_named_variables():
    """Test that a section reads the values of the named states only."""
    section = _section(
        'poincare',
        _harmonic_oscillator(),
        variables=["mass.x'"],
        state='mass.x',
        until=20.0,
    )
    assert list(section.values) == ["mass.x'"]


def test_section_rejects_maps_and_unknown_states():
    """Test that maps and names that are not scalar states are rejected."""
    with pytest.raises(TagError, match='does not fit the time discrete'):
        _section('stroboscopic', _logistic_map(), period=1.0)
    with pytest.raises(AnalysisError, match='not a scalar state'):
        _section('poincare', _logistic_growth(), state='population.r')


def test_section_needs_its_settings():
    """Test that a stroboscopic section without a period, and a setting another kind reads, are rejected."""
    with pytest.raises(AnalysisError, match='needs period'):
        section(_harmonic_oscillator(), kind='stroboscopic')
    with pytest.raises(AnalysisError, match="does not read 'period'"):
        section(_harmonic_oscillator(), kind_params={'state': 'mass.x', 'period': 3.0})


class _Spring(Interaction):
    """Interaction of a unit spring, `x'' = -x`."""

    def __init__(self, label: str, *, target: Role = 'mass') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=-x)]


def test_section_reads_derivatives_by_their_names_with_a_prime():
    """Test that a section of a spring crosses `x' = 0` where the position is at its largest, read as `mass.x'`."""
    spring = System(components=[Element('mass', values={'x': 1.0}), _Spring('spring')])
    points = section(
        spring,
        kind_params={'state': "mass.x'", 'value': 0.0, 'until': 20.0},
        variables=['mass.x', "mass.x'"],
    )
    assert np.abs(points.values['mass.x']) == pytest.approx(np.ones(len(points.times)), abs=1e-4)
    assert points.values["mass.x'"] == pytest.approx(np.zeros(len(points.times)), abs=1e-6)
