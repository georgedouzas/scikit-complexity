"""Test domain sizes, domain growth, pattern wavelengths, and interface densities."""

import math
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR

from skcomplex.analysis import DomainsResult, domains
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import RungeKuttaSolver, SplitSolver
from skcomplex.errors import AnalysisError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import check_random_state

from ..conftest import _horizon, _ising

SWIFT_HOHENBERG_SOLVER = SplitSolver(method='etdrk4', dt=0.5)
BRUSSELATOR_SOLVER = RungeKuttaSolver(dt=0.01)


def _swift_hohenberg_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the gradient flow `u_t = r u - (1 + laplacian)^2 u - u^3` of the Swift-Hohenberg free energy."""
    u = s.get_value('cells.u')
    return [DynamicLaw(target=u, rate=-(u**3) + s.get_value('r') * u - u - 2 * laplacian(u) - laplacian(laplacian(u)))]


def _swift_hohenberg(random_state: int) -> System:
    """Return the field `cells` of the Swift-Hohenberg equation at `r = 0.3` from small noise, on 64 x 64 sites."""
    shape = (64, 64)
    u = 0.01 * check_random_state(random_state).uniform(-1.0, 1.0, size=shape)
    space = LatticeSpace(shape, spacing=16 * math.pi / shape[0], discretization='spectral')
    energy = Interaction('energy', constants={'r': 0.3}, laws=_swift_hohenberg_laws)
    return System(
        components=[Element('cells', states={'u': u.ravel()}, space=space), energy],
        random_state=random_state,
        solver=SWIFT_HOHENBERG_SOLVER,
    )


def _feed_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the feed `A -> U` at the supply `k`."""
    return [DynamicLaw(target=s.get_value('cells.u'), rate=1 * SR(s.get_value('k')))]


def _conversion_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the conversion `B + U -> V + D` at the supply `k`."""
    propensity = SR(s.get_value('k')) * s.get_value('cells.u')
    return [
        DynamicLaw(target=s.get_value('cells.u'), rate=-1 * propensity),
        DynamicLaw(target=s.get_value('cells.v'), rate=1 * propensity),
    ]


def _brusselator_autocatalysis_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the cubic autocatalysis `2U + V -> 3U`."""
    propensity = SR(s.get_value('k')) * s.get_value('cells.v') * s.get_value('cells.u') ** 2
    return [
        DynamicLaw(target=s.get_value('cells.v'), rate=-1 * propensity),
        DynamicLaw(target=s.get_value('cells.u'), rate=1 * propensity),
    ]


def _brusselator_decay_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the decay `U -> E`."""
    return [DynamicLaw(target=s.get_value('cells.u'), rate=-1 * (SR(s.get_value('k')) * s.get_value('cells.u')))]


def _brusselator_diffusion_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the diffusion of `u` and `v` at the diffusivities `Du` and `Dv`."""
    u, v = s.get_value('cells.u'), s.get_value('cells.v')
    return [
        DynamicLaw(target=s.get_value('cells.u', order=1), rate=s.get_value('Du') * laplacian(u)),
        DynamicLaw(target=s.get_value('cells.v', order=1), rate=s.get_value('Dv') * laplacian(v)),
    ]


def _brusselator(b: float, random_state: int) -> System:
    """Return the Brusselator field `cells` at the supplies `a = 1` and `b` on 64 x 64 sites, near its steady state."""
    shape = (64, 64)
    u = 1.0 + 0.01 * check_random_state(random_state).uniform(-1.0, 1.0, size=shape)
    cells = Element('cells', states={'u': u, 'v': b + np.zeros(shape)}, space=LatticeSpace(shape))
    return System(
        components=[
            cells,
            Interaction('feed', constants={'k': 1.0}, laws=_feed_laws),
            Interaction('conversion', constants={'k': b}, laws=_conversion_laws),
            Interaction('autocatalysis', constants={'k': 1.0}, laws=_brusselator_autocatalysis_laws),
            Interaction('decay', constants={'k': 1.0}, laws=_brusselator_decay_laws),
            Interaction('diffusion', constants={'Du': 1.0, 'Dv': 8.0}, laws=_brusselator_diffusion_laws),
        ],
        random_state=random_state,
        solver=BRUSSELATOR_SOLVER,
    )


def _domains(kind: str, source: object, times: object = None, **settings: object) -> DomainsResult:
    """Return the domain analysis of a source for one kind, run."""
    return domains(source, kind=kind, kind_params=settings, times=times)


def _cahn_hilliard(rng: np.random.Generator, side: int, steps: int, every: int) -> tuple[list[float], list[np.ndarray]]:
    """Return frames of `u_t = lap(u^3 - u - lap u)` from a symmetric mixture by a stabilized spectral scheme."""
    dt = 0.5
    u = 0.01 * rng.standard_normal((side, side))
    wavenumbers = 2 * np.pi * np.fft.fftfreq(side)
    squared = wavenumbers[:, None] ** 2 + wavenumbers[None, :] ** 2
    times, frames = [], []
    for step in range(1, steps + 1):
        nonlinear = np.fft.fft2(u**3 - u)
        spectrum = (np.fft.fft2(u) * (1 + 2 * dt * squared) - dt * squared * nonlinear) / (
            1 + dt * (squared**2 + 2 * squared)
        )
        u = np.fft.ifft2(spectrum).real
        if step % every == 0:
            times.append(step * dt)
            frames.append(u.copy())
    return times, frames


def _glauber_quench(rng: np.random.Generator, side: int, sweeps: int, every: int) -> tuple[list[int], list[np.ndarray]]:
    """Return frames of a periodic Ising lattice quenched from random spins to temperature 1 by heat-bath sweeps."""
    spins = rng.choice([-1.0, 1.0], (side, side))
    rows, columns = np.indices((side, side))
    masks = [(rows + columns) % 2 == parity for parity in (0, 1)]
    times, frames = [], []
    for sweep in range(1, sweeps + 1):
        for mask in masks:
            field = sum(np.roll(spins, shift, axis) for shift in (1, -1) for axis in (0, 1))
            up = rng.random(spins.shape) < 1 / (1 + np.exp(-2 * field))
            spins = np.where(mask, np.where(up, 1.0, -1.0), spins)
        if sweep % every == 0:
            times.append(sweep)
            frames.append(spins.copy())
    return times, frames


@pytest.mark.slow
def test_domain_growth_two_coarsening_laws():
    """Test that a Glauber Ising quench grows as t^(1/2) within 0.1 and a Cahn-Hilliard mixture as t^(1/3)."""
    times, frames = _glauber_quench(np.random.default_rng(0), 256, 400, 10)
    ising = _domains('growth', frames, times=times, fit_range=(20, 400))
    assert ising.exponent == pytest.approx(0.5, abs=0.1)
    assert ising.size.shape == (len(frames),)
    times, frames = _cahn_hilliard(np.random.default_rng(1), 128, 4000, 200)
    mixture = _domains('growth', frames, times=times, fit_range=(200, 2000))
    assert mixture.exponent == pytest.approx(1 / 3, abs=0.05)
    with pytest.raises(AnalysisError, match='fewer than 2 frames'):
        _domains('growth', frames[:1], times=[0.0])


def test_domain_growth_of_an_ising_trajectory():
    """Test that a quenched Ising trajectory gives one domain size per frame that grows."""
    trajectory = _ising(shape=64, temperature=1.0, random_state=0).prepare().simulate(horizon=np.arange(101.0))
    growth = _domains('growth', trajectory, fit_range=(10, 100))
    assert growth.size.shape == (len(trajectory.times),)
    assert growth.exponent > 0


@pytest.mark.slow
def test_pattern_wavelength_turing_patterns_on_two_domains():
    """Test that Swift-Hohenberg rolls have wavelength 2 pi and a Brusselator its critical Turing wavelength."""
    rolls = _swift_hohenberg(0).prepare().simulate(horizon=np.arange(41) * 5).get_lattice('cells.u')[-1]
    wavelength = _domains('wavelength', rolls, spacing=16 * math.pi / 64).wavelength[0]
    assert wavelength == pytest.approx(2 * math.pi, rel=0.05)
    brusselator = _brusselator(1.95, 0).prepare().simulate(horizon=_horizon(400, 10))
    spots = brusselator.get_lattice('cells.u')[-1]
    critical = 2 * math.pi / math.sqrt(1 / math.sqrt(1.0 * 8.0))
    assert _domains('wavelength', spots).wavelength[0] == pytest.approx(critical, rel=0.1)


def test_pattern_wavelength_and_orientation_of_stripes():
    """Test that stripes of period 8 give wavelength 8 and full orientation order."""
    stripes = np.cos(2 * np.pi * np.arange(64) / 8)[:, None] * np.ones(64)
    pattern = _domains('wavelength', stripes)
    assert pattern.wavelength.tolist() == [8.0]
    assert pattern.orientation[0] == pytest.approx(1.0)


def test_domain_size_of_stripes():
    """Test that stripes of period 16 give their domain size by both methods."""
    stripes = np.sign(np.cos(2 * np.pi * np.arange(128) / 16))[:, None] * np.ones((128, 128))
    assert _domains('size', stripes[:, 0], method='zero').size[0] == 4
    assert _domains('size', stripes).size[0] == pytest.approx(16, rel=0.5)
    with pytest.raises(AnalysisError, match='moment, zero'):
        domains(np.zeros(10), kind_params={'method': 'peak'})


def test_interface_density_on_grids_and_networks():
    """Test interface densities of a uniform and a random lattice and along network edges."""
    assert _domains('interface-density', np.ones((8, 8))).density[0] == 0
    random = np.random.default_rng(1).choice([-1, 1], (128, 128))
    assert _domains('interface-density', random).density[0] == pytest.approx(0.5, abs=0.01)
    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, {0: 0, 1: 0, 2: 1, 3: 1}, 'state')
    assert _domains('interface-density', graph).density[0] == pytest.approx(1 / 3)


def test_domain_analysis_checks_its_settings():
    """Test the errors of an unknown kind, an ignored setting, and a graph for a field kind."""
    with pytest.raises(AnalysisError, match='Use one of size'):
        domains(np.zeros(10), kind='texture')
    with pytest.raises(AnalysisError, match="does not read 'fit_range'"):
        domains(np.zeros(10), kind='size', kind_params={'fit_range': (1, 2)})
    with pytest.raises(AnalysisError, match='reads a field'):
        _domains('size', nx.path_graph(3))
