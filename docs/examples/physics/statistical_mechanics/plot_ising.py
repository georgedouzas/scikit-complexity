"""
# Ising

Quenched from random spins to a temperature below the critical one `T_c = 2 / ln(1 + sqrt 2) = 2.27 J`, the
two-dimensional Ising system coarsens: domains of up and down spins grow and their walls straighten until one
orientation wins. On the nodes of a graph it orders below a critical temperature set by the degrees. The view shows
the spins of a 256 x 256 torus 100 sweeps after the quench, purple down and yellow up.
"""

# %%
# The example builds `IsingSystem` at `T = 2.0 J`, below `T_c`. One unit of time is one sweep of
# checkerboard Metropolis updates. The observer saves every frame with the default blueprint, whose primary view is
# the image of the spins.

import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph

from shared.checks import check_system, expect_error
from shared.physics.spins import ThermalSamplingInteraction
from shared.physics.statistical_mechanics_spins import IsingSamplingInteraction, IsingSystem
from skcomplex.core.analysis import distribution, information
from skcomplex.core.analysis.types import DataSource
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.problems import Frame
from skcomplex.core.engine.solvers import MetropolisSolver
from skcomplex.core.engine.viz import ImageVisual, RerunObserver
from skcomplex.core.errors import AnalysisError, ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import System
from skcomplex.core.types import Array


@dataclass(frozen=True)
class SusceptibilityResult:
    """Susceptibility of every series of samples of an order parameter.

    There is one series per control value.

    Args:
        labels:
            The label of every series.

        mean:
            The mean absolute order parameter of every series.

        variance:
            The variance of the absolute order parameter of every series.

        skewness:
            The skewness of the absolute order parameter of every series.

        kurtosis:
            The excess kurtosis of the absolute order parameter of every series.

        susceptibility:
            The susceptibility of every series.

        peak:
            The control parameter value of the largest susceptibility, refined by a parabola through its neighbours, or
            `None` without control parameter values.
    """

    labels: list[str]
    mean: Array
    variance: Array
    skewness: Array
    kurtosis: Array
    susceptibility: Array
    peak: float | None


def susceptibility(
    source: DataSource,
    *,
    variables: Sequence[str] | None = None,
    group: str | None = None,
    size: float = 1.0,
    temperatures: Sequence[float] | None = None,
    parameters: Sequence[float] | None = None,
) -> SusceptibilityResult:
    """Return the susceptibility `N (<m²> - <|m|>²)` of every series of samples.

    The samples are those of an order parameter.

    It is the distribution of kind `'moments'` of the absolute samples, whose variance it scales by the system size `N`
    and divides by the temperature when `temperatures` are given. Over a sweep of a control parameter, one series per
    control value, the susceptibility peaks near the transition, and the peak is refined by a parabola through its
    neighbours.

    Args:
        source:
            The trajectory, or an array with one column per series of samples.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series.

        group:
            The path of the agent or particle group whose speeds are read, or `None` for the series of a trajectory.

        size:
            The system size `N` that scales the variance.

        temperatures:
            The temperature of every series that divides the susceptibility, or `None` to leave it undivided.

        parameters:
            The control parameter value of every series, or `None` without a peak.

    Returns:
        result:
            The moments of the absolute samples, the susceptibility, and its peak.

    Raises:
        AnalysisError:
            The system size is not positive.
    """
    if size <= 0:
        error_msg = f'susceptibility has size={size!r}. Use a positive size.'
        raise AnalysisError(error_msg)
    moments = distribution(source, kind='moments', kind_params={'absolute': True}, variables=variables, group=group)
    if moments.mean is None or moments.variance is None or moments.skewness is None or moments.kurtosis is None:
        error_msg = 'The distribution of kind moments returned no moments.'
        raise AnalysisError(error_msg)
    values = size * moments.variance
    if temperatures is not None:
        values = values / np.asarray(temperatures, dtype=float)
    peak = None if parameters is None else _refined_peak(np.asarray(parameters, dtype=float), values)
    return SusceptibilityResult(
        moments.labels,
        moments.mean,
        moments.variance,
        moments.skewness,
        moments.kurtosis,
        values,
        peak,
    )


def _refined_peak(grid: Array, values: Array) -> float:
    """Return the abscissa of the vertex of the parabola through the largest value.

    The parabola also runs through the neighbours of the largest value.
    """
    index = int(np.argmax(values))
    if index in (0, values.size - 1):
        return float(grid[index])
    coefficients = np.polyfit(grid[index - 1 : index + 2], values[index - 1 : index + 2], 2)
    if coefficients[0] >= 0:
        return float(grid[index])
    return float(-coefficients[1] / (2 * coefficients[0]))


SYSTEM = 'ising'

system = IsingSystem(shape=256, temperature=2.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=100)

# %%
# Spontaneous magnetization against Onsager's solution
# ----------------------------------------------------
# Onsager and Yang solved the square lattice exactly: the spontaneous magnetization is
# `m(T) = (1 - sinh(2 J / T)^-4)^(1/8)` below `T_c` and zero above it. Started from all spins up, a 48 x 48 lattice
# should keep its mean absolute magnetization on this curve below `T_c`, round off near `T_c` where the correlation
# length reaches the size of the lattice, and fall towards zero above it.

temperatures = np.linspace(1.5, 3.5, 17)
measured = []
for temperature in temperatures:
    system_t = IsingSystem(shape=48, temperature=temperature, initial='up', random_state=1)
    run = system_t.prepare().simulate(horizon=1500)
    measured.append(np.abs(run.get_values('spins.spin')[300:].mean(axis=1)).mean())
grid = np.linspace(1.5, 2 / np.log(1 + np.sqrt(2)), 300)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(temperatures, measured, 'o', label='simulation, 48 x 48')
ax.plot(grid, np.clip(1 - np.sinh(2 / grid) ** -4, 0, None) ** 0.125, color='black', label='Onsager, infinite lattice')
ax.axvline(2 / np.log(1 + np.sqrt(2)), color='gray', linestyle='--', label='T_c')
ax.set_xlabel('temperature T / J')
ax.set_ylabel('mean |m|')
ax.set_title('Spontaneous magnetization of the square-lattice Ising system')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Redundancy peaks at the critical point
# --------------------------------------
# The O-information of a block of spins, the kind `'o-information'` of `information`, is the total
# correlation minus the dual total correlation: positive when the spins share the same information, redundancy, and
# negative when information lies only in their joint state, synergy. Ising spins should be redundant at every
# temperature, and their redundancy should peak at `T_c`, where correlations span the lattice (Scagliarini et al. 2022).
# Every 2 x 2 block of a 48 x 48 lattice, sampled every 10 sweeps after a burn-in of 300, is one sample of four binary
# variables.

redundancies = []
for temperature in temperatures:
    system_t = IsingSystem(shape=48, temperature=temperature, initial='up', random_state=1)
    run = system_t.prepare().simulate(horizon=600)
    frames = np.asarray(run.get_values('spins.spin')[300::10]).reshape(-1, 48, 48)
    blocks = frames.reshape(-1, 24, 2, 24, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 4)
    redundancies.append(information((blocks > 0).astype(int), kind='o-information').information)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(temperatures, redundancies, 'o-')
ax.axvline(2 / np.log(1 + np.sqrt(2)), color='gray', linestyle='--', label='T_c')
ax.set_xlabel('temperature T / J')
ax.set_ylabel('O-information of a 2 x 2 block (bits)')
ax.set_title('Redundancy of neighbouring spins')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Magnetization against temperature on a random regular graph
# ------------------------------------------------------------
# The option `graph` puts the spins on the nodes of a NetworkX graph and sweeps them over the classes of a proper
# coloring. A random 4-regular graph is locally a tree, so the Bethe approximation is exact for it, and its critical
# temperature is `T_c = 2 J / ln(k / (k - 2)) = 2 J / ln 2 = 2.89 J` for degree `k = 4`. The mean absolute
# magnetization of a graph of 1000 nodes after a warm-up should stay near one below `T_c` and fall towards zero above
# it.

graph = nx.random_regular_graph(4, 1000, seed=0)
graph_temperatures = [1.0, 2.0, 2.6, 2.9, 3.2, 4.5, 6.0]
graph_measured = []
for temperature in graph_temperatures:
    run = (
        IsingSystem(graph=graph, temperature=temperature, initial='up', random_state=0).prepare().simulate(horizon=300)
    )
    graph_measured.append(np.abs(run.get_values('spins.spin')[100:].mean(axis=1)).mean())
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(graph_temperatures, graph_measured, 'o-', label='simulation')
ax.axvline(2 / np.log(2), color='black', linestyle='--', label='Bethe T_c = 2 / ln 2')
ax.set_xlabel('temperature T / J')
ax.set_ylabel('mean |m|')
ax.set_title('The random 4-regular graph orders below T_c')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Its spins order cold and disorder hot, a field aligns them,
# the ensemble magnetisation drops below one half between 2.2 and 2.4, the energy matches the lattice or the graph,
# the lattice is logged as images, and invalid settings are rejected. The thermal sampling the lattice uses follows a
# schedule of its temperature and never raises the energy near zero temperature, and the susceptibility scales the
# variance of the absolute samples and peaks at the transitions of the Ising lattice and of Kuramoto oscillators.

CRITICAL_TEMPERATURE = 2 / np.log(1 + np.sqrt(2))
COLD = 1e-9
SITES = {'spin': 1.0, 'color': 0.0, 'theta': 0.0}
ISING_TEMPERATURES = (2.15, 2.20, 2.25, 2.30, 2.35, 2.40, 2.45)


def _run_sites(interaction, state, values, solver=None):
    """Return the values of a state of a 12 by 12 lattice of sites after 100 sweeps, flipping it by default."""
    sites = Element('sites', values={**SITES, **values}, space=LatticeSpace((12, 12)))
    solver = solver or MetropolisSolver(moves={f'sites.{state}': 'flip'})
    lattice = System(elements=[sites], interactions=[interaction], solver=solver, random_state=0).prepare()
    return np.asarray(lattice.simulate(horizon=100).get_values(f'sites.{state}'))


def _magnetization(trajectory):
    """Return the mean absolute magnetisation of the recorded frames."""
    return float(np.abs(trajectory.get_values('spins.spin').mean(axis=1)).mean())


def _ensemble_magnetizations(factory, temperatures, horizon):
    """Return the mean magnetisation over four replicates at every temperature."""
    result = sweep(
        factory,
        {'temperature': temperatures},
        replicates=4,
        scoring={'magnetization': _magnetization},
        random_state=0,
        horizon=horizon,
    )
    frame = pd.DataFrame({'temperature': result['param_temperature'], 'magnetization': result['score_magnetization']})
    return frame.groupby('temperature')['magnetization'].mean().to_dict()


class _Images:
    """Recording stand-in that keeps the images logged to it."""

    def __init__(self):
        self.images = []

    def log(self, path, archetype):
        """Keep a logged image with its path."""
        self.images.append((path, archetype))


def _local_energy(namespace):
    """Return the local energy of a spin with its neighbours."""
    return -namespace.target.s * neighbors(namespace.target.other.s)


def _total_energy(spins):
    """Return the Ising energy of a periodic lattice."""
    rolled = (spins * np.roll(spins, 1, axis=-1)).sum(axis=(-1, -2))
    return -rolled - (spins * np.roll(spins, 1, axis=-2)).sum(axis=(-1, -2))


def _spins_at(energy, rule='metropolis'):
    """Return the lattice frames of random spins whose energy is sampled at a temperature near 0."""
    values = {'s': np.random.default_rng(0).choice([-1.0, 1.0], size=(16, 16))}
    spins = Element('spins', values=values, space=LatticeSpace((16, 16)))
    sampling = ThermalSamplingInteraction('ising', target='spins', state='s', energy=energy, temperature=COLD)
    solver = MetropolisSolver(moves={'spins.s': 'flip'}, rule=rule, values={'spins.s': (-1.0, 1.0)})
    lattice = System(elements=[spins], interactions=[sampling], solver=solver, random_state=0).prepare()
    return lattice.simulate(horizon=60).get_lattice('spins.s')


def _swendsen_wang_sweep(spins, beta, rng):
    """Return the spins after one Swendsen-Wang update of a periodic square lattice."""
    side = spins.shape[0]
    probability = 1 - np.exp(-2 * beta)
    index = np.arange(side * side).reshape(side, side)
    rows, columns = [], []
    for axis in (0, 1):
        bonded = (spins == np.roll(spins, -1, axis=axis)) & (rng.random(spins.shape) < probability)
        rows.append(index[bonded])
        columns.append(np.roll(index, -1, axis=axis)[bonded])
    first, second = np.concatenate(rows), np.concatenate(columns)
    graph = sparse.csr_array((np.ones(first.size), (first, second)), shape=(side * side, side * side))
    count, labels = csgraph.connected_components(graph, directed=False)
    flips = rng.random(count) < 0.5
    return np.where(flips[labels].reshape(side, side), -spins, spins)


def _magnetizations(side, temperature, rng):
    """Return the magnetization per spin after every measured Swendsen-Wang sweep in equilibrium."""
    spins = rng.choice([-1, 1], (side, side))
    samples = []
    for step in range(500):
        spins = _swendsen_wang_sweep(spins, 1 / temperature, rng)
        if step >= 100:
            samples.append(spins.mean())
    return np.asarray(samples)


def _kuramoto_order(rng, coupling, oscillators):
    """Return the order parameter of Kuramoto oscillators with Lorentzian frequencies of width 1 after relaxation."""
    frequencies = np.tan(np.pi * (rng.random(oscillators) - 0.5))
    phases = rng.uniform(-np.pi, np.pi, oscillators)
    orders = []
    for step in range(3000):
        order = np.mean(np.exp(1j * phases))
        phases = phases + 0.05 * (frequencies + coupling * np.abs(order) * np.sin(np.angle(order) - phases))
        if step >= 1000:
            orders.append(np.abs(order))
    return np.asarray(orders)


check_system(IsingSystem(shape=256, temperature=2.0, random_state=0))

# The sampling of the Ising spins.
up = np.ones((12, 12))
cold = _run_sites(IsingSamplingInteraction('ising', target='sites', temperature=1.0), 'spin', {'spin': up})
hot = _run_sites(IsingSamplingInteraction('ising', target='sites', temperature=10.0), 'spin', {'spin': up})
assert cold[-1].mean() > 0.9
assert abs(hot[-20:].mean()) < 0.3
field = IsingSamplingInteraction('ising', target='sites', h=5.0, temperature=2.0)
assert _run_sites(field, 'spin', {'spin': -np.ones((12, 12))})[-1].mean() > 0.9

# The transition, on the lattice and on a graph.
means = _ensemble_magnetizations(
    lambda temperature: IsingSystem(shape=64, temperature=temperature, initial='up'),
    [1.5, 2.0, 2.2, 2.4, 3.0, 3.5],
    np.arange(21) * 50.0,
)
assert means[2.2] > 0.5 > means[2.4]
assert means[1.5] > 0.95
assert means[3.5] < 0.1
assert 2.2 < CRITICAL_TEMPERATURE < 2.4
graph = nx.random_regular_graph(4, 1000, seed=0)
means = _ensemble_magnetizations(
    lambda temperature: IsingSystem(graph=graph, temperature=temperature, initial='up'),
    [1.0, 6.0],
    np.arange(21) * 20.0,
)
assert means[1.0] > 0.9
assert means[6.0] < 0.1

# The images and the recording of the lattice.
recording = _Images()
run = IsingSystem(shape=8, initial='up', random_state=0).prepare().simulate(horizon=np.arange(2.0))
frame = Frame(0, 0.0, run.states[-1], run.parameters[-1], run.problem)
image = ImageVisual(low=-1, high=1, path=run.problem.elements[0].path, recording=recording)
image.prepare(run.problem).apply(frame)
((path, logged),) = recording.images
assert path == 'spins/spin'
assert type(logged).__name__ == 'Image'


def _check_recording():
    """Check that a lattice system streams to a recording with one image per frame."""
    with tempfile.TemporaryDirectory() as folder:
        recorder = RerunObserver('ising', save_path=Path(folder) / 'ising.rrd')
        IsingSystem(shape=16, random_state=0).prepare().simulate(observers=[recorder], horizon=5)
        assert recorder.logged_frames_ == 6
        assert (Path(folder) / 'ising.rrd').stat().st_size > 0


_check_recording()

# Odd lattices and the checkerboard.
assert IsingSystem(shape=9, temperature=2.0, random_state=0).prepare().simulate(horizon=2).get_values(
    'spins.spin',
).shape == (
    3,
    81,
)
checkerboard = MetropolisSolver(moves={'spins.spin': 'flip'}, schedule='checkerboard')
with expect_error(ValidationError, r"solver=MetropolisSolver\(moves=\.\.\., schedule='random-sequential'\)"):
    IsingSystem(shape=9, solver=checkerboard).prepare()

# The energy.
energy = IsingSystem(shape=8, J=1.0, h=0.3, initial='up', temperature=0.1, random_state=0).prepare()
energy = energy.simulate(horizon=2).get_values('energy')
assert energy.shape == (3,)
assert math.isclose(energy[0], -2 * 64 - 0.3 * 64, rel_tol=1e-6)
run = IsingSystem(shape=8, h=0.0, random_state=0).prepare().simulate(horizon=0)
spins = run.get_values('spins.spin')[0]
flipped = IsingSystem(shape=8, h=0.0, random_state=0).prepare({'spins.spin': -spins}).simulate(horizon=0)
assert math.isclose(flipped.get_values('energy')[0], run.get_values('energy')[0], rel_tol=1e-6)
run = IsingSystem(shape=6, J=0.5, h=0.2, random_state=0).prepare().simulate(horizon=0)
spins = run.get_values('spins.spin')[0].reshape(6, 6)
bonds = (spins * np.roll(spins, 1, axis=0)).sum() + (spins * np.roll(spins, 1, axis=1)).sum()
assert math.isclose(run.get_values('energy')[0], -0.5 * bonds - 0.2 * spins.sum(), rel_tol=1e-6)
petersen = nx.petersen_graph()
run = IsingSystem(graph=petersen, J=0.5, h=0.2, random_state=0).prepare().simulate(horizon=0)
spins = run.get_values('spins.spin')[0]
bonds = sum(spins[first] * spins[second] for first, second in petersen.edges)
assert math.isclose(run.get_values('energy')[0], -0.5 * bonds - 0.2 * spins.sum(), rel_tol=1e-6)
for settings, name in [
    ({'shape': 0}, 'shape'),
    ({'initial': 'down'}, 'initial'),
    ({'sampler': 'gibbs'}, 'sampler'),
    ({'graph': 3}, 'graph'),
]:
    with expect_error(ValidationError, f"The {name} of IsingSystem 'system'"):
        IsingSystem(**settings).prepare()

# Thermal sampling, the Boltzmann weight of an energy at a temperature.
sampling = ThermalSamplingInteraction('sampling', target='spins', state='s', energy=_local_energy, temperature=0.5)
lattice = System(
    elements=[Element('spins', values={'s': np.ones(256)}, space=LatticeSpace((16, 16)))],
    interactions=[sampling],
    solver=MetropolisSolver(moves={'spins.s': 'flip'}),
)
schedule = {'sampling.temperature': (np.array([0.0, 30.0]), np.array([0.5, 20.0]))}
states = lattice.set_params(random_state=0).prepare().simulate(60, data=schedule).states
assert abs(states[29].mean()) > 0.9
assert abs(states[-1].mean()) < 0.3
for rule in ('metropolis', 'glauber', 'heat-bath'):
    energies = _total_energy(_spins_at(_local_energy, rule))
    assert np.all(np.diff(energies) <= 0)
    assert energies[-1] < energies[0]
frames = _spins_at(lambda n: 0 * n.target.s)
assert np.array_equal(frames[1], -frames[0])

# The susceptibility.
samples = np.random.default_rng(0).standard_normal((500, 5)) * 0.3 + 0.2
temperatures = np.linspace(1.0, 2.0, 5)
result = susceptibility(samples, size=64, temperatures=temperatures)
general = distribution(samples, kind='moments', kind_params={'absolute': True})
for name in ('mean', 'variance', 'skewness', 'kurtosis'):
    np.testing.assert_array_equal(getattr(result, name), getattr(general, name))
np.testing.assert_allclose(result.susceptibility, 64 * general.variance / temperatures, rtol=1e-15)
assert result.peak is None
with expect_error(Exception, 'positive size'):
    susceptibility(samples, size=0)
rng = np.random.default_rng(0)
samples = np.column_stack([_magnetizations(64, temperature, rng) for temperature in ISING_TEMPERATURES])
ising = susceptibility(samples, size=64**2, temperatures=ISING_TEMPERATURES, parameters=ISING_TEMPERATURES)
assert math.isclose(ising.peak, CRITICAL_TEMPERATURE, rel_tol=0.03)
couplings = np.linspace(1.0, 3.0, 11)
rng = np.random.default_rng(4)
orders = np.column_stack([_kuramoto_order(rng, coupling, 2000) for coupling in couplings])
kuramoto = susceptibility(orders, size=2000, parameters=couplings)
assert math.isclose(kuramoto.peak, 2, rel_tol=0.1)
assert np.all(np.diff(kuramoto.mean[couplings >= 2.2]) > 0)
