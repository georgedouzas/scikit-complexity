"""
# COMETS

A colony on a plate spreads because its biomass grows and diffuses. COMETS puts one metabolic network on every box of a
lattice and alternates two steps: each box solves its network and grows, and then biomass and glucose diffuse. This
example runs the colony expansion of Harcombe et al. (2014) on their lattice of 50 by 50 boxes of 0.02 cm, with their
diffusion coefficients, inoculum, and step of 0.1 h, for the first 14 h.
"""

# %%
# The example builds `CometsSystem`, which needs the extra `biology-metabolism`. The primary view is the image of the
# growth flux of every box, beside the images of the fields.

import inspect
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.metabolism import (
    BiomassElement,
    ExchangeInteraction,
    FluxBalanceInteraction,
    GrowthInteraction,
    SubstrateElement,
    load_network,
)
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import laplacian
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.problems import RunState
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

GROWTH = 'Biomass_Ecoli_core'


GLUCOSE_EXCHANGE = 'EX_glc__D_e'


STEP = 0.1


SECONDS_PER_HOUR = 3600.0


MMOL_PER_MOL = 1000.0


GLUCOSE_MOLAR_MASS = 180.16


COMETS_SOLVER = SplitSolver(dt=STEP)


class ColonyCellElement(Element):
    """Cell of a colony, whose values hold the fluxes of its network, drawn as an image of its growth flux."""

    _visual = ('image', {'states': [FluxBalanceInteraction.get_flux_name(GROWTH)]})


class CometsSystem(BaseSystem):
    """An expanding colony of the E. coli core system on a lattice.

    It needs the extra `biology-metabolism`.

    Run with `SplitSolver`, every step is a growth step and then a diffusion step, the two steps that COMETS
    alternates (Raman 2021, Section 11.1.3.4). The growth step solves the program of every site that holds biomass and
    applies the update rules of Harcombe et al. (2014). The diffusion step solves one implicit Euler system, where
    Harcombe et al. use an alternating direction implicit scheme. Biomass and glucose both diffuse, as in Harcombe et
    al., while the short description of Raman names metabolites only.

    The states are gDW per L and mM of the medium under a box. A site whose program has no solution has zero fluxes,
    which happens when its glucose cannot pay for the maintenance flux of the network.

    Harcombe et al. in what follows is the main text of Harcombe et al. (2014), and the source of each default is named
    under its argument. The time step of 0.1 h of the registered run is from its In silico experiments. The length of
    the registered run keeps it within the budget of the gallery and has no source.

    These choices have no source in that text. The periodic edges are those of `LatticeSpace`, since the text does not
    state the outer boundary. The volume under a box is the amount of glucose under it over the concentration of the
    medium, since the text defers the volume to its supplement, which was not read. The molar mass of glucose is 180.16
    g/mol.

    The network is the E. coli core system, where Harcombe et al. use iJO1366. The death rate of 1% per step, the
    largest colony height of 200 um, and the oxygen of 0.25 mmol/cm^2 of Harcombe et al. are left out, so the biomass of
    a box has no upper limit and oxygen is limited only by the network.

    Args:
        shape:
            The number of boxes along each side, by default from Harcombe et al., Colony expansion comparisons.

        box:
            The side of a box in cm, by default from Harcombe et al., Colony expansion comparisons.

        inoculum:
            The initial biomass of the central box in g, by default from Harcombe et al., Colony expansion comparisons.

        glucose:
            The glucose of the medium in g/L, by default from Harcombe et al., In silico experiments.

        plate_glucose:
            The glucose of the medium per area of the plate in mmol/cm^2, by default from Harcombe et al., In silico
            experiments.

        biomass_diffusion:
            The diffusion coefficient of the biomass in cm^2/s, by default the value for colonies from Harcombe et al.,
            Table 1.

        glucose_diffusion:
            The diffusion coefficient of the glucose in cm^2/s, by default from Harcombe et al., Table 1.

        vmax:
            The largest glucose uptake in mmol/g/h, by default from Harcombe et al., Table 1.

        km:
            The half-saturation concentration of glucose in mM, by default from Harcombe et al., Table 1.

        interval:
            The time in h over which the glucose of a site must last, by default the time step, the bound of Raman
            (2021, Section 9.6).

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        MissingExtraError:
            The extra is not installed.

    References:
        - Raman 2021
        - Harcombe et al. 2014
    """

    _topics = ('COMETS', 'dynamic flux balance', 'lattice', 'diffusion', 'linear program', 'metabolism')
    _extras = ('biology-metabolism',)

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (50, 50),
        box: float = 0.02,
        inoculum: float = 3e-07,
        glucose: float = 5.0,
        plate_glucose: float = 0.0088,
        biomass_diffusion: float = 3e-10,
        glucose_diffusion: float = 5e-06,
        vmax: float = 10.0,
        km: float = 0.01,
        interval: float = STEP,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = COMETS_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.box = box
        self.inoculum = inoculum
        self.glucose = glucose
        self.plate_glucose = plate_glucose
        self.biomass_diffusion = biomass_diffusion
        self.glucose_diffusion = glucose_diffusion
        self.vmax = vmax
        self.km = km
        self.interval = interval

    def _build_system(self) -> System:
        """Return the system of an expanding colony of the E. coli core system on a lattice."""
        source = load_network('textbook', 'cells', needed_by='comets')
        plain = {
            name: (coefficients, lower, upper, '') for name, (coefficients, lower, upper, _) in source.reactions.items()
        }
        network = source.set_params(
            reactions=plain,
            name='ColonyCell',
            infeasible='zero',
            biomass='biomass',
            threshold=0.0,
        )
        concentration = self.glucose / GLUCOSE_MOLAR_MASS * MMOL_PER_MOL
        volume = self.plate_glucose * self.box**2 / concentration
        initial = np.zeros(self.shape)
        initial[self.shape[0] // 2, self.shape[1] // 2] = self.inoculum / volume
        space = LatticeSpace(self.shape, spacing=self.box)
        return System(
            self.label,
            elements=[
                ColonyCellElement('cells', values=network.get_values(), space=space),
                BiomassElement('biomass', x=initial, space=space),
                SubstrateElement('glucose', c=np.full(self.shape, concentration), space=space),
            ],
            interactions=[
                network,
                ExchangeInteraction(
                    'uptake',
                    cell='cells',
                    biomass='biomass',
                    substrate='glucose',
                    reaction=GLUCOSE_EXCHANGE,
                    vmax=self.vmax,
                    km=self.km,
                    interval=self.interval,
                ),
                GrowthInteraction('growth', cell='cells', biomass='biomass', reaction=GROWTH),
                Interaction(
                    'biomass_spread',
                    roles={'target': 'biomass'},
                    laws=lambda s: [
                        RateLaw(s.target.x, self.biomass_diffusion * SECONDS_PER_HOUR * laplacian(s.target.x)),
                    ],
                ),
                Interaction(
                    'glucose_spread',
                    roles={'target': 'glucose'},
                    laws=lambda s: [
                        RateLaw(s.target.c, self.glucose_diffusion * SECONDS_PER_HOUR * laplacian(s.target.c)),
                    ],
                ),
            ],
            space=space,
        )


SYSTEM = 'comets'
SHAPE = (50, 50)
INTERVAL = 4
INOCULUM_PER_LEVEL = 3.0

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=INTERVAL)
trajectory = (
    CometsSystem(shape=SHAPE, solver=SplitSolver(dt=STEP))
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(0.0, 14.0 + STEP / 2, STEP))
)

# %%
# The speed of the colony
# -----------------------
# Harcombe et al. count the boxes above 1e-7 g of biomass, a third of the inoculum of 3e-7 g. The radius of the area of
# those boxes grows at a nearly constant speed after a transient. The glucose diffuses about 17000 times faster than
# the biomass, so the glucose falls under the colony and also far beyond its edge.

times = trajectory.times
biomass = np.reshape(trajectory.get_values('biomass.x'), (times.size, *SHAPE))
glucose = np.reshape(trajectory.get_values('glucose.c'), (times.size, *SHAPE))
level = biomass[0].max() / INOCULUM_PER_LEVEL
radii = np.sqrt(np.count_nonzero(biomass > level, axis=(1, 2)) / np.pi)
late = times > times[-1] / 3
speed = np.polyfit(times[late], radii[late], 1)[0]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].plot(times, radii)
axes[0].set_xlabel('time (h)')
axes[0].set_ylabel('radius (boxes)')
axes[1].imshow(biomass[-1], cmap='viridis')
axes[1].set_title('biomass (gDW/L)')
axes[2].imshow(glucose[-1], cmap='viridis')
axes[2].set_title('glucose (mM)')
fig.suptitle(f'The colony spreads at {speed:.2f} boxes/h after the transient')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, with the published parameters, growth and diffusion steps,
# mass balance, symmetry, and caption of Harcombe et al.

FAR_DISTANCE = 15


def _radii(biomass: np.ndarray) -> np.ndarray:
    """Return the radius of the area of the boxes above a third of the inoculum, the level of Harcombe et al."""
    return np.sqrt(np.count_nonzero(biomass > biomass[0].max() / INOCULUM_PER_LEVEL, axis=(1, 2)) / np.pi)


def _field(trajectory: TrajectoryResult, name: str) -> np.ndarray:
    """Return a state of a square lattice with one row per frame."""
    values = trajectory.get_values(name)
    side = round(np.sqrt(np.reshape(values, (trajectory.times.size, -1)).shape[1]))
    return np.reshape(values, (trajectory.times.size, side, side))


def _asymmetry(biomass: np.ndarray) -> float:
    """Return the largest difference from the mirror images and the transpose about the central site of a torus."""
    centre = biomass.shape[1] // 2
    centred = np.roll(biomass, (-centre, -centre), axis=(1, 2))
    mirrors = (
        np.roll(np.flip(centred, axis=1), 1, axis=1),
        np.roll(np.flip(centred, axis=2), 1, axis=2),
        np.swapaxes(centred, 1, 2),
    )
    return float(max(np.abs(centred - mirror).max() for mirror in mirrors))


def _run_small(shape: tuple[int, int], until: float, **parameters: float) -> TrajectoryResult:
    """Return a run of the published scheme and step on another lattice."""
    system = CometsSystem(shape=shape, **parameters).prepare().system_
    return (
        system.set_params(solver=SplitSolver(dt=STEP))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + STEP / 2, STEP))
    )


def _taken_up(trajectory: TrajectoryResult) -> float:
    """Return the sum over the steps of the uptake flux times the biomass of every site, per step length."""
    biomass = _field(trajectory, 'biomass.x')
    exchange = _field(trajectory, 'cells.v_EX_glc__D_e')
    return float(-np.sum(exchange[:-1] * biomass[:-1] * np.diff(trajectory.times)[:, None, None]))


published = CometsSystem().prepare().simulate(horizon=np.arange(141) * 0.1)
check_system(CometsSystem(shape=SHAPE, solver=SplitSolver(dt=STEP)))

# Check the defaults against Table 1 and the Experimental Procedures of Harcombe et al. (2014).
parameters = inspect.signature(CometsSystem).parameters
published_values = {
    'shape': (50, 50),
    'box': 0.02,
    'inoculum': 3e-7,
    'glucose': 5.0,
    'plate_glucose': 0.0088,
    'biomass_diffusion': 3e-10,
    'glucose_diffusion': 5e-6,
    'vmax': 10.0,
    'km': 0.01,
    'interval': 0.1,
}
assert {name: parameters[name].default for name in published_values} == published_values
assert 'threshold' not in parameters
assert CometsSystem().prepare().solver_.dt == 0.1

# Check that the coefficients come to about 45 and 0.0027 boxes^2/h, and that only diffusion is the linear part.
terms = {
    term.target.entry.name: term
    for term in PassCompiler().prepare(CometsSystem(shape=(3, 3)).prepare().system_).apply().problem_.linear
}
assert len(PassCompiler().prepare(CometsSystem(shape=(3, 3)).prepare().system_).apply().problem_.linear) == 2
np.testing.assert_allclose(float(terms['glucose.c'].coefficient) / 0.02**2, 45.0, rtol=1e-06, atol=1e-12)
np.testing.assert_allclose(float(terms['biomass.x'].coefficient) / 0.02**2, 0.0027, rtol=1e-06, atol=1e-12)

# Check that the central box holds 3e-7 g, with the volume under a box from the glucose of the medium.
biomass = next(item for item in CometsSystem(shape=(5, 5)).prepare().system_.elements if item.label == 'biomass').x
glucose = next(item for item in CometsSystem(shape=(5, 5)).prepare().system_.elements if item.label == 'glucose').c
volume = 0.0088 * 0.02**2 / glucose[0, 0]
np.testing.assert_allclose(glucose[0, 0], 27.753, rtol=0.0, atol=0.001)
np.testing.assert_allclose(biomass[2, 2] * volume, 3e-07, rtol=1e-06, atol=1e-12)
assert np.count_nonzero(biomass) == 1

# Check one step against the update rules of Harcombe et al. followed by one implicit diffusion solve.
shape = (5, 5)
trajectory = _run_small(shape, STEP)
biomass = _field(trajectory, 'biomass.x')
growth = _field(trajectory, 'cells.v_Biomass_Ecoli_core')[0, 2, 2]
np.testing.assert_allclose(growth, 0.8739, rtol=0.01, atol=0.0)
np.testing.assert_allclose(biomass[1].sum(), biomass[0].sum() * (1 + growth * STEP), rtol=1e-09, atol=0.0)

# Check the mass balance, also after the glucose runs out, on a closed lattice.
trajectory = _run_small((5, 5), 12.0)
glucose = _field(trajectory, 'glucose.c')
assert glucose[-1].sum() < 0.01 * glucose[0].sum()
np.testing.assert_allclose(glucose[0].sum() - glucose[-1].sum(), _taken_up(trajectory), rtol=0.01, atol=0.0)

# Check every frame at the published step and coefficients, through the depletion of the glucose.
trajectory = _run_small((5, 5), 30.0)
for name in ('biomass.x', 'glucose.c'):
    values = _field(trajectory, name)
    assert np.all(np.isfinite(values))
    assert values.min() >= -1e-9

# Check that a depleted lattice stops growing instead of raising an error.
trajectory = _run_small((5, 5), 30.0)
assert np.all(_field(trajectory, 'cells.v_Biomass_Ecoli_core')[-1] == 0.0)
assert np.all(_field(trajectory, 'cells.v_EX_glc__D_e')[-1] == 0.0)

# Check the symmetry about the centre on an odd lattice.
biomass = _field(_run_small((11, 11), 8.0), 'biomass.x')
assert _asymmetry(biomass) < 1e-6

# Check that the first frame has fluxes at the inoculated site alone.
trajectory = _run_small((5, 5), STEP)
exchange = _field(trajectory, 'cells.v_EX_glc__D_e')[0]
assert exchange[2, 2] < 0.0
assert np.count_nonzero(exchange) == 1

# Check that one evaluation solves the one inoculated site.
problem = PassCompiler().prepare(CometsSystem(shape=(5, 5)).prepare().system_).apply().problem_
kernel = problem.programs[0]
kernel.apply(RunState(0.0, problem.initial_state, problem.initial_parameters))
assert kernel.solves_ == 1

# Check the mass balance of the default run within 1%.
glucose = _field(published, 'glucose.c')
np.testing.assert_allclose(glucose[0].sum() - glucose[-1].sum(), _taken_up(published), rtol=0.01, atol=0.0)

# Check every frame of the default run.
for name in ('biomass.x', 'glucose.c'):
    values = _field(published, name)
    assert np.all(np.isfinite(values))
    assert values.min() >= -1e-9

# Check the symmetry about the centre at every frame and the growth of the radius over the run.
biomass = _field(published, 'biomass.x')
radii = _radii(biomass)
assert _asymmetry(biomass) < 1e-6
assert np.all(np.diff(radii) >= 0.0)
assert radii[-1] > 4 * radii[0]

# Check the frames and every claim of the caption of the gallery example against the data.
times = published.times
biomass = _field(published, 'biomass.x')
glucose = _field(published, 'glucose.c')
radii = _radii(biomass)
late = times > times[-1] / 3
slope = np.polyfit(times[late], radii[late], 1)[0]
speeds = np.diff(radii[late]) / np.diff(times[late])
assert times.size <= 300
assert slope > 0
assert abs(np.mean(speeds[len(speeds) // 2 :]) - slope) < 0.3 * slope
terms = {
    term.target.entry.name: term
    for term in PassCompiler().prepare(CometsSystem(shape=(3, 3)).prepare().system_).apply().problem_.linear
}
np.testing.assert_allclose(
    float(terms['glucose.c'].coefficient) / float(terms['biomass.x'].coefficient),
    17000,
    rtol=0.03,
    atol=0.0,
)
assert glucose[-1, 25, 25] < 0.5 * glucose[0, 25, 25]
far = glucose[-1, 25, 25 + FAR_DISTANCE]
assert biomass[-1, 25, 25 + FAR_DISTANCE] < biomass[0].max() / INOCULUM_PER_LEVEL
assert far < 0.95 * glucose[0, 25, 25 + FAR_DISTANCE]
