"""COMETS, growth by a linear program on a lattice, alternating with diffusion.

The linear program runs at every site of the lattice.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import laplacian
from ....core.components.spaces import LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SplitSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.metabolism import (
    BiomassElement,
    ExchangeInteraction,
    FluxBalanceInteraction,
    GrowthInteraction,
    SubstrateElement,
    load_network,
)

GROWTH = 'Biomass_Ecoli_core'
GLUCOSE_EXCHANGE = 'EX_glc__D_e'
STEP = 0.1
SECONDS_PER_HOUR = 3600.0
MMOL_PER_MOL = 1000.0
GLUCOSE_MOLAR_MASS = 180.16
COMETS_SOLVER = SplitSolver(dt=STEP)


class ColonyCellElement(Element):
    """Cell of a colony, whose values hold the fluxes of its network, drawn as an image of its growth flux.

    Examples:
        >>> from skcomplex.systems.biology.ecology import ColonyCellElement
        >>> ColonyCellElement('cells', values={'v_grow': 0.0}).values
        {'v_grow': 0.0}
    """

    _visual = ('image', {'states': [FluxBalanceInteraction.get_flux_name(GROWTH)]})


class CometsSystem(BaseSystem):
    """An expanding colony of the E. coli core system on a lattice.

    It needs the extra `metabolism`.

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

    `simulate()` runs to time 14 in frames 0.1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.ecology import CometsSystem
        >>> [element.label for element in CometsSystem(shape=(2, 2)).prepare().system_.elements]
        ['cells', 'biomass', 'glucose']
    """

    _horizon = np.arange(141) * STEP

    _topics = ('COMETS', 'dynamic flux balance', 'lattice', 'diffusion', 'linear program', 'metabolism')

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
