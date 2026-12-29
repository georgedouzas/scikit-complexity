"""
# Tumour angiogenesis

A small tumour far from the parent vessel runs short of oxygen. Its hypoxic cells secrete VEGF, which draws new
sprouts out of the vessel towards the tumour, and once the new vessels arrive and bring oxygen the tumour grows again.
"""

# %%
# The example builds `TumourAngiogenesisSystem` with five sprouts on a 40 by 25 grid, the parent vessel along the left
# edge. The observer saves every step with the default blueprint, whose primary view shows the cells and the fields.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

OXYGEN = 'tissue/tissue.oxygen'


VEGF = 'tissue/tissue.vegf'


VESSELS = 'cells/vessels'


TUMOUR = 'cells/tumour'


SPROUTS = 'cells/sprouts'


class TissueElement(Element):
    """Tissue in which oxygen and the growth factor VEGF diffuse and decay.

    VEGF is the vascular endothelial growth factor.

    Both follow `u' = D Δu - lambda u`, and cells add or remove amounts at their sites: vessels supply oxygen, tumour
    cells consume it, and hypoxic tumour cells secrete VEGF. The system adds the diffusion and the decay as
    interactions, which hold their coefficients.

    Args:
        label:
            The label of the tissue or the lattice field.

        oxygen:
            The initial oxygen.

        vegf:
            The initial VEGF.

        space:
            The lattice with one site of tissue per cell, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        oxygen: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        vegf: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.oxygen = oxygen
        self.vegf = vegf


class SproutElement(Element):
    """Endothelial tip cell that climbs the VEGF gradient.

    It leaves a new vessel segment behind it.

    Every step the tip moves to a neighbouring cell with a probability that grows with `exp(chemotaxis * VEGF /
    VEGF_here)`, so it senses the relative gradient, and it leaves a vessel segment where there was none. With
    probability `branching` the tip splits in two, the new tip standing where the tip was. Below the VEGF level
    `activation` the tip stays put. The system adds the vessel segment, the branching, and the step as member
    interactions, which hold these constants.

    Args:
        label:
            The label of the agent or group.

        constants:
            Further values by name, such as the cells `x` and `y` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members


@runtime_checkable
class TumourCellView(AgentViewProtocol, Protocol):
    """View of a tumour cell, with its state as an attribute.

    The rules of `TumourCellElement` read it with a checked type.
    """

    hypoxic: float


class TumourCellElement(Element):
    """Tumour cell that consumes oxygen and divides when supplied.

    It secretes VEGF when hypoxic and dies without oxygen.

    Every step the cell takes up `consumption` oxygen at its site, or what is left. Above `proliferation` it divides
    with probability `division` into a free neighbouring cell. Below `hypoxia` it secretes `secretion` VEGF, and below
    `necrosis` it dies. The system adds the uptake, the hypoxia, the secretion, and the life cycle as member
    interactions, which hold these constants.

    Args:
        label:
            The label of the agent or group.

        hypoxic:
            Whether the cell is hypoxic, `1`, or not, `0`.

        constants:
            Further values by name, such as the cells `x` and `y` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.
    """

    _visual = ('agents', {'color_by': 'hypoxic', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        hypoxic: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.hypoxic = hypoxic


class VesselElement(Element):
    """Segment of a blood vessel that supplies oxygen to its site every step.

    The supply is a member transfer of the system, which holds the oxygen `supply` per step.

    Args:
        label:
            The label of the agent or group.

        constants:
            Further values by name, such as the cells `x` and `y` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid the members live on, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members


class TumourAngiogenesisSystem(BaseSystem):
    """A tumour that outgrows its oxygen supply and recruits new blood vessels.

    The new vessels grow from a parent vessel.

    The scales are coupled: tumour cells and vessel tips are agents on a grid, and oxygen and VEGF are fields on a
    lattice of the same shape. The tumour starts far from the parent vessel along the left edge, so its cells become
    hypoxic and secrete VEGF, which draws tips out of the vessel. The new vessels bring oxygen and the tumour grows. The
    system has the agents `cells/tumour`, `cells/vessels`, and `cells/sprouts`, and the fields `tissue/tissue.oxygen`
    and `tissue/tissue.vegf`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        n_sprouts:
            The number of tips on the parent vessel.

        radius:
            The radius of the initial tumour, centred three quarters of the way to the right.

        chemotaxis:
            How strongly VEGF draws the tips.

        branching:
            The probability per step that an active tip splits in two.

        activation:
            The VEGF above which a tip moves.

        consumption:
            The oxygen a tumour cell takes up per step.

        proliferation:
            The oxygen above which a tumour cell divides.

        division:
            The probability per step that a supplied tumour cell divides.

        hypoxia:
            The oxygen below which a tumour cell secretes VEGF.

        secretion:
            The VEGF a hypoxic tumour cell secretes per step.

        necrosis:
            The oxygen below which a tumour cell dies.

        supply:
            The oxygen a vessel segment supplies per step.

        D_oxygen:
            The diffusion of oxygen.

        decay_oxygen:
            The decay rate of oxygen.

        D_vegf:
            The diffusion of VEGF.

        decay_vegf:
            The decay rate of VEGF.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the positions of the tips.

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
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Carmichael and Hadžikadić 2019
        - Anderson and Chaplain 1998
    """

    _topics = ('agents', 'field', 'multiscale', 'angiogenesis', 'co-simulation')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (40, 25),
        n_sprouts: int = 5,
        radius: int = 2,
        chemotaxis: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        branching: Annotated[float, RealSet.closed(0, 1)] = 0.02,
        activation: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        consumption: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        proliferation: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        division: Annotated[float, RealSet.closed(0, 1)] = 0.2,
        hypoxia: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        secretion: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        necrosis: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        supply: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        D_oxygen: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        decay_oxygen: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        D_vegf: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        decay_vegf: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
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
        self.n_sprouts = n_sprouts
        self.radius = radius
        self.chemotaxis = chemotaxis
        self.branching = branching
        self.activation = activation
        self.consumption = consumption
        self.proliferation = proliferation
        self.division = division
        self.hypoxia = hypoxia
        self.secretion = secretion
        self.necrosis = necrosis
        self.supply = supply
        self.D_oxygen = D_oxygen
        self.decay_oxygen = decay_oxygen
        self.D_vegf = D_vegf
        self.decay_vegf = decay_vegf

    @staticmethod
    def _get_oxygen_decay(namespace: SimpleNamespace) -> Expression:
        """Return the decay `-decay_oxygen oxygen` of oxygen."""
        rate: Expression = -namespace.get_value('decay_oxygen') * namespace.get_value('tissue.oxygen')
        return rate

    @staticmethod
    def _get_oxygen_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `D_oxygen` of oxygen."""
        coefficient: Expression = namespace.get_value('D_oxygen')
        return coefficient

    @staticmethod
    def _get_vegf_decay(namespace: SimpleNamespace) -> Expression:
        """Return the decay `-decay_vegf vegf` of VEGF."""
        rate: Expression = -namespace.get_value('decay_vegf') * namespace.get_value('tissue.vegf')
        return rate

    @staticmethod
    def _get_vegf_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `D_vegf` of VEGF."""
        coefficient: Expression = namespace.get_value('D_vegf')
        return coefficient

    @staticmethod
    def _get_uptake(cell: AgentViewProtocol, site: object, system: SystemViewProtocol) -> float:
        """Return minus the oxygen a tumour cell takes up at its site.

        The uptake is `consumption` or what is left.
        """
        if not isinstance(cell, TumourCellView):
            return 0.0
        return -min(system.get_constant('consumption'), system.get_field(OXYGEN, site))

    @staticmethod
    def _get_hypoxic(cell: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return whether the oxygen at the site of a tumour cell is below `hypoxia`."""
        if not isinstance(cell, TumourCellView):
            return 0.0
        return float(system.get_field(OXYGEN, cell.location) < system.get_constant('hypoxia'))

    @staticmethod
    def _check_hypoxia(cell: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Mark whether the oxygen at the site of a tumour cell is below `hypoxia`."""
        if isinstance(cell, TumourCellView):
            cell.hypoxic = TumourAngiogenesisSystem._get_hypoxic(cell, system)

    @staticmethod
    def _secretes(cell: AgentViewProtocol, site: object, system: SystemViewProtocol) -> bool:
        """Return whether a living tumour cell is hypoxic.

        A hypoxic cell secretes VEGF.
        """
        if not isinstance(cell, TumourCellView):
            return False
        return bool(cell.hypoxic) and system.get_field(OXYGEN, site) >= system.get_constant('necrosis')

    @staticmethod
    def _get_secretion(cell: AgentViewProtocol, site: object, system: SystemViewProtocol) -> float:
        """Return the VEGF `secretion` of a hypoxic tumour cell."""
        del site
        return system.get_constant('secretion') if isinstance(cell, TumourCellView) else 0.0

    @staticmethod
    def _dies(cell: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the oxygen at the site of a tumour cell is below `necrosis`.

        Below it the cell dies.
        """
        necrotic = system.get_field(OXYGEN, cell.location) < system.get_constant('necrosis')
        return isinstance(cell, TumourCellView) and necrotic

    @staticmethod
    def _get_division(cell: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `division` that a supplied tumour cell divides.

        A cell is supplied above `proliferation` oxygen.
        """
        if not isinstance(cell, TumourCellView) or cell.hypoxic:
            return 0.0
        supplied = system.get_field(OXYGEN, cell.location) > system.get_constant('proliferation')
        return system.get_constant('division') if supplied else 0.0

    @staticmethod
    def _get_supply(vessel: AgentViewProtocol, site: object, system: SystemViewProtocol) -> float:
        """Return the oxygen `supply` of a vessel segment."""
        del vessel, site
        return system.get_constant('supply')

    @staticmethod
    def _is_active(tip: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the VEGF at a tip reaches the `activation` that the laying holds.

        An activated tip moves.
        """
        return system.get_field(VEGF, tip.location) >= system.get_constant('laying.activation')

    def _lays(self, tip: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an active tip stands where there is no vessel segment.

        There the tip leaves one.
        """
        return self._is_active(tip, system) and not tip.get_agents_here(VESSELS)

    def _get_branching(self, tip: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `branching` that an active tip splits in two."""
        return system.get_constant('branching') if self._is_active(tip, system) else 0.0

    @staticmethod
    def _get_chemotaxis(tip: AgentViewProtocol, system: SystemViewProtocol) -> object:
        """Return a neighbouring cell drawn by the VEGF gradient.

        The weight of a cell grows with `exp(chemotaxis * VEGF / VEGF_here)`.
        """
        level = system.get_field(VEGF, tip.location)
        cells = cast('list[tuple[int, int]]', list(tip.get_neighbor_cells()))
        levels = np.array([system.get_field(VEGF, cell) for cell in cells])
        weights = np.exp(system.get_constant('chemotaxis') * (levels - levels.max()) / level)
        return cells[int(system.random_state.choice(len(cells), p=weights / weights.sum()))]

    def _get_tissue(self) -> list[Interaction]:
        """Return the diffusion and the decay of oxygen and VEGF in the tissue."""
        return [
            Interaction(
                'oxygen_diffusion',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.oxygen'),
                        rate=self._get_oxygen_diffusion(s) * laplacian(s.get_value('tissue.oxygen')),
                    ),
                ],
                constants={'D_oxygen': self.D_oxygen},
            ),
            Interaction(
                'oxygen_decay',
                laws=lambda s: [DynamicLaw(target=s.get_value('tissue.oxygen'), rate=self._get_oxygen_decay(s))],
                constants={'decay_oxygen': self.decay_oxygen},
            ),
            Interaction(
                'vegf_diffusion',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.vegf'),
                        rate=self._get_vegf_diffusion(s) * laplacian(s.get_value('tissue.vegf')),
                    ),
                ],
                constants={'D_vegf': self.D_vegf},
            ),
            Interaction(
                'vegf_decay',
                laws=lambda s: [DynamicLaw(target=s.get_value('tissue.vegf'), rate=self._get_vegf_decay(s))],
                constants={'decay_vegf': self.decay_vegf},
            ),
        ]

    def _take_up(self, cell: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Let a tumour cell take up the oxygen of its site."""
        if cell.alive:
            site = cell.location_key
            system.deposit(OXYGEN, site, self._get_uptake(cell, site, system))

    def _secrete(self, cell: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Let a hypoxic tumour cell secrete VEGF into its site."""
        site = cell.location_key
        if cell.alive and self._secretes(cell, site, system):
            system.deposit(VEGF, site, self._get_secretion(cell, site, system))

    def _supply(self, vessel: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Let a vessel segment supply oxygen to its site."""
        if vessel.alive:
            site = vessel.location_key
            system.deposit(OXYGEN, site, self._get_supply(vessel, site, system))

    @staticmethod
    def _get_rule(
        label: str,
        group: str,
        rule: Callable[[AgentViewProtocol, SystemViewProtocol], None],
        params: Mapping[str, object],
    ) -> Interaction:
        """Return the interaction that runs a rule on every member of a group, in its activation."""
        return Interaction(
            label,
            roles={'target': group},
            laws=lambda s: [DynamicLaw(target=s.get_value(group), update=rule)],
            constants=params,
        )

    def _get_cells(self) -> list[Interaction]:
        """Return the member interactions of the tumour cells, vessel segments, and tips."""
        return [
            self._get_rule('uptake', TUMOUR, self._take_up, {'consumption': self.consumption}),
            self._get_rule('hypoxia', TUMOUR, self._check_hypoxia, {'hypoxia': self.hypoxia}),
            self._get_rule(
                'secretion',
                TUMOUR,
                self._secrete,
                {'secretion': self.secretion, 'necrosis': self.necrosis},
            ),
            BirthDeathInteraction(
                'tumour_life',
                target=TUMOUR,
                death=self._dies,
                birth=self._get_division,
                placement='neighbor',
                schedule='member',
                constants={'necrosis': self.necrosis, 'proliferation': self.proliferation, 'division': self.division},
            ),
            self._get_rule('supply', VESSELS, self._supply, {'supply': self.supply}),
            BirthDeathInteraction(
                'laying',
                target=SPROUTS,
                group=VESSELS,
                birth=self._lays,
                schedule='member',
                constants={'activation': self.activation},
            ),
            BirthDeathInteraction(
                'branching',
                target=SPROUTS,
                birth=self._get_branching,
                schedule='member',
                constants={'branching': self.branching},
            ),
            MovementInteraction(
                'chemotaxis',
                target=SPROUTS,
                step=self._get_chemotaxis,
                condition=self._is_active,
                schedule='member',
                constants={'chemotaxis': self.chemotaxis},
            ),
        ]

    @staticmethod
    def _get_places(cells: Sequence[tuple[int, int]]) -> dict[str, object]:
        """Return the cells of the members of a group as their values `x` and `y`."""
        return {'x': np.array([cell[0] for cell in cells]), 'y': np.array([cell[1] for cell in cells])}

    def _build_system(self) -> System:
        """Return the system of a tumour."""
        rng = check_random_state(self.random_state)
        center = (3 * self.shape[0] // 4, self.shape[1] // 2)
        tumour = [
            (x, y)
            for x in range(center[0] - self.radius, center[0] + self.radius + 1)
            for y in range(center[1] - self.radius, center[1] + self.radius + 1)
            if (x - center[0]) ** 2 + (y - center[1]) ** 2 <= self.radius**2
        ]
        tips = sorted(int(row) for row in rng.choice(self.shape[1], size=self.n_sprouts, replace=False))
        grid = LatticeSpace(self.shape, boundary='fixed')
        groups = [
            TumourCellElement('tumour', constants=self._get_places(tumour), n_members=len(tumour), space=grid),
            VesselElement(
                'vessels',
                constants=self._get_places([(0, row) for row in range(self.shape[1])]),
                n_members=self.shape[1],
                space=grid,
            ),
            SproutElement(
                'sprouts',
                constants=self._get_places([(0, row) for row in tips]),
                n_members=self.n_sprouts,
                space=grid,
            ),
        ]
        tissue = TissueElement('tissue', space=LatticeSpace(self.shape, boundary='reflecting'))
        return System(
            self.label,
            components=[
                *self._get_cells(),
                System('cells', components=[*groups], space=grid),
                System('tissue', components=[tissue, *self._get_tissue()]),
            ],
        )


SYSTEM = 'tumour_angiogenesis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = TumourAngiogenesisSystem(random_state=0).prepare().simulate(horizon=np.arange(121), observers=[observer])

# %%
# Growth follows the vessels
# --------------------------
# The vessels should grow first, and the tumour should stall with a high share of hypoxic cells until they arrive,
# then grow while the hypoxic share falls.

frames = range(len(trajectory.times))
hypoxic = [np.mean(trajectory.get_agents('cells/tumour', frame).values['hypoxic']) for frame in frames]
fig, (counts, share) = plt.subplots(1, 2, figsize=(11, 4))
counts.plot(trajectory.times, trajectory.get_values('cells/tumour.n_members'), label='tumour cells')
counts.plot(trajectory.times, trajectory.get_values('cells/vessels.n_members'), label='vessel cells')
counts.set_xlabel('step')
counts.set_ylabel('cells')
counts.set_title('New vessels feed the tumour')
counts.legend()
share.plot(trajectory.times, hypoxic)
share.set_xlabel('step')
share.set_ylabel('share of hypoxic tumour cells')
share.set_title(f'Hypoxic share from {max(hypoxic):.2f} at most to {hypoxic[-1]:.2f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the vessel tips move toward the hypoxic tumour, which then
# grows.

check_system(TumourAngiogenesisSystem(random_state=0))

run = TumourAngiogenesisSystem(random_state=0).prepare().simulate(horizon=np.arange(121.0))
assert run.get_agents('cells/tumour', 50).values['hypoxic'].all()
assert run.get_agents('cells/sprouts', 120).locations[:, 0].mean() > 15
assert len(run.get_agents('cells/tumour', 120).ids) > 2 * len(run.get_agents('cells/tumour', 0).ids)
