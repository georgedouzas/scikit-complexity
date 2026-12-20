"""
# Protein corona on a nanoparticle

Albumin, the most abundant blood protein, covers the nanoparticles within seconds, and lipoprotein, which binds more
tightly, displaces it over the next hours: the Vroman effect.
"""

# %%
# The example builds `NanoparticleCoronaSystem` with the concentrations that the book of Padmanabhan, Meskin, and Al
# Moustafa (2021) gives for nanoparticles and for albumin, high-density lipoprotein, and fibrinogen, and runs for three
# hours. Free albumin is a hundred thousand times more concentrated than the corona, so the blueprint shows only the
# nanoparticles bound to each protein, in one time series view over the whole run.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

PROTEINS = ('albumin', 'lipoprotein', 'fibrinogen')


LITRES_PER_NANOMOLE = 1e-9


SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-12)


class SpeciesElement(NonnegativeElement):
    """Chemical species with a nonnegative concentration `x`.

    It is a free nanoparticle, a free protein, or a complex of the two. A species has no laws of its own, and the
    binding and unbinding reactions move its amount.

    Args:
        label:
            The label of the species.

        x:
            The initial concentration.

        n_members:
            The number of members, or `None` for one.

        space:
            The space with one member per site, such as a lattice of classes, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, x=x, n_members=n_members, space=space)


class NanoparticleCoronaSystem(BaseSystem):
    """The corona that plasma proteins form on a nanoparticle.

    The proteins are albumin, high-density lipoprotein, and fibrinogen.

    Each protein `i` binds a free nanoparticle at the rate `n_i alpha_i U P_i` and leaves it at the rate
    `delta_i B_i`, where `n_i = 4 (R + r_i)^2 / r_i^2` is the number of its sites on a nanoparticle of radius `R`.
    The book gives only the balance of the complexes, and the system takes the free nanoparticles and the free proteins
    from mass action, so `U + sum B_i` and every `P_i + B_i` are conserved. The parameters and initial
    concentrations are the book's, without the binding to a target. Concentrations are in nM, association rates in
    1/(M s), and time is in seconds. Albumin, the most abundant, covers the nanoparticles first, and lipoprotein,
    which binds more tightly, replaces it within hours, which is the Vroman effect. The free nanoparticles are
    `nanoparticle.x`, the free proteins `albumin.x`, `lipoprotein.x`, and `fibrinogen.x`, and the complexes
    `albumin_corona.x`, `lipoprotein_corona.x`, and `fibrinogen_corona.x`.

    Args:
        nanoparticle:
            The initial concentration of free nanoparticles.

        radius:
            The radius of a nanoparticle, in nm.

        proteins:
            The initial concentrations of free albumin, lipoprotein, and fibrinogen.

        corona:
            The initial concentrations of nanoparticles bound to each protein.

        protein_radii:
            The radii of the proteins, in nm.

        association:
            The association rates of the proteins.

        dissociation:
            The dissociation rates of the proteins, per second.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Dell'Orco et al. 2010
    """

    _topics = ('nanomedicine', 'protein corona', 'mass action', 'ode', 'Vroman effect')

    def __init__(
        self,
        *,
        nanoparticle: float = 18.0,
        radius: float = 35.0,
        proteins: Sequence[float] = (6e5, 1.5e4, 8.8e3),
        corona: Sequence[float] = (14.0, 4.0, 0.0),
        protein_radii: Sequence[float] = (5.0, 4.0, 8.3),
        association: Sequence[float] = (2.4e3, 3e4, 2e3),
        dissociation: Sequence[float] = (2e-3, 3e-5, 2e-3),
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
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
        self.nanoparticle = nanoparticle
        self.radius = radius
        self.proteins = proteins
        self.corona = corona
        self.protein_radii = protein_radii
        self.association = association
        self.dissociation = dissociation

    @staticmethod
    def _count_binding_sites(radius: float, protein_radius: float) -> float:
        """Return the number of sites for a protein on a nanoparticle.

        It is `4 pi (R + r)^2 / (pi r^2)`.
        """
        return 4 * (radius + protein_radius) ** 2 / protein_radius**2

    def _build_system(self) -> System:
        """Return the nanoparticles, the proteins, and the binding and release reactions.

        The proteins are free and bound, and every protein binds and is released.
        """
        elements = [SpeciesElement('nanoparticle', x=self.nanoparticle)]
        interactions: list[ReactionInteraction] = []
        rows = zip(
            PROTEINS,
            self.proteins,
            self.corona,
            self.protein_radii,
            self.association,
            self.dissociation,
            strict=True,
        )
        for name, free, bound, protein_radius, alpha, delta in rows:
            complex_ = f'{name}_corona'
            elements += [SpeciesElement(name, x=free), SpeciesElement(complex_, x=bound)]
            k = self._count_binding_sites(self.radius, protein_radius) * alpha * LITRES_PER_NANOMOLE
            interactions += [
                ReactionInteraction(
                    f'{name}_binding',
                    reactants={('nanoparticle', 'x'): 1, (name, 'x'): 1},
                    products={(complex_, 'x'): 1},
                    k=k,
                ),
                ReactionInteraction(
                    f'{name}_release',
                    reactants={(complex_, 'x'): 1},
                    products={('nanoparticle', 'x'): 1, (name, 'x'): 1},
                    k=delta,
                ),
            ]
        return System(
            self.label,
            elements=elements,
            interactions=interactions,
        )


SYSTEM = 'nanoparticle_corona'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
corona = rrb.TimeSeriesView(
    origin='/',
    contents=[f'/{name}_corona/**' for name in PROTEINS],
    name='corona',
    defaults=[rr.SeriesLines.from_fields(widths=2.5)],
    axis_x=rrb.TimeAxis(view_range=whole_run),
)
blueprint = rrb.Blueprint(
    corona,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = NanoparticleCoronaSystem().prepare().simulate(horizon=np.arange(181) * 60, observers=[observer])

# %%
# Composition of the corona and its equilibrium
# ---------------------------------------------
# Every complex tends to the mass-action equilibrium `B_i = n_i alpha_i U P_i / delta_i`. Lipoprotein has the largest
# affinity `n_i alpha_i P_i / delta_i`, so it should end up holding nearly all the nanoparticles, after albumin held
# most of them first. A run of ten hours with a logarithmic time axis shows both phases.

long_run = NanoparticleCoronaSystem().prepare().simulate(horizon=np.arange(3601) * 10.0)
fig, (shares, balance) = plt.subplots(1, 2, figsize=(10, 4))
total = 36.0
hours = long_run.times[1:] / 3600
for name in PROTEINS:
    shares.semilogx(hours, long_run.get_values(f'{name}_corona.x')[1:] / total, label=name)
shares.set_xlabel('time (hours)')
shares.set_ylabel('share of the nanoparticles')
shares.set_title('Lipoprotein displaces albumin')
shares.legend()
sites = {'albumin': 4 * 40**2 / 5**2, 'lipoprotein': 4 * 39**2 / 4**2, 'fibrinogen': 4 * 43.3**2 / 8.3**2}
rates = {'albumin': (2.4e3, 2e-3), 'lipoprotein': (3e4, 3e-5), 'fibrinogen': (2e3, 2e-3)}
free = long_run.get_values('nanoparticle.x')[-1]
simulated, predicted = [], []
for name in PROTEINS:
    association, dissociation = rates[name]
    simulated.append(long_run.get_values(f'{name}_corona.x')[-1])
    predicted.append(sites[name] * association * 1e-9 * free * long_run.get_values(f'{name}.x')[-1] / dissociation)
balance.loglog(predicted, simulated, 'o')
balance.loglog(predicted, predicted, ':', color='black', label='equilibrium')
for name, x, y in zip(PROTEINS, predicted, simulated, strict=True):
    balance.annotate(name, (x, y))
balance.set_xlabel('mass-action equilibrium (nM)')
balance.set_ylabel('simulated complex after 10 h (nM)')
balance.set_title('The corona reaches its equilibrium')
balance.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, albumin covers the nanoparticles first and lipoprotein
# replaces it while every species is conserved, each complex reaches its mass-action equilibrium, and every species
# is a nonnegative element.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(NanoparticleCoronaSystem())

tight = NanoparticleCoronaSystem(solver=ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-14)).prepare()
vroman = tight.simulate(horizon=_horizon(36000, 60))
free_particles = vroman.get_values('nanoparticle.x')
bound = {name: vroman.get_values(f'{name}_corona.x') for name in PROTEINS}
assert np.allclose(free_particles + sum(bound.values()), 36.0, rtol=1e-8)
for name, initial in zip(PROTEINS, (6e5 + 14.0, 1.5e4 + 4.0, 8.8e3), strict=True):
    assert np.allclose(vroman.get_values(f'{name}.x') + bound[name], initial, rtol=1e-10)
assert bound['albumin'][1] > bound['lipoprotein'][1]
assert bound['lipoprotein'][-1] > 25 * bound['albumin'][-1]
for name in PROTEINS:
    association, dissociation = rates[name]
    equilibrium = (
        sites[name] * association * 1e-9 * free_particles[-1] * vroman.get_values(f'{name}.x')[-1] / dissociation
    )
    assert abs(bound[name][-1] / equilibrium - 1) < 1e-3

elements = NanoparticleCoronaSystem().prepare().system_.elements
assert all(isinstance(element, SpeciesElement) for element in elements)
assert all(isinstance(element, NonnegativeElement) for element in elements)
assert [element.label for element in elements][:3] == ['nanoparticle', 'albumin', 'albumin_corona']
