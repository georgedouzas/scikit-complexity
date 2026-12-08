"""Ecology systems: neutral birth and death of many species."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.populations import NeutralBirthInteraction, NeutralDeathInteraction


class NeutralSpeciesElement(Element):
    """Species of neutral theory, a compartment of `x` individuals.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The initial number of individuals.

        n_members:
            The number of species, or `None` for one.

        space:
            The space with one species per site, or `None` for none.

    Examples:
        >>> from skcomplex.systems.biology.ecology import NeutralSpeciesElement
        >>> NeutralSpeciesElement('trees', n_members=50).n_members
        50
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | npt.ArrayLike, NN] = 10.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class NeutralMacroecologySystem(BaseSystem):
    """Many species under neutral birth, death, and immigration.

    Their abundances follow a gamma-like law.

    Without emigration, `d0 = 0`, the abundances settle on the negative binomial distribution of mean `b0 / (d1 - b1)`,
    the discrete form of the gamma distribution that the Fokker-Planck equation of macroecology predicts and that fits
    the abundances of tropical trees. The system has the abundances `species.x`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        species:
            The number of species.

        n:
            The initial number of individuals of every species.

        b0:
            The rate of immigration or speciation.

        b1:
            The per capita birth rate.

        d0:
            The rate of emigration or extinction.

        d1:
            The per capita death rate, above `b1`.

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
        - Hubbell 2001
        - Volkov et al. 2003
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.ecology import NeutralMacroecologySystem
        >>> NeutralMacroecologySystem(species=20).prepare().system_.elements[0].n_members
        20
    """

    _horizon = np.arange(101.0)

    _topics = ('macroecology', 'neutral theory', 'jump process', 'species abundance')

    def __init__(
        self,
        *,
        species: int = 100,
        n: float = 10.0,
        b0: float = 1.0,
        b1: float = 0.9,
        d0: float = 0.0,
        d1: float = 1.0,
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
        self.species = species
        self.n = n
        self.b0 = b0
        self.b1 = b1
        self.d0 = d0
        self.d1 = d1

    def _build_system(self) -> System:
        """Return the system of many species under neutral birth."""
        return System(
            self.label,
            elements=[NeutralSpeciesElement('species', x=self.n, n_members=self.species)],
            interactions=[
                NeutralBirthInteraction('birth', target='species', b0=self.b0, b1=self.b1),
                NeutralDeathInteraction('death', target='species', d0=self.d0, d1=self.d1),
            ],
        )
