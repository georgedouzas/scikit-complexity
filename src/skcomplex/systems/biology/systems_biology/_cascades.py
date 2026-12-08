"""Signalling cascades of a hormone pulse.

A kinase cascade amplifies the pulse, and the G-protein timer switches it off.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.laws.utils import pulse
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.reactions import ReactionInteraction
from ..common.kinetics import SpeciesElement

STAGES = ('adenylate_cyclase', 'camp', 'protein_kinase_a', 'phosphorylase_kinase', 'phosphorylase')


class GProteinElement(Element):
    """G protein activated by a hormone pulse and inactivated by its own GTPase.

    The GTPase is the timer that ends the signal.

    The active fraction follows `dg/dt = k_on H(t) (1 - g) - k_gtp g`, where the hormone `H(t)` is a rectangular pulse
    of height `hormone` from `start` for `width`. Once the hormone is gone, the signal ends after the time `1 / k_gtp`.

    The element holds the states and has no laws of its own. The interactions of `HormoneCascadeAmplifierSystem` hold
    the parameters.

    Args:
        label:
            The label of the G protein.

        g:
            The initial active fraction.

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import GProteinElement
        >>> GProteinElement('g_protein').g
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        g: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.g = g


class HormoneCascadeAmplifierSystem(BaseSystem):
    """The adenylate cyclase cascade, which amplifies a hormone pulse.

    The G-protein timer ends the pulse.

    A hormone pulse activates the G protein, which activates adenylate cyclase, which makes cyclic AMP, which activates
    protein kinase A, phosphorylase kinase, and glycogen phosphorylase in turn (Konieczny et al. 4.4.3). Every stage is
    activated at the rate `alpha_i` times the active amount of the stage above it and inactivated at the rate `beta_i`,
    so the integral of every stage over the signal is the integral of the stage above it times the gain `alpha_i /
    beta_i`, and the cascade multiplies the integral of the G-protein signal by the product of the gains, 100,000 with
    the defaults. The G protein inactivates itself by GTP hydrolysis at the rate `k_gtp`, the timer of Konieczny et al.
    4.4.6, so blocking it, as cholera toxin does, prolongs the signal. The system has the active G protein `g_protein.g`
    and the active stages `adenylate_cyclase.x`, `camp.x`, `protein_kinase_a.x`, `phosphorylase_kinase.x`, and
    `phosphorylase.x`.

    `simulate()` runs to time 30 in frames 0.2 apart by default.

    Args:
        alpha:
            The activation rates of adenylate cyclase, cyclic AMP, protein kinase A, phosphorylase kinase, and
            phosphorylase.

        beta:
            The inactivation rates of the five stages.

        k_on:
            The activation rate of the G protein per unit of hormone.

        k_gtp:
            The rate of GTP hydrolysis of the G protein.

        hormone:
            The height of the hormone pulse.

        start:
            The time the hormone pulse starts.

        width:
            The duration of the hormone pulse.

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

    Raises:
        ValidationError:
            The activation and inactivation rates do not give one value per stage.

    References:
        - Konieczny et al. 2023
        - Heinrich, Neel, and Rapoport 2002

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import HormoneCascadeAmplifierSystem
        >>> [element.label for element in HormoneCascadeAmplifierSystem().prepare().system_.elements][-1]
        'phosphorylase'
    """

    _horizon = np.arange(151) * 0.2

    _topics = ('signalling', 'cascade', 'amplification', 'hormone', 'g protein', 'ode')

    def __init__(
        self,
        *,
        alpha: Sequence[float] = (10.0, 100.0, 1.0, 10.0, 10.0),
        beta: Sequence[float] = (1.0, 2.0, 0.5, 1.0, 1.0),
        k_on: float = 1.0,
        k_gtp: float = 0.5,
        hormone: float = 1.0,
        start: float = 1.0,
        width: float = 1.0,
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
        self.alpha = alpha
        self.beta = beta
        self.k_on = k_on
        self.k_gtp = k_gtp
        self.hormone = hormone
        self.start = start
        self.width = width

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if len(self.alpha) != len(STAGES) or len(self.beta) != len(STAGES):
            error_msg = (
                f'HormoneCascadeAmplifierSystem {self.label!r}: give one activation and one inactivation rate per '
                f'stage, {len(STAGES)} of each.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the adenylate cyclase cascade."""
        g_protein = GProteinElement('g_protein')
        stages = [SpeciesElement(label) for label in STAGES]
        upstreams = (('g_protein', 'g'), *((label, 'x') for label in STAGES[:-1]))
        activations = [
            ReactionInteraction(f'activation_of_{label}', products={(label, 'x'): 1}, modifiers={upstream: 1}, k=rate)
            for upstream, label, rate in zip(upstreams, STAGES, self.alpha, strict=True)
        ]
        inactivations = [
            ReactionInteraction(f'inactivation_of_{label}', reactants={(label, 'x'): 1}, k=rate)
            for label, rate in zip(STAGES, self.beta, strict=True)
        ]
        switching = [
            ReactionInteraction(
                'g_protein_activation',
                target='g_protein',
                products={'g': 1},
                params={'start': self.start, 'width': self.width, 'hormone': self.hormone, 'k_on': self.k_on},
                propensity=lambda s: s.k_on * pulse(s.t, s.start, s.width, s.hormone) * (1 - s.target.g),
            ),
            ReactionInteraction(
                'gtp_hydrolysis',
                target='g_protein',
                reactants={'g': 1},
                k=self.k_gtp,
            ),
        ]
        return System(
            self.label,
            elements=[g_protein, *stages],
            interactions=[*switching, *activations, *inactivations],
        )
