"""
# Petri net

A Petri net of gene expression: tokens on places stand for the gene state, mRNA, and protein, and transitions consume
and produce them as they fire at random. The protein switches its own gene off, and the gene is on or off at every
moment, a place invariant of the net.
"""

# %%
# The example builds `PetriNetSystem` with the gene expression net, and the observer saves every frame with the default
# blueprint, whose primary view is the time series of the tokens.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

GENE_EXPRESSION_PLACES = {'gene_off': 1, 'gene_on': 0, 'mRNA': 0, 'protein': 0}


GENE_EXPRESSION_TRANSITIONS: Sequence[tuple[str, Mapping[str, int], Mapping[str, int], float]] = (
    ('activation', {'gene_off': 1}, {'gene_on': 1}, 0.5),
    ('repression', {'gene_on': 1, 'protein': 1}, {'gene_off': 1, 'protein': 1}, 0.05),
    ('transcription', {'gene_on': 1}, {'gene_on': 1, 'mRNA': 1}, 10.0),
    ('translation', {'mRNA': 1}, {'mRNA': 1, 'protein': 1}, 2.0),
    ('mRNA_decay', {'mRNA': 1}, {}, 1.0),
    ('protein_decay', {'protein': 1}, {}, 0.1),
)


type Transitions = Sequence[tuple[str, Mapping[str, int], Mapping[str, int], float]]


class PetriNetSystem(BaseSystem):
    """A Petri net of places and transitions.

    Places hold tokens, and transitions consume and produce them when they fire.

    Every transition is a pair of input and output arcs with weights and a rate. In a stochastic Petri net it fires at
    random times with the mass-action propensity of its input places, consuming the tokens of its input arcs and
    producing those of its output arcs, and otherwise it is a continuous Petri net of rate equations. Every place
    invariant, a weighted sum of tokens that no transition changes, is conserved. The default net is the expression of a
    gene that switches on, is transcribed and translated, and is switched off by its own protein, with the invariant
    `gene_on + gene_off = 1`. The system has the tokens `<place>.x` of every place.

    Args:
        places:
            The initial tokens of every place, or `None` for the gene expression net.

        transitions:
            For every transition, its label, input arcs, output arcs, and rate, or `None` for the gene expression net.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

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
        - Petri 1962
        - Reddy et al. 1993
        - Raman 2021
    """

    _topics = ('petri net', 'stochastic simulation', 'gene expression', 'invariants', 'jumps')

    def __init__(
        self,
        *,
        places: Mapping[str, int] | None = None,
        transitions: Transitions | None = None,
        mode: str = 'jump',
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
        self.places = places
        self.transitions = transitions
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of a Petri net."""
        marking = GENE_EXPRESSION_PLACES if self.places is None else self.places
        arcs = GENE_EXPRESSION_TRANSITIONS if self.transitions is None else self.transitions
        mode = self.mode
        return System(
            self.label,
            components=[
                *[NonnegativeElement(name, x=float(tokens)) for name, tokens in marking.items()],
                *[
                    ReactionInteraction(
                        label,
                        reactants={(place, 'x'): weight for place, weight in inputs.items()} or None,
                        products={(place, 'x'): weight for place, weight in outputs.items()} or None,
                        k=rate,
                        mode=mode,
                    )
                    for label, inputs, outputs, rate in arcs
                ],
            ],
        )


SYSTEM = 'petri_net'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    PetriNetSystem().set_params(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Stochastic and continuous firing
# --------------------------------
# The stochastic net should fluctuate around the continuous Petri net of the same transitions, and the place invariant
# `gene_on + gene_off` should stay at 1.

continuous = PetriNetSystem(mode='rate').prepare().simulate(horizon=np.arange(201) * 0.5)
fig, (tokens, invariant) = plt.subplots(1, 2, figsize=(11, 4.5))
tokens.step(trajectory.times, trajectory.get_values('protein.x'), where='post', label='protein, stochastic')
tokens.plot(continuous.times, continuous.get_values('protein.x'), label='protein, continuous')
tokens.step(trajectory.times, trajectory.get_values('mRNA.x'), where='post', label='mRNA, stochastic')
tokens.set_xlabel('time')
tokens.set_ylabel('tokens')
tokens.set_title('Firing of the transitions')
tokens.legend()
invariant.step(trajectory.times, trajectory.get_values('gene_on.x') + trajectory.get_values('gene_off.x'), where='post')
invariant.step(trajectory.times, trajectory.get_values('gene_on.x'), where='post', alpha=0.6)
invariant.set_xlabel('time')
invariant.set_ylabel('gene tokens')
invariant.set_title('gene_on + gene_off stays 1')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the net keeps its place invariant with integer tokens.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(PetriNetSystem())

# The gene of the Petri net is on or off, never both, and tokens stay nonnegative integers.
trajectory = PetriNetSystem().set_params(random_state=0).prepare().simulate(horizon=_horizon(100, 0.5))
np.testing.assert_array_equal(trajectory.get_values('gene_on.x') + trajectory.get_values('gene_off.x'), 1.0)
for place in ('mRNA', 'protein'):
    tokens = trajectory.get_values(f'{place}.x')
    assert np.all(tokens >= 0)
    np.testing.assert_array_equal(tokens, np.round(tokens))
