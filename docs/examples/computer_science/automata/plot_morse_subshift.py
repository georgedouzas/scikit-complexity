"""
# Morse subshift

The Thue-Morse substitution `0 → 01`, `1 → 10` rewrites the word `0`, and generation `n` is the prefix
`T(0) ... T(2^n - 1)` of the Thue-Morse sequence, whose term `T(k)` is the parity of the ones in the binary expansion
of `k`. The orbit closure of the sequence under the shift is the Morse subshift, an infinite minimal subshift that is
not sofic, whose words are the factors of the generations.
"""

# %%
# The word doubles at every generation, as the length shows.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.rewriting import ProductionLaw, RewritingInteraction, WordElement
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class MorseSubshiftSystem(BaseSystem):
    """The Thue-Morse substitution `0 → 01`, `1 → 10`.

    Its words make the language of the Morse subshift. Generation `n` from `0` is the prefix `T(0) ... T(2^n - 1)` of
    the Thue-Morse sequence, and the Morse subshift is the orbit closure under the shift of the configuration
    `x(n) = T(n)` for `n >= 0` and `T(-n - 1)` for `n < 0`, an infinite minimal subshift that is not sofic, with zero
    entropy (Ceccherini-Silberstein and Coornaert 2023, Exercises 3.51 and 3.52). Its words of every length are the
    factors of the generations, which number at most a multiple of their length. The system has the word `morse` and its
    length `morse.size`.

    Args:
        axiom:
            The word at generation 0, `0` for the Thue-Morse sequence and `1` for its mirror.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('subshift', 'Thue-Morse', 'substitution', 'minimal', 'rewriting system')

    def __init__(
        self,
        *,
        axiom: str = '0',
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
        self.axiom = axiom

    def _build_system(self) -> System:
        """Return the system of the word and its substitution."""
        return System(
            self.label,
            elements=[WordElement('morse', axiom=self.axiom, alphabet='01')],
            interactions=[
                RewritingInteraction(
                    'doubling',
                    target='morse',
                    laws=[ProductionLaw('0', '01'), ProductionLaw('1', '10')],
                ),
            ],
        )


SYSTEM = 'morse_subshift'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = MorseSubshiftSystem().prepare().simulate(observers=[observer], horizon=12)

# %%
# Factor complexity
# -----------------
# The last word should match the parities of the binary expansions. A minimal subshift of zero entropy has few
# factors: the number of distinct words of length `m` in the Thue-Morse sequence stays below `10 m / 3`, far below the
# `2^m` of the full shift, so the entropy `log p(m) / m` falls to 0.

word = ''.join(str(code) for code in trajectory.get_structure('morse', 12).codes)
parities = ''.join(str(bin(k).count('1') % 2) for k in range(len(word)))
lengths = np.arange(1, 40)
factors = np.array([len({word[start : start + m] for start in range(len(word) - m + 1)}) for m in lengths])
fig, (complexity, entropy) = plt.subplots(1, 2, figsize=(10, 4))
complexity.plot(lengths, factors, 'o', label='words of length m')
complexity.plot(lengths, 10 * lengths / 3, '--', color='black', label='10 m / 3')
complexity.set_xlabel('m')
complexity.set_title(f'Generation 12 is the Thue-Morse prefix: {word == parities}')
complexity.legend()
entropy.plot(lengths, np.log2(factors) / lengths, 'o-')
entropy.set_xlabel('m')
entropy.set_ylabel('log2 p(m) / m')
entropy.set_title('Entropy of the Morse subshift tends to 0')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and generation `n` is the prefix `T(0) ... T(2^n - 1)` of the
# Thue-Morse word, the parity of the ones of every binary expansion.

check_system(MorseSubshiftSystem())
trajectory = MorseSubshiftSystem().prepare().simulate(horizon=8)
assert trajectory.get_values('morse.size').tolist() == [2.0**n for n in range(9)]
word = ''.join(str(code) for code in trajectory.get_structure('morse', 8).codes)
assert word == ''.join(str(bin(k).count('1') % 2) for k in range(256))
