"""
# Random typewriting

Miller's monkeys type at random on a typewriter with a few letters and a space bar, and every space ends a word. Long
words are exponentially rare, but there are exponentially many of them, and the two exponentials give Zipf's power
law of word frequencies without any meaning or economy in the text.
"""

# %%
# The typewriter has five letters and a space bar hit with the probability 0.2, and the monkeys type 1000 keys per
# step for 100 steps. The default blueprint shows the number of distinct words.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class TypedWordView(AgentViewProtocol, Protocol):
    """View of a typed word of the random typewriting system.

    Its states are attributes.
    """

    count: float
    length: float
    code: float


class TypedWordElement(Element):
    """Distinct word of a randomly typed text.

    It holds its number of occurrences and its number of letters.

    Args:
        label:
            The label of the word or the group.

        count:
            The number of occurrences of the word.

        length:
            The number of letters of the word.

        code:
            The word as a number, its letters `k_1, ..., k_L` from 0 read as the digits `k_i + 1` of base `letters`.

        n_members:
            The number of words, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        count: Annotated[object, NN] = 1.0,
        length: Annotated[object, NN] = 1.0,
        code: Annotated[object, NN] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.count = count
        self.length = length
        self.code = code


class TypingInteraction(Interaction):
    """Typing of Miller's monkeys.

    The keystrokes are random, on a typewriter with a number of letters and a space bar. Every keystroke hits the space
    bar with the probability `space_bar`, and otherwise one of the `letters` letters, uniformly. The space bar ends the
    word typed since the last space, a new distinct word or one more occurrence of an earlier one, and a space after a
    space types no word. A word is held as its code, its letters `k_1, ..., k_L` from 0 read as the digits `k_i + 1` of
    base `letters`, so distinct words have distinct codes.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the variable group of distinct words.

        letters:
            The number of letters of the typewriter.

        space_bar:
            The probability that a keystroke hits the space bar.

        keystrokes:
            The number of keystrokes per step.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        letters: Annotated[int, RealSet.closed_open(1, oo)] = 5,
        space_bar: Annotated[float, RealSet.open(0, 1)] = 0.2,
        keystrokes: Annotated[int, NN] = 1000,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.letters = letters
        self.space_bar = space_bar
        self.keystrokes = keystrokes

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the typing rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._type_keys)]

    def _type_keys(self, system: SystemView) -> None:
        """Type the keystrokes of one step and count the words they end.

        Args:
            system:
                The system.
        """
        storage = system.storage
        if 'words' not in storage:
            storage['words'] = {int(word.code): word for word in cast(list[TypedWordView], system.get_agents('target'))}
        words, code, length = storage['words'], storage.get('code', 0), storage.get('length', 0)
        if not isinstance(words, dict) or not isinstance(code, int) or not isinstance(length, int):
            return
        spaces = system.random_state.random(int(self.keystrokes)) < self.space_bar
        keys = system.random_state.integers(int(self.letters), size=int(self.keystrokes))
        new: dict[tuple[int, int], int] = {}
        for is_space, key in zip(spaces.tolist(), keys.tolist(), strict=True):
            if not is_space:
                code, length = code * int(self.letters) + key + 1, length + 1
                continue
            if length:
                new[code, length] = new.get((code, length), 0) + 1
            code, length = 0, 0
        storage['code'], storage['length'] = code, length
        for (word_code, word_length), count in new.items():
            word = words.get(word_code)
            if word is not None:
                word.count += count
                continue
            created = system.create('target', count=float(count), length=float(word_length), code=float(word_code))
            words[word_code] = created


class RandomTypewritingSystem(BaseSystem):
    """Miller's random typewriting.

    The random keystrokes of monkeys give Zipf's law of word frequencies. A typewriter has `letters` letters and a space
    bar hit with the probability `q = space`, and every space ends a word. A word of `L` letters has the probability
    `q ((1 - q) / letters)^L`, so its frequency falls exponentially with its length, while the number of distinct words
    of length `L` grows exponentially as `letters^L`. The two exponentials give a power law of the frequency of the word
    of rank `r`, `r^(-alpha)` with `alpha = 1 - log(1 - q) / log(letters)` (Thurner et al. 2018 section 3.3.6.2). The
    system has the variable group `words`, which starts with the first word of the text.

    Args:
        letters:
            The number of letters of the typewriter.

        space:
            The probability that a keystroke hits the space bar.

        keystrokes:
            The number of keystrokes per step.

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
        - Miller 1957
        - Thurner, Hanel, and Klimek 2018
    """

    _topics = ('agents', 'power law', 'zipf', 'language')

    def __init__(
        self,
        *,
        letters: int = 5,
        space: float = 0.2,
        keystrokes: int = 1000,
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
        self.letters = letters
        self.space = space
        self.keystrokes = keystrokes

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        code, length = 0, 0
        while length == 0 or rng.random() >= self.space:
            code, length = code * self.letters + int(rng.integers(self.letters)) + 1, length + 1
        words = TypedWordElement('words', count=1.0, length=float(length), code=float(code), n_members=1)
        typing = TypingInteraction(
            'typing',
            target='words',
            letters=self.letters,
            space_bar=self.space,
            keystrokes=self.keystrokes,
        )
        return System(self.label, elements=[words], interactions=[typing])


SYSTEM = 'random_typewriting'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = RandomTypewritingSystem(random_state=0).prepare().simulate(observers=[observer], horizon=100)

# %%
# Zipf's law from two exponentials
# --------------------------------
# The frequency of the word of rank `r` should fall as `r^(-alpha)` with `alpha = 1 - log(1 - q) / log(letters)`, about
# 1.14, in steps, one step per word length, and the mean count of a word should fall by `letters / (1 - q) = 6.25` per
# letter.

words = trajectory.get_agents('words', len(trajectory.times) - 1).values
counts = np.sort(words['count'])[::-1]
ranks = np.arange(1, counts.size + 1)
alpha = 1 - np.log(0.8) / np.log(5)
fig, (zipf, lengths) = plt.subplots(1, 2, figsize=(10, 4))
zipf.loglog(ranks, counts, '.', label='simulation')
zipf.loglog(ranks, counts[29] * (ranks / 30) ** -alpha, color='black', label=f'slope {-alpha:.2f}')
zipf.set_xlabel('rank of the word')
zipf.set_ylabel('count')
zipf.set_title('Rank-frequency')
zipf.legend()
sizes = np.arange(1, 6)
means = [words['count'][words['length'] == size].mean() for size in sizes]
lengths.semilogy(sizes, means, 'o', label='simulation')
lengths.semilogy(sizes, means[0] * 6.25 ** -(sizes - 1.0), color='black', label='factor 1 / 6.25 per letter')
lengths.set_xlabel('letters of the word')
lengths.set_ylabel('mean count')
lengths.set_title('Long words are rare')
lengths.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, a word of one more letter is `letters / (1 - q)` times rarer,
# and the rank frequencies fall with the exponent `1 - log(1 - q) / log(letters)`. The run above is the seeded run of
# 100 steps that the checks read.


def _values(trajectory: TrajectoryResult, group: str, name: str, frame: int = -1) -> npt.NDArray[np.float64]:
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(RandomTypewritingSystem(random_state=0))
counts, lengths = _values(trajectory, 'words', 'count'), _values(trajectory, 'words', 'length')
assert np.sum(lengths == 1) == 5
assert np.sum(lengths == 2) == 25
assert abs(counts[lengths == 1].mean() / counts[lengths == 2].mean() - 5 / 0.8) <= 0.1 * 5 / 0.8
ranks = np.cumsum(5.0 ** np.arange(1, 5))
mean_counts = [counts[lengths == length].mean() for length in range(1, 5)]
slope = np.polyfit(np.log(ranks[1:]), np.log(mean_counts[1:]), 1)[0]
assert abs(-slope - (1 - np.log(0.8) / np.log(5))) <= 0.1
