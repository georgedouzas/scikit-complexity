"""Define the rewriting problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass, field

from shared.general.rewriting._patch_kernel import PatchKernel
from shared.general.rewriting._word_kernel import WordKernel
from skcomplex.core.engine.problems import BaseProblem


@dataclass(frozen=True)
class RewritingProblem(BaseProblem):
    """A problem of the rewriting form.

    It holds the compiled rewriting system of every rewritten element.

    Args:
        rewriting:
            The compiled rewriting systems of the words and patches.
    """

    rewriting: tuple[WordKernel | PatchKernel, ...] = field(default=(), repr=False)
