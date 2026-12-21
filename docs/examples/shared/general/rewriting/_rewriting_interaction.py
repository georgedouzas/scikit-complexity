"""Define the interaction that rewrites words and patches by given rules."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace
from typing import ClassVar

from shared.general.rewriting._errors import RewritingError
from shared.general.rewriting._production import ProductionLaw
from shared.general.rewriting._substitution import SubstitutionLaw
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw
from skcomplex.core.types import Role


class RewritingInteraction(Interaction):
    """An interaction that rewrites a word or a patch by the rules it is given.

    At every step each symbol of a word is replaced by the successor of its `ProductionLaw`, and each tile of a patch by
    the pieces of its `SubstitutionLaw`, all at once.

    Unlike a subclass of `Interaction` that sets its rules in `_prepare`, it takes fixed rules. Choose it when the rules
    read no parameters of their own, as the algae of Lindenmayer, and write a subclass for rules that do, such as the
    ratio of a Cantor set.

    It appears in many fields. The productions of an L-system grow a plant in biology, a substitution builds a fractal
    in mathematics, and the Thue-Morse word of computer science doubles at every step.

    Args:
        label:
            The name of the interaction, such as `'growth'`.

        target:
            The path of the word or patch it rewrites.

        laws:
            The productions of a word or the substitutions of a patch.

    Raises:
        RewritingError:
            A law is neither a production nor a substitution.
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (ProductionLaw, SubstitutionLaw)

    def __init__(self, label: str, *, target: Role, laws: Sequence[ProductionLaw | SubstitutionLaw] = ()) -> None:
        super().__init__(label)
        self.target = target
        self.laws = laws

    def _check(self) -> None:
        """Raise an error for a law that rewrites nothing.

        Raises:
            RewritingError:
                A law is neither a production nor a substitution.
        """
        super()._check()
        laws = self.laws if isinstance(self.laws, list | tuple) else []
        wrong = [law for law in laws if not isinstance(law, ProductionLaw | SubstitutionLaw)]
        if wrong:
            error_msg = f'{self.label!r} rewrites by {wrong[0]!r}. Give ProductionLaw or SubstitutionLaw laws.'
            raise RewritingError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the word or patch it binds.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = list(self.laws) if isinstance(self.laws, list | tuple) else []
