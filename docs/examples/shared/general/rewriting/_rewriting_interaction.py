"""Define the interaction that rewrites words and patches by given rules."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace
from typing import ClassVar

from shared.general.rewriting._errors import RewritingError
from shared.general.rewriting._production import Production
from shared.general.rewriting._substitution import Substitution
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.types import Role


class RewritingInteraction(Interaction):
    """An interaction that rewrites a word or a patch by the rules it is given.

    At every step each symbol of a word is replaced by the successor of its `Production`, and each tile of a patch by
    the pieces of its `Substitution`, all at once. The `rewrite` of each rule is the `update` of a `DynamicLaw` on the
    whole word or patch.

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

        rules:
            The productions of a word or the substitutions of a patch.

    Raises:
        RewritingError:
            A rule is neither a production nor a substitution.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, rules: Sequence[Production | Substitution] = ()) -> None:
        super().__init__(label)
        self.target = target
        self.rules = rules

    def _check(self) -> None:
        """Raise an error for a rule that rewrites nothing.

        Raises:
            RewritingError:
                A rule is neither a production nor a substitution.
        """
        super()._check()
        rules = self.rules if isinstance(self.rules, list | tuple) else []
        wrong = [rule for rule in rules if not isinstance(rule, Production | Substitution)]
        if wrong:
            error_msg = f'{self.label!r} rewrites by {wrong[0]!r}. Give Production or Substitution rules.'
            raise RewritingError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set one dynamic law of the whole word or patch for each rule.

        Args:
            context:
                The namespace of the word or patch it binds.
        """
        super()._prepare(context)
        rules = self.rules if isinstance(self.rules, list | tuple) else []
        self.laws_ = [DynamicLaw(target=context.target, update=rule.rewrite) for rule in rules]
