"""Name the forms of sets of law classes and infer the form of components."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools

from ...components.laws.terms import BaseTerm, JumpTerm, NoiseTerm, RateTerm, UpdateTerm
from ...enums import FormKind
from ._laws import LocalRuleLaw, _ArrayUpdateLaw, _RelaxationLaw, _RenewalLaw, _RuleLaw, _SampleLaw

LATTICE_LAWS: tuple[type, ...] = (LocalRuleLaw, _ArrayUpdateLaw, _RelaxationLaw)
STEPWISE_FORMS: dict[frozenset[type[BaseTerm]], FormKind] = {
    frozenset({_RenewalLaw}): FormKind.RENEWAL,
    frozenset({_RuleLaw}): FormKind.AGENT,
    frozenset({_SampleLaw}): FormKind.MONTE_CARLO,
    **{
        frozenset(kinds): FormKind.LATTICE
        for count in range(1, len(LATTICE_LAWS) + 1)
        for kinds in itertools.combinations(LATTICE_LAWS, count)
    },
}
FORMS: dict[frozenset[type[BaseTerm]], FormKind] = {
    frozenset(): FormKind.ODE,
    frozenset({RateTerm}): FormKind.ODE,
    frozenset({NoiseTerm}): FormKind.SDE,
    frozenset({RateTerm, NoiseTerm}): FormKind.SDE,
    frozenset({JumpTerm}): FormKind.JUMP,
    frozenset({UpdateTerm}): FormKind.DISCRETE,
    **STEPWISE_FORMS,
}
COMBINED: dict[type[BaseTerm], frozenset[type[BaseTerm]]] = {_RenewalLaw: frozenset({RateTerm, NoiseTerm})}
