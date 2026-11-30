"""Turn flows and delays into laws and check the conserved quantities."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
import numpy as np
from sage.all__sagemath_symbolics import RR, SR, Expression
from ...components import Entry
from ...components.laws import BaseLaw, EventLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from ...components.laws._boundary import _BoundaryLaw
from ...components.laws._flow_term import FlowTermLaw
from ...components.laws.utils._delays import delay_parts
from ...components.laws.utils._draws import draws_in
from ...components.spaces._discrete_time import _DiscreteTime
from ...enums import VariableKind
from ...errors import ConservationError, LabelError, ValidationError
from ...types import Array
from .._utils import declarations_of, symbol, symbols_of
from ..enums import ReadKind
from ..problems._kernel_scope import KernelScope
from ..problems._loop_term import LoopTerm
from ..problems._reference import Reference
from ..problems._transfer_network import TransferNetwork, _CompiledDelay, _CompiledFlow, _Recorded
from ._base import BaseLowering, BasePass
from ._compilation import Compilation, _Block, _Born, _Declarations, _FlowTerm, _Record, _TransferState
from ._base import BasePass
from ._compilation import Compilation

BOUNDARY_PREFIX = '__boundary'
ENVIRONMENT = 'environment'
FLOW_TERMS = 2



class TransferLowering(BaseLowering[list[tuple[KernelScope, list[BaseLaw]]], list[tuple[KernelScope, list[BaseLaw]]]]):
    """A lowering that turns flows and delays into laws and checks what is conserved.

    A flow moves an amount from one stock to another, such as water from a faucet into a tub. This lowering turns every
    flow into the laws that remove the amount from its source and add it to its sink, and records each flow under its
    label. A later pass finishes the work: it checks that a conserved quantity changes only through flows and builds the
    network of stocks and flows of the system. The flows of a system in discrete time move their amounts once per step.
    It serves the stocks and flows of a business, the compartments of an epidemic, and the tanks of a plant.

    Read more in the user guide, under Extend the library.

    Attributes:
        quantities_:
            The quantity of every tagged state by entry name.

        born_:
            The expanded flow of every law a flow became, by the identity of the law.

        flows_:
            The expanded flows, in the order they were expanded.

        records_:
            The recorded expressions of the flows, rewritten as later steps substitute hidden states.

        delays_:
            The delays and smoothings lowered to hidden states.

        terms_:
            The flows and rates of every spec, with their sources and sinks, for the loop terms.

        claimed_:
            The path and the set index of every flow expanded by `run`, which no two flows share.

    See Also:
        ExpandFlowsPass: The pass that starts this lowering.
        LowerFlowsPass: The pass that finishes it.

    Examples:
        >>> from skcomplex.core.engine.compile._flows import TransferLowering
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.engineering.processes import BathtubSystem
        >>> compilation = PassCompiler().prepare(BathtubSystem()).compilation_
        >>> TransferLowering().prepare(compilation).quantities_
        {'tub.water': 'water'}
    """

    quantities_: dict[str, str]
    born_: dict[int, _Born]
    flows_: list[_Born]
    records_: list[_Record]
    delays_: list[_CompiledDelay]
    terms_: list[_FlowTerm]
    claimed_: set[tuple[str, int]]

    def _prepare(self, context: Compilation | None) -> None:
        """Read the quantity of every tagged state of the compilation.

        No flow is expanded yet.

        Args:
            context:
                The compilation.
        """
        super()._prepare(context)
        state = self.compilation_.transfer
        if state is None:
            self.quantities_ = self._get_quantities_of(self._get_declarations().blocks)
            self.born_, self.flows_, self.records_, self.delays_, self.terms_ = {}, [], [], [], []
            return
        self.quantities_, self.born_ = dict(state.quantities), dict(state.born)
        self.flows_, self.records_, self.delays_ = list(state.flows), list(state.records), list(state.delays)
        self.terms_ = list(state.terms)

    def _run(self, inputs: list[tuple[KernelScope, list[BaseLaw]]] | None) -> None:
        """Set the laws of every kernel spec with flows expanded into other laws.

        The flows are expanded into laws of the other kinds.

        Args:
            inputs:
                The laws of every kernel spec.

        Raises:
            LabelError:
                Two flows reported under one component share a label.

            ConservationError:
                A flow connects holders of different quantities.
        """
        self.claimed_ = set()
        self.lowered_ = [(spec, self._expand(spec, list(laws))) for spec, laws in inputs or []]

    def _get_declarations(self) -> _Declarations:
        """Return the layout of the compilation.

        An error is raised before the layout pass has run.

        Returns:
            declarations:
                The layout of the compilation.

        Raises:
            ValidationError:
                The compilation has no layout yet.
        """
        layout = self.compilation_.layout
        if layout is None:
            error_msg = 'The compilation has no layout yet. Run the layout pass before rewriting flows.'
            raise ValidationError(error_msg)
        return layout

    def _get_state(self) -> _TransferState:
        """Return the state of the lowering.

        The compilation keeps it for the pass that lowers the flows.
        """
        return _TransferState(
            self.quantities_,
            self.born_,
            tuple(self.flows_),
            tuple(self.records_),
            tuple(self.delays_),
            tuple(self.terms_),
        )

    def _replace_specs(self, specs: Mapping[int, KernelScope]) -> None:
        """Replace the kernel specs the lowering holds by new ones.

        An example is specs whose rows are settled.

        Args:
            specs:
                The new spec of every replaced spec, by the identity of the replaced spec.
        """
        state = self._get_state().get_replaced(specs)
        self.born_, self.flows_, self.records_ = dict(state.born), list(state.flows), list(state.records)
        self.terms_ = list(state.terms)

    @staticmethod
    def _get_quantities_of(blocks: Mapping[str, _Block]) -> dict[str, str]:
        """Return the quantity of every state tagged with one, by entry name."""
        quantities = {}
        for block in blocks.values():
            if block.node.is_agent:
                continue
            for variable, declaration in declarations_of(block.node.component_type, VariableKind.STATE).items():
                if declaration.quantity is not None:
                    quantities[block.entries[variable].name] = declaration.quantity
        return quantities

    def _get_quantity_of(self, target: object, spec: KernelScope) -> tuple[str, str | None]:
        """Return the state name and the quantity of a law target."""
        reference = spec.references.get(target)
        name = reference.entry.name if reference is not None else str(target)
        return name, self.quantities_.get(name)

    @staticmethod
    def _get_expected(amount: Expression) -> Expression:
        """Return an amount with every draw replaced by its mean.

        It is the amount that a flow that draws records.

        Args:
            amount:
                The amount of the flow.

        Returns:
            amount:
                The amount with every draw replaced by its mean.

        Raises:
            ValidationError:
                The amount draws from a distribution of `scipy.stats`, whose mean the record does not know.
        """
        found = draws_in(amount)
        while found:
            draw = next(item for item in found if not draws_in(list(item.arguments)))
            arguments = list(draw.arguments)
            if draw.sampled:
                error_msg = f'A flow draws {draw.call}, whose mean it cannot record. Draw a uniform or normal value.'
                raise ValidationError(error_msg)
            if draw.distribution == 'categorical':
                mean = sum(index * weight for index, weight in enumerate(arguments)) / sum(arguments)
            elif draw.distribution == 'uniform':
                mean = arguments[0] + arguments[1] / 2
            else:
                mean = arguments[0]
            amount = SR(amount).subs({draw.call: mean})
            found = draws_in(amount)
        return amount

    def _expand(self, spec: KernelScope, laws: list[BaseLaw]) -> list[BaseLaw]:
        """Return the laws of a component with flows expanded into laws of the other kinds.

        Args:
            spec:
                The kernel spec of the component.

            laws:
                The laws of the component.

        Returns:
            laws:
                The expanded laws.

        Raises:
            LabelError:
                Two flows reported under one component share a label.

            ConservationError:
                A flow connects holders of different quantities.
        """
        expanded: list[BaseLaw] = []
        labelled: dict[str, list[FlowTermLaw]] = defaultdict(list)
        for law in laws:
            if isinstance(law, FlowTermLaw):
                self._check_flow_term(law, spec)
                labelled[law.label].append(law)
            elif (
                isinstance(law, RateLaw)
                and isinstance(law.value, Expression)
                and isinstance(law._get_targets()[0], Expression)
            ):
                target, _ = self._get_quantity_of(law._get_targets()[0], spec)
                self.terms_.append(_FlowTerm(spec, 'rate', target, law.value))
            expanded.append(law)
        for label, terms in labelled.items():
            self._record_flow(spec, label, terms)
        return expanded

    @staticmethod
    def _check_flow_term(law: FlowTermLaw, spec: KernelScope) -> None:
        """Raise an error for a flow whose stock is no real scalar state.

        A stock is a real scalar state of one element or of every member of a group, and the amount of its flow is a
        number or an expression.

        Args:
            law:
                The term of the flow.

            spec:
                The kernel spec that holds the term.

        Raises:
            ValidationError:
                The stock is no state, a vector, or complex, or the amount is a function.
        """
        reference = spec.references.get(law._get_targets()[0])
        is_scalar = (
            reference is not None
            and reference.is_state
            and not reference.entry.member_shape
            and not reference.entry.is_complex
        )
        if not is_scalar or not isinstance(law.value, Expression | int | float):
            error_msg = (
                f'The flow {law.label!r} of {spec.owner} changes {law.target} by {law.value}. A flow moves an '
                'expression between real scalar stocks.'
            )
            raise ValidationError(error_msg)

    def _record_flow(self, spec: KernelScope, label: str, terms: list[FlowTermLaw]) -> None:
        """Record the terms of the flows of a spec that share a label as one flow.

        The term with the sign `-1` is on the stock the flow leaves and the term with the sign `+1` on the stock it
        enters. A flow from outside the system has only the term on the stock it enters, and a flow out of it only the
        term on the stock it leaves. The flow is reported under the element of its stocks, or under the component when
        its stocks belong to several elements, and a flow that draws reports its mean.

        Args:
            spec:
                The kernel spec that holds the terms.

            label:
                The label the terms share.

            terms:
                The terms of the flow, one or two.

        Raises:
            ValidationError:
                Two flows of one label leave or enter stocks, or move different amounts.

            ConservationError:
                The stocks hold different quantities.
        """
        names = [spec.references[term._get_targets()[0]].entry.name for term in terms]
        signs = [term.sign for term in terms]
        if len(set(signs)) < len(signs):
            error_msg = (
                f'{spec.owner} has {len(terms)} flows labelled {label!r} on {names}. A flow leaves one stock and '
                "enters one, such as RateLaw({s.alive: -1, s.dead: +1}, f, label='deaths'). Rename one."
            )
            raise ValidationError(error_msg)
        amounts = [term.sign * SR(term.value) for term in terms]
        shifted = any(term.shifted for term in terms)
        if len(amounts) == FLOW_TERMS and not shifted and not bool((amounts[0] - amounts[1]).is_trivial_zero()):
            error_msg = (
                f'The flows labelled {label!r} of {spec.owner} move {amounts[0]} out of {names[0]} and {amounts[1]} '
                f'into {names[1]}. Write one flow, such as RateLaw({{s.alive: -1, s.dead: +1}}, f, label={label!r}).'
            )
            raise ValidationError(error_msg)
        source = next((name for name, sign in zip(names, signs, strict=True) if sign < 0), None)
        sink = next((name for name, sign in zip(names, signs, strict=True) if sign > 0), None)
        amount = next((value for value, term in zip(amounts, terms, strict=True) if not term.shifted), amounts[0])
        elements = {name.rpartition('.')[0] for name in names}
        owner = next(iter(elements)) if len(elements) == 1 else spec.owner
        path = f'{owner}.{label}'
        self._claim_label(owner, label, spec.set_index)
        tags = {self.quantities_.get(name) for name in names}
        if len(tags) > 1:
            error_msg = (
                f'The flow {path} moves a quantity from {source} to {sink}, which hold different quantities '
                f'{sorted(map(str, tags))}. A flow connects stocks of one quantity.'
            )
            raise ConservationError(error_msg)
        compiled = _CompiledFlow(
            path,
            source,
            sink,
            source or ENVIRONMENT,
            sink or ENVIRONMENT,
            next(iter(tags)),
        )
        born = _Born(spec, compiled, amount, 1 if source is None else -1 if sink is None else 0)
        self.flows_.append(born)
        self.born_.update({id(term): born for term in terms})
        self.records_.append(_Record(path, self._get_expected(amount), spec))
        self.terms_.append(_FlowTerm(spec, 'flow', path, amount, source, sink))

    def _check_conserved(self, spec: KernelScope, law: BaseLaw) -> None:
        """Raise an error for a law outside flows that changes a quantity-tagged state."""
        if id(law) in self.born_:
            return
        targets: list[tuple[object, object]] = []
        if isinstance(law, RateLaw | NoiseLaw) and isinstance(law._get_targets()[0], Expression):
            targets = [(law._get_targets()[0], law.value)]
        elif isinstance(law, JumpLaw):
            targets = list(law._get_changes().items())
        elif isinstance(law, UpdateLaw) and isinstance(law._get_targets()[0], Expression):
            value = law.value
            if isinstance(value, Expression) and bool((value - law._get_targets()[0]).is_trivial_zero()):
                return
            targets = [(law._get_targets()[0], value)]
        for target, value in targets:
            name, quantity = self._get_quantity_of(target, spec)
            if quantity is not None:
                error_msg = (
                    f'A {law._get_name()} of {spec.owner} changes {name}, which holds the quantity '
                    f'{quantity!r}, by {value} outside any flow. Write the change as a flow, such as '
                    f"RateLaw({{s.{name.rpartition('.')[2]}: -1}}, f, label='outflow') for a flow out of the system."
                )
                raise ConservationError(error_msg)

    def _rewrite_to_updates(self, specs: list[tuple[KernelScope, list[BaseLaw]]]) -> None:
        """Rewrite the rate laws of flows of a discrete system as update increments.

        The increments are those of the update laws of their states.
        """
        increments: dict[tuple[object, ...], list[tuple[KernelScope, Expression, Expression]]] = defaultdict(list)
        for spec, laws in specs:
            born = [law for law in laws if id(law) in self.born_ and isinstance(law, RateLaw)]
            laws[:] = [law for law in laws if all(law is not item for item in born)]
            for law in born:
                target = SR(law._get_targets()[0])
                reference = spec.references[target]
                key: tuple[object, ...] = (reference.entry.name, reference.column)
                if reference.entry.members is not None:
                    key = (*key, spec.owner, spec.set_index)
                increments[key].append((spec, target, SR(law.value)))
        for key, items in increments.items():
            host, index = self._update_of(key, specs)
            if host is None:
                host_spec, target = items[0][0], items[0][1]
                host = next(laws for spec, laws in specs if spec is host_spec)
                value: Expression = target
                index = len(host)
                host.append(UpdateLaw(target, target, increment=True))
                found: BaseLaw = host[index]
            else:
                host_spec = next(spec for spec, laws in specs if laws is host)
                found = host[index]
                if not isinstance(found, UpdateLaw):
                    error_msg = f'The law that updates {key[0]} is a {found._get_name()}, not an UpdateLaw.'
                    raise TypeError(error_msg)
                target, value = SR(found._get_targets()[0]), SR(found.value)
            for spec, _, increment in items:
                self._merge_references(host_spec, spec, increment)
                value += increment
            host[index] = BasePass._get_replaced(found, value=value)

    def _accumulate(
        self,
        specs: list[tuple[KernelScope, list[BaseLaw]]],
        declarations: _Declarations,
        discrete: bool,
    ) -> tuple[_Declarations, dict[str, str]]:
        """Add a hidden state per quantity that accumulates its net inflow.

        The inflow comes from the environment. Returns the declarations with the hidden states, and the name of the
        hidden state of every quantity.
        """
        boundary: dict[str, list[_Born]] = defaultdict(list)
        for born in self.flows_:
            if born.sign and born.flow.quantity is not None:
                boundary[born.flow.quantity].append(born)
        laws_of = {id(spec): laws for spec, laws in specs}
        names = {}
        for quantity, items in boundary.items():
            if discrete and any(born.spec.rows > 1 for born in items):
                continue
            name = f'{BOUNDARY_PREFIX}.{quantity}'
            declarations, entry = self._declare_state(declarations, name, np.zeros(1), ())
            accumulator = symbol(f'_boundary_{re.sub(r"[^0-9A-Za-z]", "_", quantity)}')
            names[quantity] = name
            for born in items:
                self._add_reference(born.spec, accumulator, Reference(entry, True, 0, ReadKind.SINGLE))
            if discrete:
                total = sum((born.sign * born.amount for born in items), SR(0))
                for born in items[1:]:
                    self._merge_references(items[0].spec, born.spec, born.amount)
                laws_of[id(items[0].spec)].append(UpdateLaw(accumulator, accumulator + total))
                continue
            for born in items:
                self._add_boundary(laws_of[id(born.spec)], born, accumulator)
        return declarations, names

    def _add_boundary(self, laws: list[BaseLaw], born: _Born, accumulator: Expression) -> None:
        """Add the inflow of a boundary flow to the accumulator of its quantity as a rate."""
        laws.append(RateLaw(accumulator, born.sign * born.amount))

    def _expand_delays(
        self,
        spec: KernelScope,
        laws: list[BaseLaw],
        declarations: _Declarations,
        discrete: bool,
    ) -> _Declarations:
        """Replace the delays and smoothings in a spec's laws by hidden states.

        The delays and smoothings of its rate laws and records become hidden states with their own laws. Returns the
        declarations with the hidden states.
        """
        records = [record for record in self.records_ if record.spec is spec]
        counter = 0
        while True:
            values = [law.value for law in laws if isinstance(law, RateLaw)] + [record.expression for record in records]
            calls = [call for value in values for call in self._get_delay_calls(value)]
            if not calls:
                return declarations
            if discrete or spec.rows > 1:
                error_msg = (
                    f'{spec.owner} uses {calls[0]}, but delays and smoothings add hidden states to systems of rate '
                    'laws of single elements and interactions only.'
                )
                raise ValidationError(error_msg)
            call = calls[0]
            kind = str(call.operator().name())
            value, time = call.operands()
            material, order = self._get_delay_parts(kind)
            owner = re.sub(r'[^0-9A-Za-z]', '_', spec.owner)
            stages = [symbol(f'_{kind}_{counter}_{owner}_{index}') for index in range(order)]
            start = self._get_initial(value, spec, declarations)
            each = self._get_initial(SR(time), spec, declarations) / order if material else 1.0
            declarations, entry = self._declare_state(
                declarations,
                f'{spec.owner}.{kind}_{counter}',
                np.full(order, start * each),
                (order,),
            )
            references = {stage: Reference(entry, True, column, ReadKind.SINGLE) for column, stage in enumerate(stages)}
            for stage, reference in references.items():
                self._add_reference(spec, stage, reference)
            output = stages[-1] / (time / order) if material else stages[-1]
            mapping = {call: output}
            self.delays_.append(_CompiledDelay(call, output, references))
            laws[:] = [self._get_substituted_law(law, mapping) for law in laws]
            laws.extend(self._get_delay_laws(kind, stages, value, time))
            self.records_ = [
                replace(record, expression=SR(record.expression).subs(mapping)) if record.spec is spec else record
                for record in self.records_
            ]
            records = [record for record in self.records_ if record.spec is spec]
            counter += 1

    def _lower_flows(self, specs: list[tuple[KernelScope, list[BaseLaw]]]) -> TransferNetwork:
        """Check the conserved quantities and lower flows and delays in place.

        The flows and delays are lowered into the laws of every spec. Every spec that reads a hidden state, or a symbol
        of a flow it updates, is replaced by a copy with its reference in the compilation.

        Args:
            specs:
                The kernel specs with their expanded laws, which the lowering changes in place, extending the layout of
                the compilation with hidden states.

        Returns:
            transfer_network:
                The quantities, flows, records, and loop terms of the system.

        Raises:
            ConservationError:
                A law outside flows changes a state tagged with a quantity.

            ValidationError:
                A delay reads a group or belongs to a discrete system.
        """
        declarations = self._get_declarations()
        for spec, laws in specs:
            for law in laws:
                self._check_conserved(spec, law)
        declared = isinstance(self.compilation_.system.time, _DiscreteTime)
        discrete = declared or any(
            (isinstance(law, UpdateLaw) and id(law) not in self.born_)
            or (isinstance(law, FlowTermLaw) and law.increment)
            for _, laws in specs
            for law in laws
        )
        if discrete:
            self._rewrite_to_updates(specs)
        declarations, boundary = self._accumulate(specs, declarations, discrete)
        for spec, laws in specs:
            declarations = self._expand_delays(spec, laws, declarations, discrete)
        self.compilation_.layout = declarations
        self._apply_references()
        quantities: dict[str, list[str]] = defaultdict(list)
        for name, quantity in self.quantities_.items():
            quantities[quantity].append(name)
        return TransferNetwork(
            quantities={quantity: tuple(names) for quantity, names in quantities.items()},
            flows=tuple(born.flow for born in self.flows_),
            recorded=tuple(
                _Recorded(record.path, record.expression, dict(record.spec.references)) for record in self.records_
            ),
            boundary=boundary,
            terms=tuple(
                LoopTerm(term.kind, term.path, term.expression, dict(term.spec.references), term.source, term.sink)
                for term in self.terms_
            ),
            discrete=discrete,
            delays=tuple(self.delays_),
        )

    @staticmethod
    def _declare_state(
        declarations: _Declarations,
        name: str,
        initial: Array,
        shape: tuple[int, ...],
    ) -> tuple[_Declarations, Entry]:
        """Return the declarations with a real hidden state added, and its entry.

        The state is added after every state declared so far.
        """
        entry = Entry(name, declarations.ends[True], shape, RR)
        states, initial_states = (*declarations.states, entry), (*declarations.initial_states, initial)
        return replace(declarations, states=states, initial_states=initial_states), entry

    @staticmethod
    def _get_substituted(value: object, mapping: Mapping[Expression, Expression]) -> object:
        """Return a symbolic value with symbols replaced, and any other value unchanged."""
        if not mapping or not hasattr(value, 'subs'):
            return value
        return value.subs(mapping)

    @staticmethod
    def _get_substituted_law(law: BaseLaw, mapping: Mapping[Expression, Expression]) -> BaseLaw:
        """Return a law with symbols replaced by expressions.

        An example is the calls of delays replaced by their hidden states.
        """
        if not mapping:
            return law
        if isinstance(law, RateLaw | NoiseLaw | UpdateLaw | _BoundaryLaw):
            return BasePass._get_replaced(law, value=TransferLowering._get_substituted(law.value, mapping))
        if isinstance(law, JumpLaw):
            return JumpLaw(
                TransferLowering._get_substituted(law.rate, mapping),
                law.changes,
                request=law.request,
                request_params=law.request_params,
            )
        if isinstance(law, EventLaw):
            reset = (
                None
                if law.reset is None
                else {key: TransferLowering._get_substituted(item, mapping) for key, item in law.reset.items()}
            )
            return BasePass._get_replaced(law, guard=TransferLowering._get_substituted(law.guard, mapping), reset=reset)
        return law

    @staticmethod
    def _get_delay_parts(kind: str) -> tuple[bool, int]:
        """Return whether a delay function conserves its input, and its order.

        The name must be known to be a delay.
        """
        parts = delay_parts(kind)
        if parts is None:
            error_msg = f'{kind} is not a delay function.'
            raise ValidationError(error_msg)
        return parts

    @staticmethod
    def _get_delay_laws(kind: str, stages: list[Expression], value: Expression, time: Expression) -> list[BaseLaw]:
        """Return the rate laws of the hidden states of a delay or a smoothing."""
        each = time / len(stages)
        if TransferLowering._get_delay_parts(kind)[0]:
            inflows = [value, *(stage / each for stage in stages[:-1])]
            return [RateLaw(stage, inflow - stage / each) for stage, inflow in zip(stages, inflows, strict=True)]
        inputs = [value, *stages[:-1]]
        return [RateLaw(stage, (item - stage) / each) for stage, item in zip(stages, inputs, strict=True)]

    @staticmethod
    def _update_of(
        key: tuple[object, ...],
        specs: list[tuple[KernelScope, list[BaseLaw]]],
    ) -> tuple[list[BaseLaw] | None, int]:
        """Return the laws holding the update law of a state component, and its index.

        Both are `None` when there is no such law.
        """
        for spec, laws in specs:
            for index, law in enumerate(laws):
                if not isinstance(law, UpdateLaw) or not isinstance(law._get_targets()[0], Expression):
                    continue
                reference = spec.references.get(law._get_targets()[0])
                if reference is None:
                    continue
                found: tuple[object, ...] = (reference.entry.name, reference.column)
                if reference.entry.members is not None:
                    found = (*found, spec.owner, spec.set_index)
                if found == key:
                    return laws, index
        return None, 0

    def _merge_references(self, host: KernelScope, spec: KernelScope, value: Expression) -> None:
        """Add the references of an expression's symbols from one spec to another.

        The other spec lowers the expression.
        """
        for item in symbols_of([value]):
            reference = self._get_reference_of(item, spec)
            if reference is None:
                continue
            known = self._get_reference_of(item, host)
            if known is not None and known != reference:
                error_msg = (
                    f'A flow of {spec.owner} reads {item} differently from {host.owner}, which updates its state. '
                    'Declare the flow in the component that updates the state.'
                )
                raise ValidationError(error_msg)
            self._add_reference(host, item, reference)

    def _claim_label(self, owner: str, label: str, set_index: int) -> None:
        """Add the label of a flow reported under a component.

        A label the component already reports raises an error.
        """
        if (f'{owner}.{label}', set_index) in self.claimed_:
            error_msg = f'{owner} reports two flows labelled {label!r}. Rename one.'
            raise LabelError(error_msg)
        self.claimed_.add((f'{owner}.{label}', set_index))

    def _get_initial(self, item: Expression, spec: KernelScope, declarations: _Declarations) -> float:
        """Return the value of an expression of a spec's single symbols initially.

        The value is taken at the initial state and time zero.
        """
        states = np.concatenate([np.zeros(0), *declarations.initial_states])
        parameters = np.concatenate([np.zeros(0), *declarations.initial_parameters])
        values: dict[Expression, float] = {declarations.time: 0.0}
        for name in symbols_of([item]) - {declarations.time}:
            reference = self._get_reference_of(name, spec)
            if (
                reference is None
                or reference.source not in {ReadKind.SINGLE, ReadKind.MEMBER}
                or reference.entry.members
            ):
                error_msg = (
                    f'A delay of {spec.owner} reads {name}, which is not a variable of a single element or '
                    'interaction. Delays and smoothings start from the initial value of their input, read from single '
                    'elements.'
                )
                raise ValidationError(error_msg)
            vector = states if reference.is_state else parameters
            values[name] = float(vector[reference.entry.start + reference.column])
        return float(SR(item).subs(values))

    @staticmethod
    def _get_delay_calls(expression: object) -> list[Expression]:
        """Return the calls of delay functions in an expression.

        The inputs of the calls hold no other delay.
        """
        if not isinstance(expression, Expression):
            return []
        found, stack = [], [expression]
        while stack:
            item = stack.pop()
            if item.operator() is None:
                continue
            name = getattr(item.operator(), 'name', lambda: '')()
            if delay_parts(name) is not None and not TransferLowering._get_delay_calls(item.operands()[0]):
                found.append(item)
            stack.extend(item.operands())
        return found


class ExpandFlowsPass(BasePass):
    """A pass that turns the flows of components into laws of other kinds.

    A flow moves an amount from a source to a sink, such as water from a faucet into a tub, and the pass writes the laws
    that take it from the one and add it to the other.

    Read more in the user guide, under Extend the library.

    See Also:
        TransferLowering: Turns the flows into laws.
        LowerFlowsPass: Finishes the work.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.engineering.processes import BathtubSystem
        >>> compilation = PassCompiler().prepare(BathtubSystem()).compilation_
        >>> len(compilation.transfer.flows)
        2
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('collected', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('collected', 'transfer')

    def _run(self, inputs: object = None) -> None:
        """Expand the flows of the collected laws."""
        compilation = self.compilation_
        flows = TransferLowering().prepare(compilation)
        collected = Compilation._get_required(compilation.collected, 'collected')
        expanded = flows.run([(spec, laws) for spec, laws, _ in collected]).lowered_
        compilation.collected = [
            (spec, laws, block) for (spec, laws), (_, _, block) in zip(expanded, collected, strict=True)
        ]
        compilation.transfer = flows._get_state()


class LowerFlowsPass(BasePass):
    """A pass that checks the conserved quantities and builds the network of flows.

    It checks that a conserved quantity, such as the water of a tub, changes only through flows, and records the stocks,
    the flows between them, and the delays of the flows.

    Read more in the user guide, under Extend the library.

    See Also:
        ExpandFlowsPass: Turns the flows into laws.
        FlowsProblemPass: Adds the network to the problem.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.engineering.processes import BathtubSystem
        >>> compilation = PassCompiler().prepare(BathtubSystem()).compilation_
        >>> [flow.path for flow in compilation.transfer_network.flows]
        ['tub.faucet', 'tub.drain']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('lowered', 'layout', 'transfer')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('lowered', 'transfer_network')

    def _run(self, inputs: object = None) -> None:
        """Lower the flows and their delays."""
        compilation = self.compilation_
        flows = TransferLowering().prepare(compilation)
        lowered = Compilation._get_required(compilation.lowered, 'lowered')
        compilation.transfer_network = flows._lower_flows([(spec, laws) for spec, laws, _ in lowered])
