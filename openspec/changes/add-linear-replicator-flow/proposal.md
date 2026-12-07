# Proposal

## Why

Issue #117: the equation `dx/dt = W x - (1^T W x) x`, with a matrix the user gives, is not available. The Evolution
and games chapter writes both Eigen's quasispecies with a mutation-selection matrix `W` and the catalytic network `M`
of Jain and Krishna as such a dynamical system, whose attractor is the Perron eigenvector and whose surviving species
form the autocatalytic sets, and today it builds them by hand.

What the code offers today (checked on the `development` branch after `simplify-user-specs`):

- `EigenQuasispeciesSystem(*, classes=12, u=0.3, sigma=0.5, ...)` in
  `src/skcomplex/systems/biology/evolution/_prebiotic.py` takes only the forward-mutation chain of a sharp-peak
  landscape, as a discrete map of the shares `master.x` and `k1.x` to `k<classes>.x`.
  `EigenQuasispeciesSystem(W=[[1.0, 0.05], [0.05, 0.9]])` raises `TypeError`.
- `JainKrishnaSystem(*, n_species=40, p=0.02, h=0.5, period=10, ...)` in
  `src/skcomplex/systems/biology/evolution/_networks.py` draws its own `G(n, p)` catalytic network from
  `random_state` and replaces the least populated species every `period` steps. It has no fixed-network mode.
  `JainKrishnaSystem(M=M)` raises `TypeError`.
- `ReplicatorDynamicsSystem(payoff=...)` and `ReplicatorInteraction` give `dx_i/dt = x_i (f_i - phi)`, which is
  quadratic in `x` and cannot hold the mutation terms `W_ij x_j` of a linear flow.
- The flow itself is expressible with public components: a generic `Interaction` stating
  `RateLaw(x, reduction(x, weights=W) - reduction(reduction(x, weights=W)) * x)` on a group of two members reaches
  `(0.7069, 0.2931)` at `t = 50` for the `W` of the issue, the Perron vector `(0.7071, 0.2929)`. So no core primitive
  is missing, only the ready-made system and the fixed-network option.

The issue asks for a linear replicator or quasispecies system that takes a matrix (`W` or `M`), and a fixed-network
option for `JainKrishnaSystem`.

## What Changes

- New ready-made system `LinearReplicatorSystem(matrix, *, x=None, ...)` in `biology/evolution`: the shares of a group
  `population` follow `dx/dt = W x - (1^T W x) x` for the given square matrix, with nonnegative off-diagonal entries,
  from equal shares or from `x`. With `W = Q diag(f)` it is Eigen's quasispecies of fitnesses `f` and mutation matrix
  `Q`, and with a 0 or 1 catalytic matrix it is the population dynamics of Jain and Krishna on a fixed network.
- `JainKrishnaSystem` gains `matrix`, a given catalytic matrix whose entry `(i, j)` is nonzero when species `j`
  catalyses species `i`, or `None` to draw `G(n, p)` as today, and the option `network`, `'evolving'` (default, the
  replacement of the least populated species every `period` steps) or `'fixed'`, which keeps the network and only
  iterates the populations towards its Perron eigenvector.
- A gallery example of the linear replicator flow: the quasispecies of a two-type `W` and the attractor of a fixed
  catalytic network with a two-cycle, against the Perron eigenvector.

Not breaking: the defaults of `JainKrishnaSystem` are unchanged, and `EigenQuasispeciesSystem` is unchanged.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds the linear replicator flow of a given matrix and the given, fixed catalytic network of the
  Jain-Krishna system.

## Impact

- Code: a new module `src/skcomplex/systems/biology/evolution/_linear_replicator.py`, exported from
  `skcomplex.systems.biology.evolution`, and `JainKrishnaSystem` in
  `src/skcomplex/systems/biology/evolution/_networks.py`.
- Tests: `tests/systems/biology/evolution/test_linear_replicator.py` and
  `tests/systems/biology/evolution/test_networks.py`.
- Docs: `docs/examples/biology/evolution/plot_linear_replicator.py`, a new `linear_replicator` entry and an updated
  `jain_krishna` entry in `docs/overview/inventory.toml`.
- No new dependencies.
