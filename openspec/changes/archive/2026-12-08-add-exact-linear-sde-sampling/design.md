## Context

`SDESolver` in `src/skcomplex/core/engine/solvers/_sde.py` steps a compiled problem with fixed internal steps of
length `dt` and the schemes `'euler-maruyama'`, `'heun'`, and `'milstein'`. It reads the problem's `drift(t, x, p)`,
`diffusion(t, x, p)`, `noise_rows`, `noise_columns`, and `noise_blocks` with their covariance factors, and draws
increments from `random_state_`. The problem also carries `jacobian`, an exact kernel for symbolic laws. Solvers are
`Solver` subclasses that declare what they run through `SolverTags` (time, law forms, noise kinds), and validation
rejects a system whose laws fall outside the tags. See proposal.md - Why for the motivation and the reproduction.

## Goals / Non-Goals

**Goals:**
- Exact samples of every linear SDE with additive, possibly correlated or shared, noise at any recording step.
- One solver, reusable by any system: `RelaxationInteraction` with constant goal, time, and noise, `DynamicalSystem`
  with linear rates, `NetworkDynamicalSystem` with linear coupling, and the new `OrnsteinUhlenbeckSystem`.
- A clear refusal for problems that are not linear, rather than a silently wrong sample.

**Non-Goals:**
- Exact sampling of nonlinear SDEs, including `WeakeningOrnsteinUhlenbeckSystem`, or of linear SDEs with
  time-dependent coefficients or multiplicative noise (geometric Brownian motion is exact in the logarithm, which is a
  different system).
- Choosing the solver automatically for linear problems. The `'auto'` choice stays as it is.
- A Numba path. The step is a few dense matrix products per frame.

## Decisions

- **A solver, not an `exact=True` option of a system.** The exact transition is numerics the engine handles by
  type, step 2 of the placement rule, so it lives in the core and serves every linear system. An option of one
  ready-made system would duplicate it per system and could not reach `RelaxationInteraction` or `DynamicalSystem`.
  A new `method='exact'` of `SDESolver` was considered and rejected: its tags, its stepping (one step per frame, no
  internal `dt`), and its refusal rule differ from the three schemes, and `SDESolver` already documents three branches.
- **Affine check on the compiled problem.** On the first advance, the solver reads `A` from the problem's exact
  Jacobian at the initial time and state, or by central differences when the problem has none, and `c = drift(t0, 0,
  p)`. It then checks `drift(t, x, p) = A x + c` and `diffusion(t, x, p) = diffusion(t0, x0, p)` at a few seeded probe
  states and times within the run, with a relative tolerance of `1e-9`. A mismatch raises `SolverError` naming the
  first state component that differs and suggesting `SDESolver`. Alternative considered: checking the symbolic laws,
  rejected because a solver sees only the compiled problem and the check on the problem also covers callable laws.
- **Exact transition by matrix exponentials.** For a step `h`, `e^(A h)` and the integral of `e^(A s) c` come from one
  `scipy.linalg.expm` of the augmented matrix `[[A, c], [0, 0]] h`. The covariance comes from Van Loan's method: the
  exponential of `[[-A, Q], [0, A^T]] h` with `Q = B C B^T`, built from the constant amplitudes, `noise_rows`, and the
  covariance factors of `noise_blocks`, gives `e^(A h)` and the covariance as `F22^T F12`. The factor of the
  covariance, by `numpy.linalg.eigh` with negative rounding clipped to 0, so that states without noise are allowed, is
  cached by `h`, so a run with equal frames computes it once. For the Ornstein-Uhlenbeck process this reduces to the
  issue's `a = exp(-k h)` and `s2 = D (1 - a^2) / k`.
- **One step per frame interval.** `_advance(t, x, p, until)` takes the whole interval `until - t` in one draw. The
  solver keeps no internal `dt`, so the sample at the recording step is exact whatever the step.
- **Tags.** Continuous time, the law forms `'rate'` and `'noise'` only, the noise kinds `'diagonal'`, `'correlated'`,
  and `'shared'`, integer orders. Systems with events, jumps, boundaries, delays, or renewals fail validation.
- **`OrnsteinUhlenbeckSystem(BaseSystem)`** in `systems/mathematics/stochastic_processes/_walks.py`, beside
  `WeakeningOrnsteinUhlenbeckSystem`, with `n_particles=200`, `k=1.0`, `mu=0.0`, `D=0.25`, all particles starting at
  `mu`, and the default solver `ExactLinearSDESolver()`. Its `_build_system` builds a group `particles` of
  `n_particles` members and one `RelaxationInteraction` with goal `mu`, time `1 / k`, and noise `sqrt(2 D)`, read as
  parameters so `set_params` reaches them. The docstring states the exact transition and the stationary variance
  `D / k`.
- **Libraries surveyed.** SciPy has `linalg.expm` and is used. `sdeint` 0.3.0 offers Itô Euler-Maruyama and
  Stratonovich Heun only. `torchsde` and `diffrax` integrate SDEs numerically and have no exact linear transition.
  `statsmodels`' `ArmaProcess.generate_sample` draws a scalar AR(1) from its own coefficients, not the multivariate,
  correlated linear SDE of a compiled problem. So the solver is a short adapter over SciPy and NumPy in the core.
- **Placement.** `ExactLinearSDESolver` is step 2, a solver of the core named by its mathematics, cross-domain.
  `OrnsteinUhlenbeckSystem` is step 3, a recipe of one field.

## Risks / Trade-offs

- [The affine check probes points, it does not prove linearity] → The probes are seeded and spread over the state's
  scale, and a nonlinear drift fails them in practice; the docstring states the condition the user must meet.
- [Large problems make `expm` of a `2N x 2N` matrix costly] → The matrices are cached per step length, so the cost is
  once per run. Uncoupled members, as in `OrnsteinUhlenbeckSystem`, still form one dense matrix; the docstring says the
  solver suits problems of up to a few thousand components.
- [Singular `A`, such as pure Brownian motion] → The augmented exponentials need no inverse of `A`, so `A = 0` gives
  `x + c h` and covariance `Q h` exactly.
- [Trajectories differ from Euler-Maruyama for the same seed] → They are different samplers; the docs say so.

## Migration Plan

None. The solver and the system are new; no default changes.
