## Why

Stochastic systems are integrated with a numerical SDE scheme, so a sample of a linear SDE such as the
Ornstein-Uhlenbeck process at a coarse time step carries the discretisation error of the scheme (#136). For the
Ornstein-Uhlenbeck process, and linear SDEs in general, the transition law is Gaussian and known exactly, so the
process can be sampled exactly at any step: `x_{n+1} = a x_n + sqrt(s2) xi_n` with `a = exp(-k dt)` and
`s2 = D (1 - a^2) / k`, for `dx = -k x dt + sqrt(2 D) dW`.

The issue's snippet, `inspect.signature(WeakeningOrnsteinUhlenbeckSystem)`, still gives on the current code
`(n_particles=200, *, k=1.0, ell=1.0, D=0.25, label='system', random_state=None, until=..., dt=..., ...,
solver=..., ...)`: the process is simulated by the stochastic solver `SDESolver`, whose schemes are Euler-Maruyama,
Heun, and Milstein, and there is no option to draw it exactly at the observation step. No solver of
`skcomplex.core.engine.solvers` samples a linear SDE exactly. `RelaxationInteraction` of `systems/general/dynamics`
writes the Ornstein-Uhlenbeck relaxation `dx = (goal - x) / time dt + sigma dW`, and `DynamicalSystem` takes a linear
rate with a noise amplitude, but both run through the same schemes. `WeakeningOrnsteinUhlenbeckSystem` itself has the
nonlinear drift `-k x / (1 + x^2 / ell^2)`, so it has no Gaussian transition and cannot be sampled exactly; the exact
sampler belongs to linear SDEs.

The issue asks for an `exact=True` option, or an `OrnsteinUhlenbeckSystem` with an exact sampler, that for a recording
step `dt` draws the states from the exact Gaussian transition, so that recorded series have no discretisation error
whatever `dt` is. Its use cases:

- Testing estimators of drift and diffusion (Kramers-Moyal coefficients, dynamic mode decomposition) at coarse
  sampling, where the estimator's own finite-`dt` bias must be separated from the integrator's error.
- Fourier and AR(1) surrogates with the exact autocorrelation `exp(-k |t|)`.
- Long stationary series of the Ornstein-Uhlenbeck process at low cost.

## What Changes

- New solver `ExactLinearSDESolver` in `skcomplex.core.engine.solvers`. For a problem whose drift is affine in the
  state, `A x + c`, with constant `A` and `c`, and whose noise amplitudes are constant, it advances each frame interval
  `h` in one step drawn from the exact Gaussian transition: mean `e^(A h) x + integral_0^h e^(A s) ds c` and
  covariance `integral_0^h e^(A s) B C B^T e^(A^T s) ds`, with the correlation `C` of the Wiener processes. For the
  Ornstein-Uhlenbeck process this is the issue's `a x_n + sqrt(s2) xi_n`. Its draws come from the run's random
  stream, so a seed gives the same run.
- The solver refuses a problem it cannot sample exactly, a drift that is not affine in the state, coefficients that
  depend on time, or noise whose amplitude depends on the state, with a `SolverError` that names the first offending
  state and suggests `SDESolver`. Events, jumps, boundaries, delays, and renewals are outside its tags, so validation
  rejects them before the run.
- New ready-made system `OrnsteinUhlenbeckSystem` in `mathematics/stochastic_processes`: `n_particles` independent
  processes `dx = -k (x - mu) dt + sqrt(2 D) dW` built on `RelaxationInteraction`, with `ExactLinearSDESolver` as its
  default solver, so that `dt` is the sampling step and nothing else.
- The solver is chosen explicitly, `solver=ExactLinearSDESolver()` or `solver='exact_linear_sde'`; the `'auto'` choice
  of stochastic systems is unchanged.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `simulation`: adds the exact sampling of linear SDEs at any step, and its refusal of problems that are not linear.
- `model-library`: adds the Ornstein-Uhlenbeck system sampled exactly.

## Impact

- Code: a new module `src/skcomplex/core/engine/solvers/_linear_sde.py`, exported from
  `skcomplex.core.engine.solvers` and registered as `'exact_linear_sde'` in `SOLVERS` of
  `src/skcomplex/core/systems/_base.py`; `OrnsteinUhlenbeckSystem` in
  `src/skcomplex/systems/mathematics/stochastic_processes/_walks.py`, exported from the subfield.
- Dependencies: none new. SciPy gives `linalg.expm` for the matrix exponential and Van Loan's block exponential, and
  NumPy draws the Gaussian increments.
- Docs: the solver section of `docs/overview/user_guide/simulate.md`, an inventory entry in
  `docs/overview/inventory.toml`, and a gallery example.
- Not breaking. Existing systems keep their solvers and their seeded trajectories.
