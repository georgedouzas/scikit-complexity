## 1. Exact linear SDE solver

- [x] 1.1 Add `ExactLinearSDESolver` in `src/skcomplex/core/engine/solvers/_linear_sde.py` with its `SolverTags`
  (continuous time, law forms `'rate'` and `'noise'`, noise `'diagonal'`, `'correlated'`, `'shared'`), export it from
  `skcomplex.core.engine.solvers`, register it as `'exact_linear_sde'` in `SOLVERS` of
  `src/skcomplex/core/systems/_base.py`, and verify that validation of a system with an event law under it reports an
  error
- [x] 1.2 Add the affine check of the compiled problem, `A` from the exact Jacobian or central differences and `c` from
  the drift at the origin, with seeded probes of the drift and the diffusion, raising `SolverError` that names the
  first differing state and suggests `SDESolver`; verify with tests in
  `tests/core/engine/solvers/test_linear_sde.py` that `WeakeningOrnsteinUhlenbeckSystem`, a rate `-x + sin(t)`, and a
  noise amplitude `0.3 x` are refused
- [x] 1.3 Add the exact step, the affine part from `scipy.linalg.expm` of the augmented matrix and the covariance by
  Van Loan's block exponential with the noise rows and the covariance factors of the noise blocks, factorized by
  `numpy.linalg.eigh` and cached per step length; verify with a test that the rotating linear flow with
  `A = [[-1, -2], [2, -1]]` and no noise matches `expm(A h) x0` within 1e-12 at `h = 0.7`
- [x] 1.4 Verify with tests that an Ornstein-Uhlenbeck relaxation with `k = 1`, `D = 0.25`, and frames every `dt = 1`
  gives, over 20000 members from 0, a variance after one frame within 3% of `D (1 - e^(-2)) / k`, and that a
  stationary series of 20000 frames has a lag-1 autocorrelation within 0.02 of `e^(-1)`, while `SDESolver` with
  `dt = 1` gives one within 0.02 of 0; and that two runs with the same seed are equal
- [x] 1.5 Verify with a test that two states driven by one shared process with unit noise and equal relaxation keep
  their initial difference times `e^(-k t)` within 1e-12, so shared and correlated noise enter the covariance
- [x] 1.6 Write the class docstring with the exact transition, the condition of linearity, the refusal, and a doctest,
  and add the solver to the solver section of `docs/overview/user_guide/simulate.md`, saying it is chosen explicitly
  and differs in its draws from `SDESolver`; verify the doctest runs and the page builds

## 2. Ornstein-Uhlenbeck system

- [x] 2.1 Add `OrnsteinUhlenbeckSystem` to `src/skcomplex/systems/mathematics/stochastic_processes/_walks.py` with
  `n_particles`, `k`, `mu`, `D`, the run settings, and the default solver `ExactLinearSDESolver()`, built from a group
  `particles` and one `RelaxationInteraction` with goal `mu`, time `1 / k`, and noise `sqrt(2 D)`; export it from the
  subfield, and verify its doctest
- [x] 2.2 Add tests in `tests/systems/mathematics/stochastic_processes/test_walks.py` that the stationary variance of
  2000 particles at `until = 50`, `dt = 5` is within 5% of `D / k`, and that the mean decays from `x0 = 1` as
  `mu + (1 - mu) e^(-k t)` within 0.02; verify they pass
- [x] 2.3 Add the inventory entry `ornstein_uhlenbeck` under `mathematics.stochastic_processes` in
  `docs/overview/inventory.toml` with its primitives `rates`, `noise`, `groups` and status `implemented`, and verify the
  inventory check passes
- [x] 2.4 Add the gallery example
  `docs/examples/mathematics/stochastic_processes/plot_ornstein_uhlenbeck.py` that compares the autocorrelation of
  series sampled at `dt = 1` by the exact solver and by Euler-Maruyama with `exp(-k |t|)`, and verify the gallery check
  passes
- [x] 2.5 Commit the solver and the system as conventional `feat` commits that reference #136, and verify
  `nox -s changelog` lists them

## 3. Verification

- [x] 3.1 Run `nox -s checks`, the tests of `tests/core/engine/solvers/` and
  `tests/systems/mathematics/stochastic_processes/`, and the strict docs build, and fix every finding
