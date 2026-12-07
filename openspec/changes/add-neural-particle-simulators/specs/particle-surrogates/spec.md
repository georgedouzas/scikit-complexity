# Spec Delta

## Purpose

Lets a user learn a runnable particle system from particle trajectories, as a graph network of one step, a symplectic
Hamiltonian network, or a force-matched potential of coarse-grained beads.

## ADDED Requirements

### Requirement: Graph networks learn one-step particle updates
`identify(data, method='graph_network', method_params={'radius': ...})` SHALL train a graph network on the particle
trajectories of `data`, over the
graph of the pairs closer than `radius` at every frame, across periodic sides, to predict the acceleration of every
particle from its recent velocities, its kind, and the displacements to its neighbours, and SHALL return an
`IdentificationResult` with the training and validation errors, and the network and a rollout `forecast` in `fitted`.

#### Scenario: Dam break rollout
- **WHEN** the graph network is trained on runs of `SphDamBreakSystem` and rolled out for 20 frames from a held-out
  frame
- **THEN** the mean squared position error of the rollout is below that of particles kept at constant velocity

#### Scenario: Not a particle trajectory
- **WHEN** the data hold no particle or agent group with positions
- **THEN** `ValidationError` is raised and says that positions are needed

### Requirement: Learned graph networks are systems
The result of the method `'graph_network'` SHALL hold `system`, a system of one particle group whose update law moves every particle
by the predicted acceleration with semi-implicit Euler steps, and that system SHALL prepare and simulate, run in
`sweep`, and be read by the agent analyses like any particle system.

#### Scenario: Forecast of the system
- **WHEN** the `system` of the result is prepared and simulated from the frame the `forecast` starts at
- **THEN** its positions equal the forecast within 1e-10

### Requirement: Hamiltonian networks learn symplectic many-body laws
`identify(data, method='hamiltonian_network', method_params={'cutoff': ...})` SHALL learn the potential of a separable Hamiltonian, the kinetic energy plus
a sum of a network over the distances of the pairs within `cutoff`, by matching velocity Verlet steps to the
trajectories, with the network and the potential on a grid of distances in `fitted`.
The potential SHALL be invariant under permutations of the particles and rotations of the frame.

#### Scenario: Lennard-Jones potential recovered
- **WHEN** the network is trained on a trajectory of `LennardJonesFluidSystem`
- **THEN** the learned pair potential agrees with the Lennard-Jones potential within 5% of the well depth between
  `0.95 σ` and the cutoff

#### Scenario: Invariance
- **WHEN** the learned energy is evaluated on a configuration, on the same configuration rotated, and with its particles
  permuted
- **THEN** the three values agree within 1e-10

### Requirement: Learned Hamiltonians run symplectically
The result of the method `'hamiltonian_network'` SHALL hold `system`, a particle group with an interaction bound with `within=` whose
pair energy is the learned network called through `learned_function` of `add-learning-foundation`, so its second
derivatives of the positions are minus the gradient of the learned energy over the masses, it runs on the NumPy and JAX
backends, and the velocity Verlet and fourth-order symplectic solvers accept it as its `solver` setting.

#### Scenario: Learned pair potential on JAX
- **WHEN** the `system` of the result is prepared with the NumPy and with the JAX backend
- **THEN** both give the same accelerations within 1e-10, and the JAX run is differentiable in the weights of the
  network

#### Scenario: Bounded energy error
- **WHEN** the `system` of a network trained on a chain of masses and springs is prepared with
  `SymplecticSolver(order=2)` and simulated for 10,000 steps
- **THEN** the learned total energy stays within 1e-3 of its initial value relative to it, without drift

### Requirement: Force matching fits coarse-grained potentials
`identify(data, method='force_matching', method_params={'forces': ..., 'mapping': ...})` SHALL map the particle
positions and forces of every frame to beads,
and SHALL fit a pair potential of the beads to the mapped forces, by least squares on radial basis functions or as a
network. `fitted` SHALL hold the coefficients or the network, the potential, and the relative force error, and
`system` SHALL run the beads with the fitted potential.

#### Scenario: Identity mapping
- **WHEN** force matching runs with the identity mapping on frames and exact forces of a Lennard-Jones fluid
- **THEN** the fitted potential agrees with the Lennard-Jones potential within 2% of the well depth between `0.95 σ`
  and the cutoff

#### Scenario: Dimers to beads
- **WHEN** a fluid of dimers bound by stiff springs is mapped to the centres of mass of its dimers and force matched
- **THEN** the `system` of the result reproduces the first peak of the radial distribution of the mapped centres within
  5% of its position

#### Scenario: Mismatched forces
- **WHEN** the forces differ in shape from the positions of the data
- **THEN** `ValidationError` is raised and names both shapes
