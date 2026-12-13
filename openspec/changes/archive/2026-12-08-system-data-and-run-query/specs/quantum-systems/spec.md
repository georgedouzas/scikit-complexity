## MODIFIED Requirements

### Requirement: Quantum runs use the simulation interface
A quantum system SHALL run through `simulate` like any other system, with frames at the instants of physical time its
horizon gives. Parameters SHALL change between frames through drive data. The trajectory SHALL record the expectation
observables, the energy, and the complex state at every frame.

#### Scenario: Run by name
- **WHEN** a user calls `QuantumHeisenbergSystem().prepare().simulate(horizon=np.linspace(0.0, 2.0, 21))`
- **THEN** the trajectory has 21 frames, its state at each frame is a complex vector of the system's dimension, and its
  observables hold the expectation of `S^z` of every site at every frame

#### Scenario: Quench by parameter update
- **WHEN** a user changes the anisotropy of a running spin chain through drive data that steps at time 1
- **THEN** the frames after time 1 follow the new Hamiltonian, and the energy observable jumps at that frame
