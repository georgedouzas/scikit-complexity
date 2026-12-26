# molecular-structures Specification

## Purpose

Lets a user sample sequences and chains held as lattice rows by Monte Carlo with a score of a whole row, replay an
ensemble one member per step, and measure the geometry of point chains. The biological pieces live in
`skcomplex.systems.biology`.

## Requirements

### Requirement: Sampling accepts an infinite intensity
The intensity of a sampled `StaticLaw` objective SHALL take an infinite value, the zero temperature of the sampling
interactions of physics, at which the Metropolis rule of `MetropolisSolver` accepts a move only when the objective does
not grow.

#### Scenario: Zero temperature on a local energy
- **WHEN** an Ising energy on a lattice is sampled at temperature zero
- **THEN** the total energy never increases from one frame to the next

### Requirement: Drives read the step they run in
A `DynamicLaw` with `update_params={'arrays': True}` SHALL pass the time of the step to an `update` function that
names `time` in its signature, so an array update can set a state to member `k` of an ensemble at step `k`.

#### Scenario: Replay of an ensemble
- **WHEN** an array update sets the positions of a 20-site chain to member `min(time, 37)` of an ensemble of 38
  members, and the system runs to time 40
- **THEN** the positions at frame 10 are member 10, and the positions at frame 40 are member 37

### Requirement: Chain geometry is analysed
`chain_shape` SHALL give, per frame of a group's positions, the radius of gyration, the end-to-end distance, and the
root mean square deviation from a reference after optimal superposition.

#### Scenario: Freely rotating chain
- **WHEN** `chain_shape(positions, kind='end-to-end')` reads an ensemble of 2000 chains of 200 points with bond length 1, bond
  angle 112°, and uniform dihedral angles
- **THEN** the mean squared end-to-end distance matches `n b² (1 + cos θ) / (1 − cos θ)`, with `θ` the supplement of the
  bond angle, within 5%

#### Scenario: Superposition
- **WHEN** `chain_shape(positions, kind='rmsd')` compares a conformation rotated and translated by a random rigid motion with the
  original
- **THEN** the deviation is below 1e-6

### Requirement: Missing extras raise a named error
`skcomplex.errors` SHALL define `MissingExtraError`, which a system raises when an optional extra it needs is not
installed, naming the system, the extra, and the install command. The default install SHALL NOT import Biopython,
ViennaRNA, or MDTraj.

#### Scenario: Default install stays importable
- **WHEN** the package is imported without the extras
- **THEN** no module of Biopython, ViennaRNA, or MDTraj is imported

### Requirement: The core stays free of molecular biology
`skcomplex.components`, `skcomplex.engine`, and `skcomplex.analysis` SHALL export no structure, RNA, hydrophobicity,
genotype, or protein name, and SHALL import neither Biopython, ViennaRNA, nor MDTraj.

#### Scenario: Field-term and import contracts
- **WHEN** the field-term test and the import contracts run after this change
- **THEN** both pass, and the biological pieces import from the gallery package `shared.biology`
