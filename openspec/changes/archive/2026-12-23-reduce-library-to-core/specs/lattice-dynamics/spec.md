## MODIFIED Requirements

### Requirement: Relaxation records hold their profile
Every cascade record of a relaxation SHALL hold its profile, the number of active members at every round of the
relaxation in order, so that the profile has `duration` entries and sums to `size`.

#### Scenario: Profile of a sandpile avalanche
- **WHEN** a Bak-Tang-Wiesenfeld sandpile on a 20 × 20 lattice, built inline, runs 5000 grains
- **THEN** every avalanche event has a profile of `duration` positive integers whose sum is its `size`

#### Scenario: Single toppling
- **WHEN** a relaxation of the Bak-Tang-Wiesenfeld rule starts from a lattice whose only nonempty site holds 4 grains
- **THEN** its record has the size 1, the duration 1 and the profile `(1,)`

### Requirement: Update laws record events of activity
An `UpdateLaw` SHALL take an `activity`, an expression of the values of its member read at the end of every step and
at the start of the run. The run SHALL record every connected set of active member steps as one event under the label
of the law, with its start time, size, duration, area and profile, once no member of it is active.

#### Scenario: One fire through a full forest
- **WHEN** a forest fire on a 10 × 10 lattice with fixed edges and no growth or lightning, built inline, starts from
  trees on every site and one burning site in a corner
- **THEN** it records one `fire` event of size 100, duration 19, area 100 and profile `1, 2, ..., 10, 9, ..., 1`

#### Scenario: Two fires that never touch are two events
- **WHEN** a forest burns from two sites on opposite sides of an empty column
- **THEN** the run records two `fire` events whose sizes add up to the number of trees

#### Scenario: Unfinished events are left out
- **WHEN** a run ends while a site is still active
- **THEN** the event of that site is not among the events of the trajectory

### Requirement: Lattices and ball neighbourhoods
The modelling layer SHALL define lattices of any dimension with periodic, fixed, or reflecting edges, and neighbourhoods
as ordered offsets. One ball neighbourhood SHALL give the offsets within a radius under a named metric, Chebyshev,
Manhattan, or hexagonal, with the site itself left out, put first, or kept in its lexicographic place. A lattice space
SHALL name the metric of the neighbourhood agents query, and SHALL take no second name for it.

#### Scenario: Moore neighbourhood on a torus
- **WHEN** a user asks for the Chebyshev ball of radius 1 around the corner cell of a periodic 10 × 10 lattice
- **THEN** the result holds the eight cells around it, wrapping across both edges

#### Scenario: Former neighbourhoods are gone
- **WHEN** a user needs the Moore, von Neumann, box, or triangular neighbourhood, or imports `GeneratorNeighborhood`
  from `skcomplex.components.spaces`
- **THEN** the first are `Neighborhood('radius')` with the metric `'chebyshev'`, `'manhattan'`, or `'hexagonal'`, and
  the import fails with `ImportError`, since the project ships no alias for a removed class

## REMOVED Requirements

### Requirement: Region sampling copies labels between neighbouring sites
**Reason**: `RegionSamplingInteraction` is code of `skcomplex.systems.biology.physiology`, which moves to the gallery.

**Migration**: The gallery script `docs/examples/biology/physiology/plot_cellular_potts.py` defines
`RegionSamplingInteraction` and asserts its checks.

### Requirement: Region scores constrain volumes and surfaces
**Reason**: The region score is part of `RegionSamplingInteraction` of `skcomplex.systems.biology.physiology`, which
moves to the gallery.

**Migration**: The gallery script `docs/examples/biology/physiology/plot_cellular_potts.py` defines
`RegionSamplingInteraction` and asserts its checks.

### Requirement: Region scores on networks weigh contacts and volumes
**Reason**: The region score is part of `RegionSamplingInteraction` of `skcomplex.systems.biology.physiology`, which
moves to the gallery.

**Migration**: The gallery script `docs/examples/biology/physiology/plot_cellular_potts.py` defines
`RegionSamplingInteraction` and asserts its checks.
