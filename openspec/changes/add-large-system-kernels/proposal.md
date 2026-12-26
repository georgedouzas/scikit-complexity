## Why

Huge single runs matter to the user as much as many runs: millions of agents, particles, lattice sites, network nodes,
and field cells. After `add-device-execution` the JAX backend runs whole frames on a GPU, but only for systems without
a space. Every large system of the library has one:

- Lattices, such as the Ising system and the contact process, and fields on lattices, such as Gray-Scott, read their
  neighbours through a `Neighborhood` on a `LatticeSpace`.
- Particles and flocks, such as the Lennard-Jones fluid and the Vicsek system, find their neighbours within a radius,
  in a cone, or among the nearest, which the Numba backend does with cell grids in `_numba_neighbours.py`.
- Networks, such as the quenched mean field SIS system and Kuramoto oscillators on networks, sum over the edges of
  graphs with millions of nodes.
- Agent groups whose laws are symbolic, such as a recipe like `ChoiceInteraction` without a `schedule`, compile to
  updates with random draws and neighbour reductions, which are the only way to run millions of agents, since agent
  rules `rule(agent, system)` and Mesa step agents one by one in Python.

A large run also copies its whole state to the host at every recorded frame, even when the user needs only an order
parameter. This change lowers spaces, neighbourhoods, networks, and the symbolic laws of agent groups to JAX kernels,
and keeps observables on the device.

## What Changes

- **Lattices on the device.** Reads of a `Neighborhood` on a `LatticeSpace` lower to gathers from a table of neighbour
indices, and a new loop `lattice` of the private record `_Accelerated` runs on the device, with one key per step, the
local rules and updates of whole arrays that a `DynamicLaw` states with `neighborhood` or `arrays` in `update_params`,
which `LatticeSolver` steps, and the checkerboard sweeps of a `StaticLaw` objective that `MetropolisSolver` samples
through its private `_MemberMetropolisSolver`. A local rule is any option of `DynamicLaw(update_params={'rule': ...})`,
`'table'`, `'totalistic'`, `'outer-totalistic'`, or `'linear'`, a symbolic expression, or a function.
- **Neighbour search on the device.** `Neighborhood('radius', ...)`, with its cone, and `Neighborhood('nearest', ...)`
  lower to a JAX cell list: members sorted by cell, a fixed number of slots per cell, and candidate pairs from the cells
  around each member, rebuilt every step inside the loop. A cell that overflows its slots raises `BackendError` after
  the frame, naming the setting that raises the capacity.
- **Networks and meshes as sparse sums.** `Neighborhood('adjacency', ...)` reads and reductions over edges lower to
  `jax.ops.segment_sum` over the edge lists of the space, so a network with millions of nodes runs in memory linear in
  its edges. The explicit operators of fields on a mesh, a `CellComplexSpace(points=..., cells=...)`, lower the same
  way from the sparse matrices scikit-fem assembles.
- **Symbolic agent laws.** Update laws whose values hold categorical, Bernoulli, uniform, or normal draws, written with
  `draw` and read by the engine as its private record `_Draw`, lower to draws per member, so agent groups whose laws are
  symbolic run on the device. Update laws whose value is a Python rule, `rule(agent, system)` or `rule(system)`, which
  need sequential random orders, raise `BackendError` that names symbolic update laws.
- **Reductions that stay on the device.** Observables are traced and evaluated on the device after every frame.
  `simulate` of a prepared system gains `record_states=True`. With `record_states=False` a run copies only the
  observables to the host, and experiments whose outputs are all observables set it themselves.
- **Probes.** The Ising system on a lattice of 4096 by 4096, the Vicsek system of 1000000 particles, the Lennard-Jones
  fluid of 1000000 particles, the quenched mean field SIS system on a Barabási-Albert network of 1000000 nodes, and
  Gray-Scott on a lattice of 2048 by 2048, each against the Numba backend on the same machine.

## Capabilities

### New Capabilities

- `device-kernels`: lattices, neighbour search, networks, meshes, and symbolic agent laws lowered to device kernels,
  with observables reduced on the device.

### Modified Capabilities

- `simulation`: runs that record only observables.

## Impact

- Core: new private module `engine/backends/_jax_neighbours.py`, the JAX counterpart of `_numba_neighbours.py`.
  `engine/backends/_jax.py` and `_jax_loops.py` gain the lowerings and the `lattice` loop. The private
  `_Accelerated` in `engine/problems/_problem.py` gains `lattice`. `BaseSystem.simulate` in
  `systems/_base.py`, `run_problem` in `engine/runtime/_utils.py`, and the recorder gain `record_states`.
  `LatticeSolver` and the `_MemberMetropolisSolver` of `MetropolisSolver` read the `lattice` loop when a backend fills
  it.
- Dependencies: none. The cell list is written on `jax.numpy`, after the survey in the design.
- Docs: a large systems section in the simulate page of the user guide.
- Order: after `add-device-execution`. In parallel with `add-batched-runs`. Before `add-multi-device-sharding`, which
  splits these kernels over devices.
- Drafts: `add-neural-particle-simulators` reuses the neighbour search of the Numba backend for its graph networks on
  the CPU, and its design keeps GPUs out. The JAX cell list here can serve its rollouts later without a change to it.
