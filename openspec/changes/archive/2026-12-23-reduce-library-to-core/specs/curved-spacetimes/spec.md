## REMOVED Requirements

### Requirement: Geodesic interactions move points along geodesics
**Reason**: `GeodesicInteraction` is code of `skcomplex.systems.physics.common.relativity`, which moves to the gallery.

**Migration**: Import `GeodesicInteraction` from the gallery module `shared.physics.relativity`.

### Requirement: Relativity systems reproduce known results
**Reason**: The relativity systems are ready-made systems, which become gallery scripts, and the catalog and the
inventory are removed.

**Migration**: The scripts `plot_schwarzschild_precession.py`, `plot_light_bending.py`, and
`plot_kerr_frame_dragging.py` of `docs/examples/physics/celestial_mechanics` and `plot_flrw_cosmology.py` and
`plot_oppenheimer_snyder_collapse.py` of `docs/examples/physics/cosmology` define these systems and assert their checks.

### Requirement: Spacetime spaces derive their curvature
**Reason**: `SpacetimeSpace` is code of `skcomplex.systems.physics.common.relativity`, which moves to the gallery, and
the extra `physics-relativity` is removed.

**Migration**: Import `SpacetimeSpace` from the gallery module `shared.physics.relativity`, and install EinsteinPy
through the `gallery` dependency group.

### Requirement: Einstein interactions solve the field equations of an ansatz
**Reason**: `EinsteinFieldEquationsInteraction` is code of `skcomplex.systems.physics.cosmology`, which moves to the
gallery.

**Migration**: The gallery scripts `docs/examples/physics/cosmology/plot_flrw_cosmology.py` and
`plot_oppenheimer_snyder_collapse.py` define the interaction and run it.

### Requirement: Spacetime spaces are continuous and check their metric
**Reason**: `SpacetimeSpace` is code of `skcomplex.systems.physics.common.relativity`, which moves to the gallery.

**Migration**: Import `SpacetimeSpace` from the gallery module `shared.physics.relativity`.

### Requirement: Einstein interactions name what they cannot reduce
**Reason**: `EinsteinFieldEquationsInteraction` is code of `skcomplex.systems.physics.cosmology`, which moves to the
gallery.

**Migration**: The gallery scripts of `docs/examples/physics/cosmology` define the interaction and its checks.
