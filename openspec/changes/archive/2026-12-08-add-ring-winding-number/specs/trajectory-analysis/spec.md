## ADDED Requirements

### Requirement: Winding number of an angle field along a ring
`defects` SHALL give, with `kind='winding'`, the winding of an array of angles of shape `(N,)` or `(frames, N)`, read
as values on a closed ring: one value per frame, the sum of the differences of neighbouring angles, each wrapped into
`[-period/2, period/2)`, with the last angle followed by the first, divided by a whole turn `2 pi`. The default kind
`'points'` SHALL keep the point defects of two-dimensional fields unchanged.

#### Scenario: One full turn
- **WHEN** `defects(-2 * np.pi * np.arange(64) / 64, period=2 * np.pi, kind='winding')` runs
- **THEN** the windings are `[-1]`

#### Scenario: Opposite pulses
- **WHEN** a ring of 128 angles holds one pulse of winding `+1` and one of winding `-1` and its winding is read
- **THEN** the windings are `[0]`

#### Scenario: Constant field
- **WHEN** the winding of a ring of 64 equal angles is read
- **THEN** the windings are `[0]`

#### Scenario: Twisted states of a recorded run
- **WHEN** the winding of an array of shape `(3, 50)` whose rows are the twisted states `2 pi q k / 50` for `q` of 0,
  2, and -3 is read with `period=2 * np.pi`
- **THEN** the windings are `[0, 2, -3]`

#### Scenario: Axes without head and tail
- **WHEN** the winding of a ring of axes that turn by half a turn around it is read with `period=np.pi`
- **THEN** the windings are `[0.5]`, the charge `defects` gives a `+1/2` point defect

#### Scenario: Points kind unchanged
- **WHEN** `defects` reads a two-dimensional field without `kind`
- **THEN** it returns the same positions and charges as before, and empty windings

### Requirement: Winding along a contour matches the enclosed charge
The winding of the angles of a two-dimensional field read in order along a closed contour of its sites SHALL equal
the sum of the charges that `defects` gives, with the same period, for the plaquettes inside the contour.

#### Scenario: Vortex inside a square contour
- **WHEN** the angles of a periodic field with one `+1` and one `-1` vortex are read along the border of a square
  that holds only the `+1` vortex
- **THEN** the winding is `1`, and along the border of a square that holds both vortices it is `0`

### Requirement: Defects take their kind settings in kind_params
`defects` SHALL take `kind` and `kind_params`, with the setting `periodic` of `'points'` in `kind_params`, `True` by
default, and SHALL NOT take `periodic` as a keyword of its own. The kind `'winding'` SHALL take no setting.

#### Scenario: Periodic setting of the points kind
- **WHEN** `defects` reads a two-dimensional field with `kind_params={'periodic': False}`
- **THEN** it returns the positions and charges that `periodic=False` gave before this change

#### Scenario: Setting the winding kind does not read
- **WHEN** `defects(np.zeros(8), kind='winding', kind_params={'periodic': False})` runs
- **THEN** it raises an `AnalysisError` that names `periodic`

### Requirement: Invalid input to the winding kind
`defects` with `kind='winding'` SHALL raise an `AnalysisError` that names the shape for an array of more than two
dimensions or with fewer than two angles per ring, and for a period that is not positive.

#### Scenario: Three-dimensional array
- **WHEN** `defects(np.zeros((2, 3, 4)), kind='winding')` runs
- **THEN** it raises an `AnalysisError` that names the shape `(2, 3, 4)`
