## ADDED Requirements

### Requirement: The like share reads grids with fixed edges
The like share of categorical states on a grid SHALL take whether the grid wraps, wrapping by default, and on a grid
with fixed edges SHALL count as neighbours of a cell only the occupied cells inside the grid.

#### Scenario: Fixed edges
- **WHEN** a user computes the like share of the grid `[[1, 1, 2, 2]] * 4` with diagonal neighbours and fixed edges
- **THEN** the outer columns have the share 1, the inner columns 5/8 in the two middle rows and 3/5 in the edge rows,
  and the result is their mean 0.80625 within 1e-12

#### Scenario: Wrapping by default
- **WHEN** a user computes the like share of the same grid without the setting
- **THEN** the result is 0.625, as before this change
