## MODIFIED Requirements

### Requirement: Matrix-valued states are drawn as heat maps
`MatrixVisual`, chosen by the visual `('matrix', {})`, SHALL log a matrix-valued state or parameter as an image colored by
value, one image per frame under `<path>/<variable>`, with a fixed color range when one is given and the range of the
frame otherwise.

#### Scenario: Recurrent weights
- **WHEN** the `ElmanNetworkSystem` system with 4 hidden units streams to Rerun
- **THEN** `net/recurrence/A` is a 4 by 4 image at every frame, and its pixels change between the first and the
  last frame
