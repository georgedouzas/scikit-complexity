## Why

The gallery example of the power series automaton fails: its cells hold eight coefficients each, and `ImageVisual`
skips every state with components per site, so the default blueprint has no view.

## What Changes

- `ImageVisual` draws a vector state of a row of sites as one image of the sites by the components, with no
  space-time image. States with components on a grid of two or more dimensions are still left to other visuals, such
  as `AxisVisual`.

## Capabilities

### New Capabilities

### Modified Capabilities

- `rerun-visualization`: a row of sites with a vector state is drawn as an image of the sites by the components.

## Impact

`src/skcomplex/core/engine/viz/_images.py` and `tests/core/engine/viz/test_images.py`. The power series automaton
example runs again.
