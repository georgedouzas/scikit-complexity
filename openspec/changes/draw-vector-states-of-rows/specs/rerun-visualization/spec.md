## ADDED Requirements

### Requirement: Vector states of a row of sites are drawn as images
A one-dimensional lattice whose state holds a vector of components at every site SHALL log that state as one image,
with a column per site and a row per component, in a 2D view of its own, and SHALL log no space-time image of it.

#### Scenario: Power series automaton
- **WHEN** the power series automaton of 31 cells and order 8 runs with an image visual
- **THEN** its view is the 2D view of `cells/value`, and every frame logs an image 31 pixels wide and 8 high
