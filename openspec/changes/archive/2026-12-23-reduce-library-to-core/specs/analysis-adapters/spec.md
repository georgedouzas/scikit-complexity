## MODIFIED Requirements

### Requirement: Every data kind has a signature analysis
The analysis layer SHALL hold one signature analysis that, called on a trajectory, runs the default analysis of each
of its data kinds and keeps their curves with axis labels, a title, and the measured values worth stating, so a gallery
example can plot it without choosing an analysis.

#### Scenario: Signatures per data kind
- **WHEN** a user runs the signature analysis on a trajectory of each data kind
- **THEN** a series gives its power spectrum with the autocorrelation time, a jump path its waiting-time distribution
  with the Fano factor, a field the structure factor of its last frame with the correlation length or the peak
  wavelength, agents the order parameter over time and the nearest-neighbour distance distribution, and a network its
  degree distribution

#### Scenario: System with several data kinds
- **WHEN** a user runs the signature analysis on an agent system on a lattice that also records reporters
- **THEN** the analysis holds one signature per data kind, in the order agents, field, series

#### Scenario: Gallery figure
- **WHEN** a gallery example plots its analysis figure without naming an analysis
- **THEN** the figure shows the signature analysis of its own run, with the labelled axes and the title the signature
  carries
