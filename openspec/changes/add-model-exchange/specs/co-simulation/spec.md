## ADDED Requirements

### Requirement: Partitions of their own compiler exchange values
A partition that a compiler of its own builds, such as an FMU, SHALL read the states of other partitions that it binds
as inputs, and a law of another partition SHALL read the states of such a partition by their dotted names. Both SHALL
hold the values of the last synchronisation point until the next one, under the Gauss-Seidel and the Jacobi schemes.

#### Scenario: Held output of an FMU
- **WHEN** an ODE law reads the output of an FMU partition that changes in the middle of a synchronisation interval
- **THEN** the ODE partition uses the value from the start of the interval until the next synchronisation point

#### Scenario: Gauss-Seidel order with an FMU
- **WHEN** a co-simulation of a native partition followed by an FMU partition uses the Gauss-Seidel scheme
- **THEN** the FMU reads the inputs the native partition already advanced to the end of the interval

#### Scenario: Jacobi order with an FMU
- **WHEN** the same co-simulation uses the Jacobi scheme
- **THEN** the FMU reads the inputs of the native partition at the start of the interval
