## MODIFIED Requirements

### Requirement: Algebraic states are determined by equations
A value that the `over` of a `StaticLaw` with a `constraint` names SHALL be an algebraic state that no law integrates
and whose value at every time is a solution of the equations it appears in. A law that integrates an algebraic state
SHALL raise a named error, and the trajectory SHALL record every algebraic state at every frame.

#### Scenario: Integrated algebraic state
- **WHEN** a `DynamicLaw` with a `rate` targets an algebraic state
- **THEN** compiling raises a named error that names the state and says that its equations determine it

#### Scenario: Recorded voltage
- **WHEN** a voltage divider of two resistors driven by a constant source runs
- **THEN** the trajectory holds the voltage of the middle node at every frame, equal to the divided source voltage

### Requirement: Connections balance flows
A connected network SHALL be written as node elements holding potentials and component interactions whose
`StaticLaw` constraints add their flows into the balance of each node they join, so the flows into every node sum to
zero. No connection class and no port SHALL be needed.

#### Scenario: Kirchhoff's current law
- **WHEN** three resistors meet at one node
- **THEN** the currents into the node sum to zero at every frame

### Requirement: Port components exert forces on Lagrangian coordinates
A `StaticLaw` whose `over` names a coordinate of an `EulerLagrangeInteraction` SHALL add its `constraint` to the
equation of that coordinate, so a component with ports drives a mechanism.

#### Scenario: Motor torque
- **WHEN** a constant voltage drives a DC motor whose torque law has the angle of an inertia with viscous friction in
  its `over`
- **THEN** the angular velocity settles at the value the motor constant, the resistance, and the friction give in
  closed form, within 1%
