## MODIFIED Requirements

### Requirement: Static systems compile to the static form
A system under static time, which its laws imply when they are only constraints and objectives, whose laws are
`ConstraintLaw`s with a target and no time derivative SHALL compile to the form `FormKind.STATIC` and run on
`RootSolver`, which solves the equations once and gives one frame. A target on a group SHALL give one unknown per
member, and the equations of one target from several elements and interactions SHALL add.

#### Scenario: Survival at a dose
- **WHEN** a `ConstraintLaw` with target `S` reads `S == exp(-alpha*D - beta*D**2)` with `alpha = 0.3`, `beta = 0.03`,
  and `D = 2`, in a system under static time
- **THEN** the one frame holds `S = exp(-0.72)` within 1e-12

#### Scenario: Static system without equations
- **WHEN** a system under static time holds a group of quenched states and no laws, and runs with an observable of
  their total
- **THEN** the trajectory has one frame holding the initial states and the observable

### Requirement: Static equations name their targets
`PassCompiler` SHALL report, with the code `equation-target`, an equation under static time that names no target or
names a target that is not a state of the system, with the path of the law. A law that does not run under static time
SHALL keep its `law-time` issue.

#### Scenario: Target that is not a state
- **WHEN** an equation under static time names the target `z`, which no element declares
- **THEN** the report holds an issue with the code `equation-target` that names the law and `z`

#### Scenario: Rate law under static time
- **WHEN** a system under static time holds a rate law
- **THEN** the report holds an issue with the code `law-time` that names the rate law
