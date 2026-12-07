## MODIFIED Requirements

### Requirement: Rewriting systems are a form
A system whose elements hold a word or a patch of tiles rewritten by productions SHALL compile to the rewriting form
with the private compiler of that form, which `simulate` chooses automatically. Each simulation step SHALL apply one
generation, every part of the structure rewritten in parallel, and every frame time of the horizon SHALL be a whole
number of generations.

#### Scenario: Generations as steps
- **WHEN** an L-system with the axiom `A` and the productions `A → AB` and `B → A` is simulated with `horizon=5`
- **THEN** it compiles to the rewriting form, the trajectory has 6 frames at times 0 to 5, and the word lengths are
  1, 2, 3, 5, 8, and 13

#### Scenario: Fractional generation
- **WHEN** a rewriting system is simulated with `horizon=[0.5, 1.0]`
- **THEN** the run raises a validation error that names the time 0.5 and asks for whole generations
