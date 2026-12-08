## MODIFIED Requirements

### Requirement: Epsilon-machines of discrete series
The analysis SHALL reconstruct the ε-machine of a discrete series, with its causal states, transitions, statistical
complexity, and entropy rate. A history whose older extensions do not share its law of the next symbol does not fix
the causal state, and the machine SHALL NOT keep it as a state. Its transitions SHALL follow the longer history, and
the visits of the states SHALL be the stationary law of the machine.

#### Scenario: Golden mean process
- **WHEN** the ε-machine of a long sample of the golden mean process is reconstructed
- **THEN** it has two causal states and a statistical complexity within 0.01 of 0.918 bits

#### Scenario: Even process
- **WHEN** the ε-machine of 50,000 symbols of the even process, whose runs of 0 between two 1s have even lengths, is
  reconstructed with every longest history from 2 to 6
- **THEN** it has two causal states, a statistical complexity within 0.01 of `H(1/3)`, 0.918 bits, and an entropy rate
  within 0.01 of 2/3 bit, for every longest history

#### Scenario: Synchronizing processes keep their machines
- **WHEN** the ε-machines of fair coin flips, of the period-three sequence `0, 0, 1`, and of a two-state Markov source
  are reconstructed
- **THEN** they have one, three, and two causal states, as before
