## MODIFIED Requirements

### Requirement: Roles default from the variable and the data
A binding without a role SHALL take a default: a parameter SHALL drive, a state given at one time SHALL start, and a
state or an observable given over time SHALL compare. A value that the rules of an interaction or an agent declare in
`_reports` SHALL be an observable under the path `<owner>.<name>` that the trajectory records. `prepare` SHALL keep the
bindings it resolved, with their roles, in `bindings_`.

#### Scenario: Defaults of a forecast
- **WHEN** a system is prepared with data that holds `forcing.F` over time, `ocean.T` at time 0 and `ocean.T_obs`, an
  observable, over time
- **THEN** `bindings_` gives `forcing.F` the role drive, `ocean.T` start and `ocean.T_obs` compare

#### Scenario: Report of a market
- **WHEN** a Brock-Hommes market is prepared with data that holds `pricing.deviation`, the reported deviation of the
  price, over time
- **THEN** `bindings_` gives `pricing.deviation` the role compare, and calibration fits the market to it
