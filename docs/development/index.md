# Development

## Environment setup

This project uses [PDM](https://github.com/pdm-project/pdm) to manage the various dependencies. To setup the development
environment you can follow the next steps:

- Install [PDM](https://github.com/pdm-project/pdm) and [uv](https://github.com/astral-sh/uv). PDM resolves and installs
  the dependencies through uv, as `pdm.toml` sets, and stops if uv is missing.

- Fork and clone the repository.

- `pdm install` from the root of the project to install the core and the development dependencies.

- `pdm install -G all` to add every optional extra, which the documentation, the gallery, and the conventions check
  need, or `pdm install -G physics-quantum` to add one extra.

- `pdm tests` to run the fast tier, the checks and the unit tests of the core within a minute, while working on a
  change. The contributing guide describes it and `pdm tests-full`, the full run that the gate needs.
