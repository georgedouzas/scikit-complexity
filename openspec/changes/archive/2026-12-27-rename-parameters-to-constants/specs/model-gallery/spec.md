## MODIFIED Requirements

### Requirement: Screenshots are the gallery thumbnails
Every example SHALL produce exactly one Rerun screenshot, which its Rerun scraper returns as the first image of the
example, before any analysis figure, so that `mkdocs-gallery` makes it the example's thumbnail in the gallery grid. The
screenshot SHALL show the system's primary view alone, at the aspect ratio of the gallery's `thumbnail_size`, and read
at the size the gallery displays it.

#### Scenario: Thumbnail in the gallery grid
- **WHEN** a user opens the gallery index of `chemistry/pattern_formation`
- **THEN** the Gray-Scott thumbnail is the Rerun image of its `v` field at the last frame, with spots, filling the
  thumbnail at the 10:7 ratio of the configured `thumbnail_size` of 400x280

#### Scenario: Primary view of a time series system
- **WHEN** the `LotkaVolterraSystem` thumbnail is captured
- **THEN** it shows one time series view of the prey and predator populations, with no constant views and no panels

#### Scenario: No placeholder thumbnails
- **WHEN** the gallery is built
- **THEN** no example's thumbnail is the `mkdocs-gallery` placeholder image, and the build fails and names any example
  whose scraper returned no image
