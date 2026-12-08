## Why

Change #81 renamed hundreds of public names, which is right before the library has users, but the API cannot keep
moving without notice. Users need to know which names are public, and how and when those names may change.

This change comes last in the agreed order (2026-12-07): after the correctness fixes #131 and #134, and after the
breaking batch #143, #128, #127, #113 and #115, so the surface it reviews and freezes is the final one. It has no
deprecation cycle, by decision of the user: while the version is below 1.0, a breaking change lands in a minor release
and is listed in the changelog, without a `FutureWarning` period.

## What Changes

- List the public surface: every name in an `__all__`, every constructor parameter, every public method and every
  result field.
- Review the list once more against the scikit-learn way, and cut or make private anything not needed before the freeze.
- Write the API policy in the docs: semantic versioning below 1.0, under which a patch release never breaks a public
  name and a minor release may, and only with an entry under "Breaking changes" in the changelog. No deprecation
  helper and no `FutureWarning` period.
- Add a convention check that every public name is documented in the API reference, and that no private name is.
- Mark the freeze in the changelog of the release that follows.

## Capabilities

### New Capabilities

- `api-stability`: a listed and documented public surface, a versioning policy without deprecation periods, and a
  convention check that the API reference matches the public names.

## Impact

`__init__.py` exports, the API reference, the contributing docs, `openspec/scripts/check_conventions.py` and the
changelog. Breaking only for names cut in the final review.
