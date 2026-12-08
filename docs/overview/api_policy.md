# API policy

This page states which names of scikit-complexity are public and how they may change from one release to the next.

## The public surface

The public surface is every name that the `__all__` of a package or a public module lists, such as `stability` in
`skcomplex.core.analysis` or `LotkaVolterraSystem` in `skcomplex.systems.biology.ecology`, together with the
constructor parameters, the public methods, and the result fields of those names. The [API reference](../api/) documents
exactly these names, and a check of the repository fails when the two differ.

A name outside every `__all__` is private. That holds for every module or attribute whose name starts with an
underscore, such as `skcomplex.core.engine._enums`, and for a name that a public module defines but does not export,
such as the records that the compiler builds. A private name may change or disappear in any release without notice.

## Versioning

The library follows [semantic versioning](https://semver.org). While the version is below 1.0:

- A patch release, such as 0.10.1 after 0.10.0, never breaks a public name, parameter, method, or result field.
- A minor release, such as 0.11.0 after 0.10.0, may rename or remove one. Every such change is listed under "Breaking
  changes" in the [changelog](changelog.md) of that release.

There is no deprecation period. A renamed parameter or name raises the usual error from the release that renames it,
and no `FutureWarning` comes first. Read the "Breaking changes" of every minor release before you upgrade across it,
and pin the minor version, such as `scikit-complexity~=0.10.0`, to receive only patch releases.
