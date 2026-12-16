# Contributing

## Releasing

Releases are tag-driven: push a `vX.Y.Z` tag on `main` and everything
else is automatic. The package version comes from the tag
(hatch-vcs), the auto-release workflow creates the GitHub release
with generated notes, and the PyPI workflow then builds and uploads
to PyPI via trusted publishing (the one-time pending-publisher
registration for the `release` environment is documented in
`.github/workflows/pypi.yml`).
