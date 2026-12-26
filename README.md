# EvoJump

EvoJump is a Python toolkit for simulating stochastic trajectories and
examining their distributions at selected times. It includes data quality
checks, trajectory models, cross-sectional statistics, and visualizations.

- [Read the package guide](docs/package-guide.md) for installation and use.
- [Browse the documentation](docs/README.md) and [Sphinx source index](docs/index.rst).
- [Build the manuscript](docs/manuscript/README.md) from local numerical fixtures.
- [Consult the released edition](https://doi.org/10.5281/zenodo.22664675).

Requires Python 3.11 through 3.14. [Release history](docs/releases/CHANGELOG.md) · [Apache License](LICENSE)

## Testing

Run the test suite with the commands recorded in [docs/verification.md](docs/verification.md).

## Citation

See [CITATION.cff](CITATION.cff) for citation metadata.

<!-- docxology-public-standard -->
## Public-repository standard

This repository follows the docxology public-repository standard
([`docs/repository-standard.md`](docs/repository-standard.md)).

- **Documentation:** [`docs/README.md`](docs/README.md) · [`docs/documentation-index.md`](docs/documentation-index.md) · [`docs/verification.md`](docs/verification.md)
- **Guides:** [`docs/guides/getting-started.md`](docs/guides/getting-started.md) · [`docs/guides/testing.md`](docs/guides/testing.md) · [`docs/guides/manuscript-rendering.md`](docs/guides/manuscript-rendering.md) · [`docs/guides/versioning-and-releases.md`](docs/guides/versioning-and-releases.md)
- **Manuscript:** [`docs/manuscript/README.md`](docs/manuscript/README.md)
- **API reference:** [`docs/api/README.md`](docs/api/README.md)
- **Tests:** `uv run --no-sync pytest tests/ -q` (see [`tests/`](tests/) and CI under [`.github/workflows/`](.github/workflows/))
- **License:** see [`LICENSE`](LICENSE)
- **Citation:** see [`CITATION.cff`](CITATION.cff) and [`CHANGELOG.md`](CHANGELOG.md)

