# EvoJump documentation (Sphinx)

Sphinx sources for the EvoJump documentation (built from this directory —
there is no hosted Read the Docs project; the repository `docs/` tree is the
published documentation). EvoJump is a framework for
evolutionary ontogenetic analysis treating development as a "cross-sectional
laser" sweep of phenotypic distributions — see root `README.md`.

## Files

| File | Contents |
|---|---|
| `index.rst` | Landing page and toctree |
| `installation.rst`, `quickstart.rst` | Getting started |
| `examples.rst`, `advanced_usage.rst`, `advanced_methods.rst` | Usage guides |
| [API guide](api/README.md) | Package interfaces, source links, and Sphinx reference |
| [`api_reference.rst`](api_reference.rst) | Detailed Sphinx API reference |
| `architecture.rst` | System architecture |
| `troubleshooting.rst` | Troubleshooting |
| `contributing.rst`, `changelog.rst` | Contribution and change notes |
| `conf.py` | Sphinx configuration |

## Building

The root `pyproject.toml` declares the package and its dev dependencies
(including pytest). Build the Sphinx docs with `sphinx-build` against this
directory (conf.py is the config); test the package with `pytest tests/`.
## Manuscripts and releases

- Replay the current methods article and its seeded numerical fixture. [Current manuscript](manuscript/README.md)
- Find retained editions, native build instructions, and the versioned deposit. [Publication index](publications/README.md)
- Trace the earlier manuscript layout. [Manuscript archive](archive/README.md)
- Find the versioned deposit, changelog, and current installation route. [Release records](releases/README.md)

## Repository standard and navigation

- [documentation-index.md](documentation-index.md) — complete index of repository and standard documents
- [repository-standard.md](repository-standard.md) — docxology public-repository standard followed here
- [verification.md](verification.md) — reproducible verification commands and scope
- [guides/getting-started.md](guides/getting-started.md) · [guides/testing.md](guides/testing.md) · [guides/manuscript-rendering.md](guides/manuscript-rendering.md) · [guides/versioning-and-releases.md](guides/versioning-and-releases.md)
- [manuscript/README.md](manuscript/README.md) — manuscript sources and build/validation notes
- [api/README.md](api/README.md) — API reference index
