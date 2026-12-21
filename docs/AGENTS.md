# Agent notes — EvoJump/docs

- This is a Sphinx `.rst` tree; navigation is driven by the toctrees in
  `index.rst`. Put new RST pages in the toctree and link Markdown repository
  guides from the documentation index. [Documentation index](README.md)
- Keep page titles and cross-references in RST conventions (`:ref:`,
  `:doc:`); the `conf.py` at this level is the single Sphinx config.
- The root README points to the package guide. The
  [manuscript guide](manuscript/README.md) covers the current methods article
  and links to the retained edition in `docs/publications/evojump-0.5.2/`,
  which includes the modular paper source and `build_paper.sh`.
- Follow the archive and release guides for historical notes and deposit
  links. [Archive guidance](archive/AGENTS.md) · [Release guidance](releases/AGENTS.md)
- Factual claims added here must trace to `src/`, `tests/`, `pyproject.toml`,
  or existing docs. If unverifiable, write "Not documented in repo — needs
  owner input" instead of inventing content.
- The [CLI parser](../src/evojump/cli.py) accepts seven `--model-type`
  choices for `analyze` and `fit`: `jump-diffusion` (default),
  `ornstein-uhlenbeck`, `geometric-jump-diffusion`, `compound-poisson`,
  `fractional-brownian`, `cir`, and `levy`. In Python,
  [`JumpRope.fit()`](../src/evojump/jumprope.py) uses `jump-diffusion` by
  default and routes unmatched model strings through the same default
  branch. The method docstring names three choices. Check the
  implementation for the full dispatch and use the [API guide](api/README.md)
  to find the package interfaces.
- Check method availability in the [analytics source](../src/evojump/analytics_engine.py)
  before documenting it.
- For local tests, use `.venv/bin/python -m pytest tests/` from the repository
  root. See the [contributor guide](contributing.rst) for the coverage gate.
