# Agent notes for the API guide

Follow the [documentation instructions](../AGENTS.md) and
[package-source instructions](../../src/evojump/AGENTS.md).

- Keep this folder as the Markdown entry point. Update signatures,
  defaults, and member documentation in the [Sphinx API reference](../api_reference.rst),
  which is already in the [Sphinx toctree](../index.rst).
- Read the [package exports](../../src/evojump/__init__.py) before calling
  a name a top-level import. Verify module-level members in their owning
  source and keep underscore-prefixed helpers out of the user-facing
  interface list.
- Verify packaging and console entry points in
  [pyproject.toml](../../pyproject.toml), parser behavior in
  [cli.py](../../src/evojump/cli.py), and documented behavior against
  [tests](../../tests/). Prefer current source and package metadata for
  defaults and compatibility claims.
