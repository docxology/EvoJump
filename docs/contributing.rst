Contributing Guide
==================

We welcome contributions to EvoJump! This guide explains how to contribute effectively to the project.

Getting Started
---------------

**Prerequisites**
  * Python 3.11 through 3.14 development environment
  * Git version control system
  * Familiarity with scientific Python ecosystem

**Development Setup**

1. **Clone the Repository**

   .. code-block:: bash

      git clone https://github.com/docxology/EvoJump.git
      cd EvoJump

2. **Create Development Environment**

   .. code-block:: bash

      # Create virtual environment
      python -m venv evojump_dev
      source evojump_dev/bin/activate  # Linux/macOS
      python -m pip install -e ".[dev]"

   On Windows PowerShell, activate the environment and install the same extra.

   .. code-block:: powershell

      python -m venv evojump_dev
      .\evojump_dev\Scripts\Activate.ps1
      python -m pip install -e ".[dev]"

3. **Verify Setup**

   .. code-block:: python

      import evojump as ej
      print(f"EvoJump version: {ej.__version__}")
      print("Development environment ready!")

Development Workflow
--------------------

**Branch Strategy**

Base a topic branch on ``main`` and open a pull request against ``main``.
Use a descriptive name such as ``feature/...`` or ``bugfix/...``.

**Creating Feature Branches**

.. code-block:: bash

   # Create and switch to feature branch
   git checkout -b feature/amazing-new-feature

   # Or for bug fixes
   git checkout -b bugfix/issue-description

**Code Style Guidelines**

Follow PEP 8 and project-specific conventions:

**Imports**
  * Standard library imports first
  * Third-party imports second
  * Local imports last
  * Group related imports together

.. code-block:: python

   # Correct import order
   import os
   import sys
   from pathlib import Path

   import numpy as np
   import pandas as pd
   import scipy.stats as stats

   from evojump.datacore import DataCore
   from evojump.jumprope import JumpRope

**Function and Variable Names**
  * Use descriptive names
  * Follow snake_case convention
  * Use ALL_CAPS for constants

.. code-block:: python

   # Good naming
   def time_span(time_points):
       return time_points[-1] - time_points[0]

   # Avoid
   def calc(x):
       return x[-1] - x[0]

**Documentation**
  * Use Google/NumPy style docstrings
  * Include parameter and return value documentation
  * Add examples for complex functions. Use the signatures in
    :doc:`api_reference` and check examples against the implementation and
    tests.

**Testing Requirements**

**Test-Driven Development**
  * Write tests before implementing features.
  * Exercise the actual implementation with real data or deterministic
    synthetic fixtures. Follow the root AGENTS.md no-mocks policy.
  * Test both success and failure cases.

For examples of numerical assertions, see
``TestReproducibility.test_same_seed_trajectories_identical`` in
``tests/test_jumprope.py``, which compares arrays produced with the same seed,
and ``TestJumpRope.test_compute_cross_sections`` in the same file, which checks
the resulting sample vector.

**Running Tests**

The tracked ``tests`` workflow runs on pull requests and pushes to ``main``.
It installs the ``test`` extra and tests Python 3.11 and 3.12 on Ubuntu.
The coverage gate runs Coverage.py directly over ``src/evojump``.

.. code-block:: bash

   # Run all tests
   pytest

   # Run with the 95% coverage gate
   MPLBACKEND=Agg coverage run --source=src/evojump -m pytest tests/ -q
   coverage report --fail-under=95

   # Run specific test file
   pytest tests/test_datacore.py

   # Run with verbose output
   pytest -v

**Code Quality Tools**

The ``dev`` extra supplies these tools for local checks.

**Linting**
  * Use flake8 for code style checking
  * Use black for code formatting
  * Use isort for import sorting

.. code-block:: bash

   # Check code style
   flake8 src/evojump/

   # Format code
   black src/evojump/

   # Sort imports
   isort src/evojump/

**Type Checking**
  * Use mypy for static type checking

.. code-block:: bash

   # Check types
   mypy src/evojump/

**Documentation**
  * Use sphinx for documentation building
  * Keep docstrings up to date

.. code-block:: bash

   # Build documentation
   sphinx-build -b html docs/ docs/_build/html

   # Check documentation links
   sphinx-build -b linkcheck docs/ docs/_build/linkcheck

Contributing Process
--------------------

**1. Choose an Issue**
  * Look for issues labeled "good first issue" or "help wanted"
  * Check existing issues for unassigned tasks
  * Create new issues for bugs or feature requests

**2. Create Feature Branch**
  * Create a descriptive branch name
  * Base your branch on ``main``

.. code-block:: bash

   git checkout main
   git pull origin main
   git checkout -b feature/your-feature-name

**3. Implement Changes**
  * Write tests first (TDD approach)
  * Implement the feature
  * Update documentation
  * Ensure all tests pass

**4. Submit Pull Request**
  * Push your branch to GitHub
  * Create a pull request against ``main``

**5. Code Review**
  * Address reviewer feedback
  * Update code as needed
  * Check the pull request’s ``tests`` workflow result

**6. Merge**
  * Resolve review and test failures before requesting a merge

Pull Request Guidelines
~~~~~~~~~~~~~~~~~~~~~~~

**PR Title**
  * Use clear, descriptive titles
  * Follow conventional commit format

.. code-block::

   # Good titles
   feat: add Bayesian analysis methods
   fix: resolve memory leak in trajectory generation
   docs: update installation guide
   test: add comprehensive test coverage

**PR Description**
  * Explain what the PR does
  * Include motivation and context
  * Reference related issues
  * Document breaking changes

**Code Changes**
  * Keep PRs focused and atomic
  * Avoid mixing multiple features in one PR
  * Ensure backward compatibility

**Documentation Updates**
  * Update docstrings for new/modified APIs
  * Add examples demonstrating new features
  * Update README and guides as needed

Types of Contributions
-----------------------

**🐛 Bug Reports**
  * Clear description of the bug
  * Steps to reproduce
  * Expected vs actual behavior
  * Environment information

**✨ Feature Requests**
  * Detailed feature description
  * Use cases and motivation
  * Proposed API design
  * Alternative solutions considered

**📚 Documentation Improvements**
  * Fix typos and grammatical errors
  * Improve clarity and examples
  * Add missing documentation
  * Update outdated information

**🧪 Test Contributions**
  * Add tests for untested functionality
  * Improve test coverage
  * Add performance benchmarks
  * Create integration tests

**🎨 Code Style Improvements**
  * Refactor for better readability
  * Optimize performance
  * Improve error handling
  * Add type hints

**🔧 Tooling and Infrastructure**
  * CI/CD improvements
  * Development tool enhancements
  * Documentation build improvements
  * Testing infrastructure

**📖 Examples and Tutorials**
  * Create new examples
  * Improve existing examples
  * Add tutorial notebooks
  * Create use case demonstrations

**🔬 Research Contributions**
  * Implement new statistical methods
  * Add novel analysis algorithms
  * Contribute domain-specific features
  * Validate methods with real data

**🌐 Community Support**
  * Answer user questions
  * Help with issue triage
  * Improve user experience
  * Build community resources

Development Best Practices
--------------------------

**Scientific Computing Standards**
  * Validate numerical algorithms with known test cases
  * Handle floating-point precision appropriately
  * Document convergence criteria and stability
  * Include references to scientific literature

**Performance Optimization**
  * Profile code before optimizing
  * Use vectorized operations when possible
  * Consider memory usage for large datasets
  * Implement efficient caching strategies

**Error Handling**
  * Provide informative error messages
  * Handle edge cases gracefully
  * Allow users to recover from errors
  * Log errors appropriately

**Backward Compatibility**
  * Maintain API compatibility when possible
  * Deprecate old interfaces before removing
  * Provide migration guides for breaking changes
  * Version APIs appropriately

**Testing Best Practices**
  * Use fixtures with known expected outputs and record seeds where useful
  * Include edge cases and error conditions
  * Test integration between modules
  * Use descriptive test names

**Documentation Standards**
  * Write comprehensive docstrings
  * Include examples for complex functions
  * Document limitations and assumptions
  * Keep documentation synchronized with code

Code Review Process
-------------------

**Reviewer Responsibilities**
  * Review code for correctness and style
  * Check test coverage and quality
  * Verify documentation completeness
  * Ensure backward compatibility

**Author Responsibilities**
  * Address all reviewer comments
  * Update code as requested
  * Check the pull request’s ``tests`` workflow result
  * Keep PR updated with ``main``

**Review Checklist**
  * [ ] Code follows style guidelines
  * [ ] Tests are comprehensive and pass
  * [ ] Documentation is complete and accurate
  * [ ] Performance impact is acceptable
  * [ ] Backward compatibility is maintained
  * [ ] New features have examples
  * [ ] Error handling is robust

**Merging Guidelines**
  * Request review once tests pass and feedback has been addressed
  * Resolve merge conflicts with ``main``

Community Guidelines
--------------------

**Be Respectful**
  * Treat all contributors with respect
  * Use inclusive language
  * Give constructive feedback
  * Acknowledge good work

**Be Collaborative**
  * Work together to solve problems
  * Share knowledge and expertise
  * Help newcomers get started
  * Build on each other's ideas

**Be Professional**
  * Use appropriate language
  * Stay on topic in discussions
  * Respect different opinions
  * Focus on technical merit

**Communication**
  * Use clear and concise language
  * Provide context for questions
  * Share relevant information
  * Respond promptly to inquiries

**Quality Standards**
  * Maintain high code quality
  * Follow established patterns
  * Write comprehensive tests
  * Keep documentation current

Getting Help
------------

**Development Questions**
  * Check existing documentation
  * Search existing GitHub issues
  * Create a new issue if needed

**Technical Issues**
  * Provide minimal reproducible example
  * Include environment information
  * Describe expected vs actual behavior
  * Reference related issues/PRs

**Community Support**
  * Use `GitHub issues <https://github.com/docxology/EvoJump/issues>`_ to
    ask a project question or report a problem.

Your contributions help make EvoJump better for everyone! Thank you for being part of the community. 🎉
