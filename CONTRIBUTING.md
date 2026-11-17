# Contributing to ACI Next

Thank you for considering contributing to ACI Next! This document outlines the
process for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Testing](#testing)
- [Documentation](#documentation)
- [Submitting a Pull Request](#submitting-a-pull-request)
- [Code Review](#code-review)
- [Release Process](#release-process)

## Code of Conduct

By participating in this project, you agree to treat all contributors with
respect and kindness. Harassment, discrimination, and toxic behavior will not
be tolerated.

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Git
- pip or uv
- NVIDIA GPU with CUDA (recommended for training; CPU works for testing)

### Fork and Clone

```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/notsayedarman/aci.git
cd aci

# Add the upstream remote
git remote add upstream https://github.com/notsayedarman/aci.git
```

## Development Setup

### Install in Editable Mode

```bash
pip install -e ".[dev]"
```

This installs ACI Next in editable mode along with development dependencies:
- pytest — testing
- black — code formatting
- isort — import sorting
- flake8 — linting
- mypy — type checking
- pre-commit — pre-commit hooks

### Verify Installation

```bash
# Run the test suite
pytest tests/

# Verify CLI commands work
aci-train --help
aci-infer --help
aci-download --help
aci-export --help

# Quick smoke test
PYTHONPATH=src python -c "from aci.model import ACIModel, get_config; print('OK')"
```

## Making Changes

### Branch Naming

Use descriptive branch names:

```bash
git checkout -b feature/your-feature-name
git checkout -b fix/your-bug-fix-name
git checkout -b docs/your-doc-improvement
```

### Code Style

ACI Next follows these conventions:

- **Line length**: 100 characters (see `pyproject.toml`)
- **Import sorting**: isort with black profile
- **Code formatting**: black
- **Type hints**: Required for public APIs
- **Docstrings**: Required for all public classes and functions

Run the formatters before committing:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
mypy src/
```

### Commenting Standards

Follow these rules when writing comments:

- **Explain WHY, not WHAT.** The reader can see `x = y + 1`; explain why we increment.
- **Avoid redundant comments.** If the code is self-documenting, don't comment it.
- **Document complex logic, edge cases, assumptions, APIs, and security-sensitive operations.**
- **Never leave commented-out code** unless explicitly requested.
- **Never invent functionality.** Comments must reflect actual code behavior.

Examples:

```python
# Bad: redundant
# Increment i by 1
i += 1

# Good: explains why
# Use a list instead of a set to preserve insertion order
# for deterministic replay of events.
my_list = []

# Good: explains non-obvious behavior
# Retry with exponential backoff because the external API
# intermittently returns 503 under load.
for attempt in range(3):
    ...
```

### Commit Messages

Use conventional commit format:

```
<type>: <description>

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `ci`

Examples:

```
feat: add GPU memory estimation utility

fix: correct gradient accumulation counter to prevent skipped optimizer steps

docs: add Kubernetes deployment instructions
```

## Testing

### Run the Test Suite

```bash
pytest tests/
```

### Write Tests for New Features

- Place tests in the `tests/` directory
- Test both happy paths and edge cases
- Mock external dependencies (Hugging Face, etc.)
- Keep tests fast (< 30 seconds per test where possible)

### Test Before Committing

```bash
pytest tests/ -v
```

If a test fails, fix it before submitting your PR.

## Documentation

### Update the README

If your change affects installation, usage, or configuration, update `README.md`.

### Update Docstrings

All public classes, functions, and methods must have docstrings:

```python
def my_function(param: int, option: str = "default") -> bool:
    """Brief description of what the function does.

    Args:
        param: Description of the parameter.
        option: Description of the option, defaults to "default".

    Returns:
        Description of the return value.

    Raises:
        ValueError: Description of when this is raised.
    """
```

### Add Examples

If your change adds a new capability, consider adding an example to the
README or a notebook in `examples/`.

## Submitting a Pull Request

### Before You Submit

- [ ] All tests pass (`pytest tests/`)
- [ ] Code is formatted (`black`, `isort`)
- [ ] Code passes linting (`flake8`, `mypy`)
- [ ] Documentation is updated (README, docstrings, examples)
- [ ] Commit messages follow conventional format
- [ ] Branch is up to date with `main`

### Create the Pull Request

1. Push your branch to your fork
2. Open a pull request against `main` on the `notsayedarman/aci` repository
3. Fill out the PR template completely
4. Request a review from a maintainer

### PR Review Process

1. A maintainer will review your code
2. Address any review comments
3. Once approved, a maintainer will merge your PR

## Release Process

Releases are tagged and created by maintainers. To create a release:

1. Update the version in `pyproject.toml` and `setup.py`
2. Update `CHANGELOG.md`
3. Create a git tag: `git tag v1.0.0`
4. Push the tag: `git push origin v1.0.0`
5. Create a GitHub release from the tag

## Questions?

Open an issue on GitHub or start a discussion in GitHub Discussions.
