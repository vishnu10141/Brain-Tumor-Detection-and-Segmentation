# Contributing

This is a personal research project maintained by a single developer. Contributions are welcome but should be modest in scope — documentation improvements, bug reports, and small fixes are the most useful.

---

## What I welcome

- Bug reports with a clear reproduction case
- Documentation corrections or clarifications
- Improvements to existing visualisations or chart aesthetics
- Suggestions via GitHub Issues

## What requires discussion first

- Changes to the model architecture or training code
- New feature modules — open an Issue before writing code

## Ground rules

- Do not modify model architecture files, training logic, or inference pipeline
- Do not change existing public function signatures
- Follow PEP 8; include type hints and a docstring for any new public function
- Target `main` for all pull requests

## Commit style

Prefix commits with the type of change:

```
feat:     new feature
fix:      bug fix
docs:     documentation
refactor: code restructuring without behaviour change
test:     tests
```

## Reporting bugs

Open an Issue using the Bug Report template. Include:
- Python version, OS, GPU (if applicable)
- Minimal code to reproduce the problem
- Full traceback

---

Questions? Open a GitHub Discussion rather than an Issue.
