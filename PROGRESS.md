# PROGRESS.md

One short entry per phase: date, what was done, key results, open questions.

## Phase 0 — Setup and name (2026-12-24)

**Done**
- Chose the name `imageset-audit` (Python package: `imageset_audit`). It was free
  on PyPI, and a GitHub name search found no repo with it.
- Created the project structure, a Python 3.12 virtual environment, pinned
  requirements, the MIT licence, pre-commit hooks and a first small test.
- Created the public repo https://github.com/fardinabdullah/imageset-audit with
  one Issue per phase (Phase N is Issue N+1).

**Key results**
- 8 tests pass locally; CI passes on Python 3.10 and 3.12.
- The modules in `src/imageset_audit/` are placeholders. No check is built yet.

**Open questions**
- Phase 1: which datasets to use, after checking links, sizes and licences.
