## What this changes

<!-- One or two sentences. Link the issue with "closes #N". -->

## How it was checked

- [ ] `pytest --cov` passes and coverage meets the gate
- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `mypy` passes
- [ ] `zensical build` passes, if docs or docstrings changed
- [ ] Benchmarks compared against `main`, if a solver or numerical routine changed
- [ ] Tests cover batch shapes, both float dtypes, and CPU and CUDA where they apply
