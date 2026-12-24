# Contributing to MeanFlux

Thank you for your interest in MeanFlux. Bug fixes, documentation, tests,
performance work and new solvers are all welcome.

## Quick start

MeanFlux needs Python 3.11 or newer. Clone your fork, create a virtual
environment, install PyTorch, then install the package in editable mode.

```powershell
git clone https://github.com/<your-github-username>/meanflux.git
cd meanflux
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[dev,docs]"
pre-commit install
```

The `cu132` index gives a CUDA 13.2 build. The selector at
<https://pytorch.org/get-started/locally/> lists the command for other CUDA
versions and for a CPU-only build.

## Development workflow

1. Comment on the issue you want to take, so that two people do not work on
   the same thing.
2. Create a short-lived branch from an up-to-date `main`.
3. Make the change, with tests.
4. Run the checks below.
5. Commit with a [Conventional Commits](https://www.conventionalcommits.org/)
   message, for example `feat(numerics): add batched tridiagonal solve`.
6. Open a pull request that links the issue.

```bash
pytest --cov                  # tests and the coverage gate
ruff check . && ruff format --check .
mypy
python -m tools.figures       # data of the site figures, when docs changed
zensical build --clean        # when docs or docstrings changed
```

Tests marked `gpu` run only when a CUDA device is present. The hosted CI
runners have none, so please run `pytest -m gpu` locally if your change
touches tensor code and you have a GPU.

CI computes the figures and builds the site with the `docs` extra only, as
the deployment from `main` does. A figure, and every function of `tests/`
that it calls, may therefore use PyTorch, MeanFlux and the standard library,
but no package of the `dev` extra.

## Design rules

These rules keep the library fast and easy to extend. Several of them are
checked by the linter or by `tests/test_architecture.py`.

- `torch` is the only runtime dependency. An optional integration is
  imported inside the function that needs it and raises an `ImportError`
  that names the extra to install.
- Every routine accepts leading batch dimensions and returns tensors on the
  device and with the dtype of its inputs. Nothing changes a global PyTorch
  default.
- No Python loop over nodes or scenarios. A loop over time steps or over
  the levels of an algorithm is fine when its length follows from tensor
  shapes and each iteration works on the whole batch at once. The one
  exception is the loop over chunks of a solver, which the caller turns
  on with `chunk_size` to bound memory, and in which each iteration solves
  a whole chunk.
- No `.item()`, `.cpu()`, or Python `if` on a tensor value inside a solver
  iteration, because each of them forces the device to synchronise with
  the host. `tests/conftest.py` provides `host_sync_counter` to check this.
- A GPU solve of a few hundred systems is bound by the number of kernels
  it launches, so count the tensor operations of a routine and pin them
  in a test. `tests/conftest.py` provides `operation_counter` for this.
  The count is fixed by the shapes, which a wall-clock time is not. The
  one exception is the tridiagonal solver, which picks its reduction levels
  from the number of systems and of CPU threads, so compare counts between
  equal shapes only, and never as a ratio between two batch sizes.
- When the fastest algorithm depends on the batch size or the device,
  choose it from shapes and device properties, never from tensor values.
- Inheritance follows PyTorch. A class that holds a tensor or defines a
  tensor computation is a `torch.nn.Module` and implements `forward`. A
  value object without tensors, such as `Grid`, and a result record is a
  frozen dataclass. A public class is one or the other, which
  `tests/test_architecture.py` checks. Functions stay functions, as in
  `torch.linalg` and `torch.nn.functional`.
- In a module, a fixed tensor is a buffer and a calibrated one is an
  `nn.Parameter`. Each tensor is registered by one module only, so that
  `.to()` never leaves two copies behind.
- The `forward` of a module writes no buffer, parameter or attribute,
  neither its own nor those of a module or tensor it is given, so a solve
  leaves its problem as it was. A warm start is passed in with the
  problem, as its `density_guess`.
- A new module class gets an entry in `module_db` of
  `tests/test_modules.py`, with inputs where every coefficient is an
  `nn.Parameter`. The shared tests then check that `forward` runs after
  `.to()` on the new device and dtype, and that the gradient of the output
  reaches every parameter.
- Modules live at `meanflux/<area>/<module>.py`, and each one has a test
  file at `tests/<area>/test_<module>.py`.
- The finite-difference solver is the reference. A new solver is tested
  against it, and a new numerical routine is tested against a closed-form
  solution or a dense linear-algebra reference in `tests/oracles.py`.
- Mass conservation, non-negativity of the density and monotonicity of the
  scheme are tested as invariants, not assumed. The properties of the
  solvers in `tests/solvers/test_properties.py` are Hypothesis tests that
  also replay the named games of `tests/instances.py`. A new solver joins
  `SOLVERS` there, and a game that breaks a solver joins `INSTANCES`.
- A solver step reads no host value and has no Python branch on tensor
  values, so a solve with a fixed number of iterations can be captured in
  a CUDA graph. A GPU test captures it with `tools.cuda_graphs.capture`,
  changes the data in place, and compares the replay with the eager solve
  run under `as_if_captured`, which must agree bit for bit. A solver that
  captures its own blocks of iterations (`cuda_graph=True`) does it with
  `capture_block` of `meanflux/core/_cuda_graphs.py` and is compared with
  its eager solve in the same way. Code that runs on a GPU only is not
  covered on the hosted runners, so run the suite once with
  `CUDA_VISIBLE_DEVICES=-1` and read its coverage before a pull request.
- The peak memory of a solver is pinned in trajectories with
  `tools.operations.MemoryRecorder`, which counts the storage of the
  tensors a block allocates on any device, also inside the transforms of
  `torch.func`, so the budget holds on the CPU runners of CI. A GPU test
  checks that it agrees with `torch.cuda.max_memory_allocated`.

## Naming

Names follow the conventions of PyTorch and of the scientific Python
libraries, so that the interface reads as familiar. Part of this is checked
by the linter and by `tests/test_architecture.py`.

| Object | Convention | Example |
| --- | --- | --- |
| Module | lowercase snake_case noun, one concept per module | `tridiagonal.py` |
| Class | CapWords noun, with the concept as the suffix | `OrderRateHamiltonian` |
| Abstract base class | the bare concept, inheriting `nn.Module` and `ABC` | `Hamiltonian`, `Solver` |
| Problem, result, solver | one shared stem | `<Stem>Problem`, `<Stem>Result`, `<Stem>Solver` |
| Function that acts | `verb_object`, as in `torch.linalg` | `solve_tridiagonal` |
| Function that returns a quantity | noun phrase | `stockout_probability` |
| Argument | full descriptive word | `diagonal`, `rhs`, `max_iter`, `tol` |
| Private name | leading underscore | `_reduce`, `_version.py` |
| Test | `test_` and the behaviour in plain words | `test_batched_solve_equals_looped_solves` |

- A solver is run with `solver.solve(problem)`, which is the same call as
  `solver(problem)`. The package root holds no workflow function.
- A name is public only when it is listed in the `__all__` of its module.
  The subpackage re-exports it, and everything else starts with an
  underscore.
- Use one term per concept across code, docstrings and docs, and prefer the
  term of the cited literature. Reuse the argument names of PyTorch
  (`dim`, `dtype`, `device`, `generator`) where they apply.
- Modules named `utils`, `helpers`, `misc` or `common` are not accepted.
- A module never exports a name equal to its own. It is named after the
  concept it holds, as `quadrature.py` holds `midpoint`, because the
  subpackage would otherwise bind one attribute to both the function and
  the module.

## Code style

- Type hints on every function. `mypy` runs in strict mode on the package
  and the tests.
- Google-style docstrings. Mathematics is standard LaTeX, `$...$` inline
  and `$$...$$` for display, and a docstring that contains a backslash is a
  raw string.
- Comments only where the numerical logic is not obvious from the code.
- Keep the diff to what the issue asks for. If you notice something else,
  open a separate issue with a `Done when` line.

## Performance changes

A change to a solver or to a routine in `meanflux/numerics/` should come
with a benchmark in `tests/benchmarks/`. Each benchmark asserts an exact
host-synchronisation budget, and CI compares its time against the base
commit of the pull request. Timings on a shared runner are noisy, so CI
runs the two commits in alternation several times. A benchmark counts as
slower only if it is slower both in its best run and in its median run
(`tools/benchmarks.py`). To compare locally, run the benchmarks before and
after your change on an otherwise idle machine.

A new routine of `meanflux/numerics/` also gets an entry in `ROUTINES` of
`tools/figures/benchmarks.py`, which the
[Benchmarks page](https://navidsharifi.github.io/meanflux/benchmarks/) of
the site measures on every build. `MEANFLUX_BENCHMARK_DEVICE=cuda python -m
tools.figures benchmarks` measures it on a GPU.

```bash
pytest tests/benchmarks --benchmark-enable --benchmark-only --benchmark-save=base
pytest tests/benchmarks --benchmark-enable --benchmark-only --benchmark-compare
```

On Linux, CPU timings also depend on the memory allocator. With its default
thresholds glibc returns freed buffers to the operating system, and a
solve can then take page faults for them again. How many depends on what
the process freed before, so the count and the time differ from one
process to the next. The CI job fixes the thresholds, and a local
comparison on Linux should do the same.

```bash
export MALLOC_TRIM_THRESHOLD_=1073741824 MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TOP_PAD_=268435456
```

## Pull request checklist

- Tests pass and coverage meets the gate in `pyproject.toml`.
- `ruff check`, `ruff format --check` and `mypy` pass.
- New public names are exported in `meanflux/__init__.py` and documented.
- Commit messages, the pull request title and its description name people
  only. Please leave out attribution lines for AI tools.

## Releases

A maintainer bumps `meanflux/_version.py`, merges, and pushes a tag
`vX.Y.Z`. The release workflow checks that the tag matches the version,
builds the distributions and publishes them to PyPI through Trusted
Publishing. Versions follow [Semantic Versioning](https://semver.org/).
Before 1.0.0 a minor release may change the public interface.
