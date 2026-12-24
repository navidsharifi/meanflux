# MeanFlux

**A PyTorch library for mean field games of supply chains and the shortage risk they imply.**

Status: pre-alpha &middot; Python 3.11+ &middot; PyTorch &ge;2.2 &middot; MIT License

MeanFlux computes the equilibrium of a multi-echelon supply network as a
coupled system of Hamilton-Jacobi-Bellman and Fokker-Planck equations. It
reports shortage risk (stockout probability, backlog, fill rate, tail risk
and time to stockout) as differentiable functions of the model parameters.

> No release with functionality is on PyPI yet. The numerical core is
> being built on `main`, where the equilibrium of one node can already be
> solved over a finite horizon (`FixedPointSolver`, `NewtonSolver`) and in
> the ergodic regime (`ErgodicSolver`), coupled with the other nodes of a
> supply network (`GaussSeidelSolver`), and followed along a sequence of
> games (`ContinuationSolver`). The
> [API reference](https://navidsharifi.github.io/meanflux/api/) lists what
> is implemented today.

## Scope

- One inventory population per node of a supply network, coupled through
  order flow upstream and rationing downstream.
- Finite-horizon and stationary (ergodic) equilibria.
- Monotone finite-difference solvers on the GPU, batched over scenarios.
- Gradients of risk with respect to costs, volatilities and demand, by
  implicit differentiation through the equilibrium.
- Planned later are neural solvers, neural-operator surrogates, jump demand
  and common shocks.

## Installation

Version 0.0.1 on PyPI reserves the name and contains no functionality.
Install MeanFlux from a clone, after installing the PyTorch build that
matches your hardware.

```bash
git clone https://github.com/navidsharifi/meanflux.git
cd meanflux
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu132   # or .../whl/cpu
pip install -e .
```

The [documentation](https://navidsharifi.github.io/meanflux/) covers the
installation in more detail and states the equations the solvers
discretise.

## Development

```bash
pip install -e ".[dev,docs]"
pre-commit install
pytest --cov
ruff check . && ruff format --check .
mypy
python -m tools.figures
zensical build --clean
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and the design
rules of the library.

## Citation

If MeanFlux supports your research, please cite it with the metadata in
[CITATION.cff](CITATION.cff).

## License

MIT
