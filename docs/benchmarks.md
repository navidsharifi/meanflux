---
icon: lucide/gauge
---

# Benchmarks

Every number on this page is measured when the site is built. The
documentation workflow installs this commit of MeanFlux, times each routine
of `meanflux.numerics` and a sweep of `GaussSeidelSolver` on the CPU of the
GitHub-hosted runner, and counts their tensor operations and host syncs. Nothing is typed in by hand, and the
[environment](#environment) table records the machine.

!!! note "CPU numbers, by design"

    The documentation runner has no GPU. The charts show how the cost grows
    with the batch and with the grid, not the peak throughput of a device.
    A GPU solve of a few hundred systems is bound by kernel launches, so on
    a GPU the operation counts below say more about its cost than a CPU
    time does. [Reproducing](#reproducing) shows how to time any device.

<div class="mf-figure" data-figure="benchmarks-tiles" data-src="../assets/figures/benchmarks.json"></div>

## Summary

The workload is one implicit time step of a network solve, 64 demand
scenarios of 3 nodes on 401 grid points, so 192 tridiagonal systems in
float64. The implicit upwind step builds the generator $A$ with
`upwind_generator` and solves $(I - \Delta t \, A) \, u = f$ with
`solve_tridiagonal`. The reference is a Thomas solve that loops over the
rows in Python and is vectorised over the systems.

<div class="mf-figure" data-figure="benchmarks-summary" data-src="../assets/figures/benchmarks.json"></div>

Operations and host syncs depend on the shapes only. The test suite pins
both as exact budgets on every CI platform, so a change that adds a kernel
launch or a synchronisation fails the build.

## Scaling with the batch

<div class="mf-figure" data-figure="benchmarks-systems" data-src="../assets/figures/benchmarks.json"></div>
<p class="mf-caption">Median time per call on logarithmic axes, from one
system to 12288. A flat start means that the fixed cost of dispatching
each operation dominates, and the slope on the right is the arithmetic.
Click a routine in the legend to hide it, and switch to the time per
system to read the throughput.</p>

## Scaling with the grid

<div class="mf-figure" data-figure="benchmarks-size" data-src="../assets/figures/benchmarks.json"></div>
<p class="mf-caption">Median time per call for 192 systems as the grid
grows from 51 to 3201 points. The reference takes one Python step per
grid point, so its cost grows with the grid at a high constant, while
every MeanFlux routine works on whole slabs of the batch.</p>

## Scaling with the network

`GaussSeidelSolver` solves one level of a supply network in one call of
its node solver, with the nodes of the level as one batch. The chart takes
the two extreme shapes of a tree with the same number of nodes. A serial
chain has one node per level, and a distribution network has the root and
one level with every other node.

<div class="mf-figure" data-figure="benchmarks-network" data-src="../assets/figures/benchmarks.json"></div>
<p class="mf-caption">Tensor operations and median time of one sweep of
<code>GaussSeidelSolver</code> around one iteration of
<code>FixedPointSolver</code>, on logarithmic axes, as the network grows
from 2 to 16 nodes. The operations of the serial chain grow with its
levels. Those of the distribution network stay at the count of two
levels, since its second level is a larger batch and not a longer loop.
Switch between the two quantities, and hover for the levels and the
values.</p>

## Allocator on Linux

With its default thresholds, the glibc allocator returns freed memory to
the operating system, and the next allocation maps it again, one minor page
fault per page. The chart counts the faults per solve in fresh processes,
with the default allocator and with the fixed thresholds that the CI
benchmark job sets, for two tridiagonal solves and for a solve of
`FixedPointSolver` on the workload of the solver benchmark. The time loop of
the solver allocates and frees trajectories in every step, and with the
default thresholds they come back as new pages. A tridiagonal solve takes
its buffers from free heap memory that the process already touched, so it
faults only when no such block is left.

<div class="mf-figure" data-figure="benchmarks-allocator" data-src="../assets/figures/benchmarks.json"></div>

=== "Linux shell"

    ```bash
    export MALLOC_TRIM_THRESHOLD_=1073741824
    export MALLOC_MMAP_THRESHOLD_=33554432
    export MALLOC_TOP_PAD_=268435456
    ```

A GPU is not affected, because PyTorch caches its device memory.

## Reproducing

One command measures everything on this page and writes the data that the
charts read. The variable `MEANFLUX_BENCHMARK_DEVICE` selects another
device.

=== "bash"

    ```bash
    pip install -e ".[dev,docs]"
    python -m tools.figures benchmarks
    MEANFLUX_BENCHMARK_DEVICE=cuda python -m tools.figures benchmarks
    ```

=== "PowerShell"

    ```powershell
    pip install -e ".[dev,docs]"
    python -m tools.figures benchmarks
    $env:MEANFLUX_BENCHMARK_DEVICE = "cuda"; python -m tools.figures benchmarks
    ```

Separately, every pull request times `tests/benchmarks/` against its base
commit in alternating runs, as
[`CONTRIBUTING.md`](https://github.com/navidsharifi/meanflux/blob/main/CONTRIBUTING.md)
describes.

[Raw results of this build (JSON)](assets/figures/benchmarks.json){ .md-button }

## Environment

<div class="mf-figure" data-figure="benchmarks-environment" data-src="../assets/figures/benchmarks.json"></div>
