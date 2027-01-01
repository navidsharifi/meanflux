---
icon: lucide/repeat
---

# Solvers

`meanflux.solvers` holds the algorithms that compute an equilibrium. A
solver is a `torch.nn.Module` built on the base class
[`Solver`](core.md#solvers), holds Python options only, and is run with
`solver.solve(problem)`. Every solver tracks convergence per scenario, so a
batched solve returns what each scenario returns alone. The solvers are
also available from the package root.

| Solver | Problem | Algorithm |
| --- | --- | --- |
| `FixedPointSolver` | `FiniteHorizonProblem` | damped fixed-point iteration on the density trajectory |
| `NewtonSolver` | `FiniteHorizonProblem` | Newton's method on the HJB equations of all time steps, with the density eliminated and each step computed by GMRES |
| `ErgodicSolver` | `ErgodicProblem` | Newton's method on the value, the stationary density and the ergodic constant, then policy iteration for the scenarios on which it stalls |
| `GaussSeidelSolver` | either problem on a supply network | block Gauss-Seidel sweeps over the levels of the network, from the leaves to the root, around one of the solvers above |
| `ContinuationSolver` | either problem | natural-parameter continuation along one batch dimension, around one of the solvers above |

<div class="mf-figure" data-figure="solvers" data-src="../../assets/figures/solvers.json"></div>
<p class="mf-caption"><code>FixedPointSolver</code> on the mean-target game
of the <a href="coupling.md">coupling figure</a> over the horizon 2, one
batched solve of all five weights &theta; per relaxation &omega;. Each cell
counts the iterations that bring the residual of the discrete system
below 10<sup>&minus;10</sup>, and a cross marks a solve that did not get
there in 60. The plain iteration (&omega;&nbsp;=&nbsp;1) diverges for
&theta;&nbsp;=&nbsp;&minus;2, where each firm moves strongly away from the
mean of its peers, and damping repairs it. In the last column
<code>acceleration="aitken"</code> chooses the relaxation of every scenario
and iteration by Aitken's rule, from the plain first step, and needs no
tuning. On the right the solved mean follows the closed form. The gap is the first-order error of the scheme at
&Delta;t&nbsp;=&nbsp;0.2 and halves when the grids are refined, as the
<a href="../formulations.md#convergence-to-the-exact-equilibrium">convergence
figure</a> shows. Choose
&theta;, or click a row, and hover for values.</p>

## Launch-bound solves

On a GPU a small game is bound by kernel launches, not by arithmetic. Each
iteration of `FixedPointSolver` is several thousand tensor operations on
small tensors, so the device mostly waits for the host to queue the next
kernel. A solve has no Python branch on tensor values and, when
`check_interval` exceeds `max_iter`, no host read either. The whole solve
can then be captured once in a CUDA graph and replayed with a single
launch, as the PyTorch guide on
[CUDA graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
describes. Scenarios that converge early are frozen on the device, so the
replay still returns the converged ones unchanged.

<div class="mf-figure" data-figure="solver-launches" data-src="../../assets/figures/solvers.json"></div>
<p class="mf-caption">Tensor operations in one iteration of
<code>FixedPointSolver</code> on the mean-target game, counted on the CPU
with the shapes of the solver benchmark. Every operation is at least one
kernel launch on the GPU. The implicit HJB steps dominate, through the
tridiagonal solves of their Newton iterations. Hover for the counts.</p>

```python
import torch

solver = FixedPointSolver(max_iter=40, tol=1e-10, check_interval=41)

side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    for _ in range(3):
        solver.solve(problem)
torch.cuda.current_stream().wait_stream(side)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    result = solver.solve(problem)

problem.initial_density.copy_(new_density)
graph.replay()
```

The graph keeps the addresses of the tensors it read, so new data goes
into the buffers of the same problem with `copy_`, and `result` is
overwritten by every replay. A captured tridiagonal solve uses its own
number of reduction levels, which is tuned for replays. A replay therefore
differs from the eager solve by rounding only. The benchmarks of the
repository time the eager solve and its replay side by side.

A solve that stops on its tolerance reads the flags on the host at every
checkpoint, so it cannot be captured whole. With `cuda_graph=True` the
solver captures the `check_interval` iterations between two checkpoints
once and replays them for every later block, which brings the speed-up of
the replay to convergent solves.

```python
solver = FixedPointSolver(tol=1e-10, cuda_graph=True)
result = solver.solve(problem.to("cuda"))
```

The first block runs eagerly and serves as the warm-up of the capture. The
graph then reads and writes the value, the density and the convergence
status in place, so the peak of allocated memory stays that of the eager
solve, and the host reads the flags once per block as before. A capture
costs about as much host time as the eager block it stands for, so the
graph pays off from its second replay on. The solver runs eagerly on the CPU, when
autograd records the solve and inside `torch.func` transforms, so the
option is safe to leave on. Each chunk of a chunked solve captures its own
graph.

## Large scenario sets

At its peak a solve holds about 12.5 trajectories of shape
`(B, V, Nt + 1, Nx)`, most of them in the residual of the discrete system.
With `chunk_size` $c$ the solver flattens the batch, solves $c$ scenarios
at a time and writes each chunk into the value, density and order rate it
returns. The peak then falls to about $3B + 12.5c$ trajectories of one
scenario, and the three outputs are its floor. Each chunk stops on its own
convergence flags, and the result equals the solve of the whole batch to
rounding.

<div class="mf-figure" data-figure="solver-chunks" data-src="../../assets/figures/solvers.json"></div>
<p class="mf-caption">Peak memory and tensor operations of a solve with one
iteration of <code>FixedPointSolver</code>, on the workload of the solver
benchmark, measured with MeanFlux on the CPU of the docs build. The memory
of the tensors a solve allocates depends on the shapes only, and on a GPU
<code>torch.cuda.max_memory_allocated</code> reports the same peak up to
the rounding of the allocator. The dashed line marks the outputs. The
operations grow with the number of chunks, since each chunk runs the sweeps
of a whole solve. On a GPU, where a small solve is bound by kernel
launches, the largest chunk that fits in memory is therefore the fastest.
Choose a chunk size, and hover for values.</p>

```python
solver = FixedPointSolver(tol=1e-10, chunk_size=256)
result = solver.solve(problem)  # problem.batch_shape == (4096,)
```

With a budget of $M$ bytes and $s$ bytes per trajectory of one scenario,
$s = 8 (N_t + 1) N_x$ in `float64`, the chunk size

$$
c \le \frac{M / s - 3B}{13}
$$

stays within the budget. The test suite pins this bound on the CPU of
every CI runner.

## Starting from a guess

Both problems take an optional `density_guess`, a guess of the density of
the equilibrium. It is an input of the problem, like the initial density,
so a solver keeps no state between two calls. A solve from the density of
a nearby game is a warm start.

| Solver | What it reads from the guess |
| --- | --- |
| `FixedPointSolver` | its first iterate, from $t_1$ on |
| `NewtonSolver` | the density of the HJB sweep that gives its first value function |
| `ErgodicSolver` | the density of the HJB equation of its start, in place of the uniform density |
| `GaussSeidelSolver` | the stockouts of its first sweep, and what its node solver reads on every level |

```python
result = solver.solve(problem)
nearby = FiniteHorizonProblem(..., demand=other_demand, density_guess=result.density)
warm = solver.solve(nearby)
```

A guess of a finite-horizon game has shape `(*batch, V, Nt + 1, Nx)`. Its
first time point is not read, since the density at $t_0$ is the initial
density. A stationary guess has shape `(*batch, V, Nx)` or `(Nx,)`. From
the density of its own equilibrium a finite-horizon solve stops at its
first residual, without an iteration, and `ErgodicSolver` after one
iteration at most. `NewtonSolver` and `ErgodicSolver` do not read the guess
of a game without a coupling cost, which their start already solves.

A game with a coupling that is not monotone can have several equilibria,
and the guess then decides which one a solve returns. The test suite
checks this on a stationary game with three equilibria in closed form.
From a guess next to each of them `ErgodicSolver` returns that one, at
first order in $h$, and from the uniform density it returns the middle one.
[`ContinuationSolver`](#continuation) passes the density on from one game
to the next, which follows an equilibrium along a sequence of games.

## Fixed-point iteration

::: meanflux.solvers.fixed_point
    options:
      members:
        - FixedPointSolver

## Newton's method

`NewtonSolver` solves the discrete system that `FixedPointSolver` solves, by
Newton's method on the HJB equations of all time steps at once (Achdou and
Laurière, 2020). The FP equations are linear in the density, so a value
function has one density, a forward sweep that is nonnegative and of mass
one, and the solver eliminates the density this way, as `ErgodicSolver`
does. The Jacobian is dense in space and time when the game is coupled, and
it is never formed. Each step applies a fixed number of GMRES iterations to
the Newton system, preconditioned by the linearised HJB sweep of the control
problem, and a line search on the sum of the squared equations sets its
length.

<div class="mf-figure" data-figure="solver-residuals" data-src="../../assets/figures/solvers.json"></div>
<p class="mf-caption">The residual of the discrete system after each
iteration of <code>NewtonSolver</code> and of the three modes of
<code>FixedPointSolver</code>, on the inventory game with
<code>LocalCouplingCost</code>, computed with MeanFlux at build time with
the default options of both solvers. Newton's method lowers the residual
slowly while it is far from the solution and then reaches rounding within
a few iterations. The plain fixed-point iteration stops converging from
&beta;&nbsp;=&nbsp;8 on, and a relaxation of one half at
&beta;&nbsp;=&nbsp;32, where Aitken's rule keeps a linear rate. An
iteration of Newton's method costs more tensor operations than a
fixed-point iteration, which the second axis accounts for. The dashed line
marks the residual 10<sup>&minus;10</sup>. Choose &beta; and the axis,
click a solver to hide it, and hover for values.</p>

```python
solver = NewtonSolver(tol=1e-10)
result = solver.solve(problem)
```

| One iteration with $k$ GMRES iterations | Cost |
| --- | --- |
| Linearisation | one forward-mode product through the upwind drifts, and one factorisation of the tridiagonal matrices of the time steps |
| GMRES | $2k$ sweeps of substitutions with those factors over the time grid, and $k$ forward-mode products through the coupling cost |
| Line search | one FP sweep on six step lengths, and the HJB equations of each |
| Peak memory | about $2k + 2\ell + 12$ trajectories of shape `(B, V, Nt + 1, Nx)`, with $\ell$ the reduction levels of the tridiagonal solver. A batch that fills the device has $\ell = 0$, 32 trajectories with the default $k = 10$ |
| Host reads | one per checkpoint, none inside an iteration |

A game without a coupling cost is solved by the start of the iteration,
one HJB sweep and one FP sweep. The nodes of a problem are independent
games with their own Krylov space, step length and convergence flag, as in
`ErgodicSolver`.

`NewtonSolver` takes the two options of `FixedPointSolver` described
above, for large and for small batches. With `chunk_size` it solves that
many scenarios at a time, and the peak is the three outputs of the batch
and the peak of one chunk. With `cuda_graph` it captures the iterations
between two host reads once and replays them, so that every later block is
one launch. A captured block agrees bit for bit with the eager one that
takes the same reduction levels, and the allocated peak stays that of the
eager solve.

```python
solver = NewtonSolver(tol=1e-10, chunk_size=256)
solver = NewtonSolver(tol=1e-10, check_interval=2, cuda_graph=True)
```

::: meanflux.solvers.newton
    options:
      members:
        - NewtonSolver

## Ergodic solver

`ErgodicSolver` has no time loop. The upwind generator is tridiagonal, so
the stationary density of a policy follows from detailed balance,
$m_{i+1} / m_i = a_i / b_{i+1}$ with the rates $a$ up and $b$ down, which
is positive and of mass one for every iterate. The density is eliminated
this way, and each Newton iteration on the coupled equations builds the
Jacobian of the HJB equations in $(u, \lambda)$ by forward-mode
differentiation and solves it densely, batched over the scenarios, with a
line search on the residual. For a given density the Jacobian is the
generator bordered by the ergodic constant and the normalisation, so the
start and the policy iteration solve it with two tridiagonal solves, with
the step held at the mode of the stationary density.
On the linear-quadratic game it converges at first order in $h$ to the
Ornstein-Uhlenbeck equilibrium, as the
[convergence figure](../formulations.md#convergence-to-the-exact-equilibrium)
shows.

| Stage | Equations | Linear system |
| --- | --- | --- |
| Start | HJB equation with the coupling cost at the `density_guess` of the problem, the uniform density without one, by Newton's method (Howard's policy iteration) | bordered tridiagonal |
| Newton | HJB equation with the coupling cost at the stationary density $m(u)$ of the policy, by damped Newton iterations until the residual is below `tol` | dense |
| Policy iteration | HJB equation linearised at the iterate, with the coupling cost frozen at the stationary density of its policy, full steps from the same start, only for the scenarios that Newton's method has handed over or left unsolved | bordered tridiagonal |

A herding coupling is not monotone. The residual can then have a local
minimum at a kink of the numerical Hamiltonian, where no step along the
Newton direction lowers it, and Newton's method stops short of the
equilibrium. The policy iteration of Cacace, Camilli and Goffi (2021) uses
no merit function and passes such a point at a linear rate. On a strongly
monotone coupling it can diverge, so Newton's method runs first.

| Failed line searches of a scenario | What the solver does |
| --- | --- |
| fewer than five | Newton's method continues |
| five | the scenario is handed over to the policy iteration, before the budget `max_iter` is used |
| five, and the policy iteration does not converge | Newton's method resumes where it stopped and uses the rest of its budget |

Failed searches do not prove a stall. On strongly monotone couplings
Newton's method also recovers after several of them, which is why it
resumes, and the handover loses no scenario that Newton's method solves.
The status counts the iterations of both stages.

The nodes of a problem are independent games, like its scenarios. Each node
of each scenario has its own step length, convergence flag and stage, so
$V$ nodes solved together return what each returns alone, and the status
of a scenario reports the largest residual and iteration count of its
nodes.

| Cost per iteration, node and scenario | Size |
| --- | --- |
| Bordered tridiagonal solve (start, policy iteration) | $O(N_x)$ operations, no matrix |
| Jacobian (Newton) | $(N_x + 1)^2$ entries, at most 16 such matrices at the peak |
| Dense solve (Newton) | $O(N_x^3)$ operations |
| Host reads | one per checkpoint, and one after Newton's method when it took five iterations or more. None inside an iteration |

No iteration of any stage branches in Python on tensor values, the dense
solve and the line search included. With `cuda_graph=True` each stage
therefore captures the iterations between two checkpoints once as a CUDA
graph and replays them, as `FixedPointSolver` does, and the result differs
from the eager one by rounding only.

```python
solver = ErgodicSolver(tol=1e-10, cuda_graph=True)
result = solver.solve(problem.to("cuda"))
```

Both solvers discretise the game with the same upwind operators, and an
implicit Euler step has the same stationary points for every time step.
Started at the stationary density $\bar m$ with the stationary value
$\bar u$ as terminal cost, the finite-horizon scheme is therefore solved
by $u^n = \bar u + \lambda (T - t_n)$ and $m^n = \bar m$, and
`FixedPointSolver` accepts this pair at its first residual. From any
other start the middle of a long horizon approaches the ergodic solution,
as the figure shows.

<div class="mf-figure" data-figure="ergodic" data-src="../../assets/figures/ergodic.json"></div>
<p class="mf-caption">The stationary density and the ergodic constant of
the inventory game with <code>LocalCouplingCost</code> from
<code>ErgodicSolver</code> (dashed), against finite-horizon solves of
<code>FixedPointSolver</code> on horizons that double, computed with
MeanFlux at build time. Away from both ends the density of a long horizon
stays close to the stationary one, and the cost grows by &lambda; per unit
time. The <a href="../formulations.md#stationary-system">stationary
system</a> explains the figure. Choose T, play the animation, and hover to
move in time.</p>

::: meanflux.solvers.ergodic
    options:
      members:
        - ErgodicSolver

### Low volatility

If a coupled game fails from the uniform density, try
[continuation](#continuation) from a higher volatility. For example, the
two order-rate games in [issue #59](https://github.com/navidsharifi/meanflux/issues/59)
have ordering, holding and backlog costs of 1.59, 0.71 and 1.92, and demand
0.587. On the interval $[-6, 8]$, the following sequence works in float64
for a local coupling cost of 25.2 on 40 points and 8 on 80 points.

```python
import torch

from meanflux import (
    ContinuationSolver,
    ErgodicProblem,
    ErgodicSolver,
    Grid,
    LocalCouplingCost,
    OrderRateHamiltonian,
)

volatility = torch.tensor(
    [1.0, 0.7, 0.5, 0.35, 0.25, 0.2, 0.18, 0.157], dtype=torch.float64
)
problem = ErgodicProblem(
    hamiltonian=OrderRateHamiltonian(1.59, 0.71, 1.92, dtype=torch.float64),
    grid=Grid(lower=-6.0, upper=8.0, size=40),
    demand=0.587,
    volatility=volatility[:, None],
    coupling_cost=LocalCouplingCost(25.2, dtype=torch.float64),
)
path = ContinuationSolver(ErgodicSolver()).solve(problem)
assert bool(path.status.converged.all())
density = path.density[-1]
```

Check every point before using the final density. A density from the
middle of a converged finite-horizon solve on the same grid can also
serve as `density_guess`. Its accuracy depends on the horizon and the game.
Without a coupling cost the HJB equation is independent of the density.
If the initial HJB solve fails, try changing its initial value function.
For example, the uncoupled game in [issue #59](https://github.com/navidsharifi/meanflux/issues/59)
converges from the running cost on grids of 401 and 1601 points in float64.

```python
problem = ErgodicProblem(
    hamiltonian=OrderRateHamiltonian(0.5, 1.0, 3.0, dtype=torch.float64),
    grid=Grid(lower=-6.0, upper=8.0, size=401),
    demand=1.5,
    volatility=0.1,
)
result = ErgodicSolver(hjb_start="running_cost").solve(problem)
assert bool(result.status.converged)
```

This starts each node from its running cost minus its spatial mean,
with the ergodic constant set to zero. Only the initial iterate changes.
The default `hjb_start="zero"` can converge on games where the running
cost fails, so check convergence after changing the start.

## Gauss-Seidel sweeps

`GaussSeidelSolver` wraps a solver of independent nodes and solves a
problem that holds a [supply network](core.md#supply-network). The nodes of
one level of the tree are not coupled to each other, so a level is a batch
of independent games, which the node solver solves in one call. A sweep
runs from the deepest level to the root. Each level is solved with the
orders of its customers, solved earlier in the same sweep, and with the
stockouts of its suppliers from the sweep before. The sweeps are the
nonlinear block Gauss-Seidel iteration[^1] with the levels as blocks.

```python
network = SupplyNetwork([None, 0, 0, 1, 1, 2])
problem = ErgodicProblem(..., network=network, population_weight=1.0)
solver = GaussSeidelSolver(ErgodicSolver(tol=1e-11), tol=1e-11)
result = solver.solve(problem)
```

<div class="mf-figure" data-figure="gauss-seidel" data-src="../../assets/figures/gauss_seidel.json"></div>
<p class="mf-caption">A stationary network of six nodes solved by
<code>GaussSeidelSolver</code> around <code>ErgodicSolver</code>, computed
with MeanFlux at build time. Only the three retailers face a demand of
their own. A node is sized by the demand D it faces, and an edge carries
the fill factor &phi; of the orders placed along it. The first sweep solves
every node as if no supplier ran out of stock, which is the solve without
rationing. From the second sweep on a customer orders more, to make up for
the share that its supplier does not fill, and the demand grows towards
the root. The nodes have no coupling cost, so the stockout probability of
each is the
<a href="../formulations.md#shortage-risk">newsvendor ratio</a> at every
demand. After the first sweep the fill factors therefore change by the
error of the grid only, and the residual falls by several orders per
sweep. Without rationing the first
sweep is exact and its residual is zero. Choose a run and a sweep, play
the animation, and hover for values.</p>

| A sweep | Behaviour |
| --- | --- |
| Order | the levels from the deepest to the root, one call of the node solver per level |
| Demand of a node | its own demand plus the [`order_flow`](coupling.md#between-the-nodes-of-a-network) of its customers, solved earlier in the same sweep |
| Fill factor of a node | with `rationing=True`, the fill factor given to the problem times the [`fill_factor`](coupling.md#between-the-nodes-of-a-network) of the sweep before by default. The first sweep reads the stockouts of the `density_guess`, and without a guess no supplier is out of stock |
| Residual | the largest change of a fill factor over the sweep, over the nodes and the time points, and infinite when the node solver has not converged on a level |
| Without rationing | the system is triangular, so the first sweep solves it and the residual is zero |
| Cost | one solve of every node, in as many calls of the node solver as the network has levels |
| Peak memory | the outputs of the current and of the previous sweep on top of the peak of one level solve. Over a finite horizon these are six trajectories of shape `(B, V, Nt + 1, Nx)`, and eight for a moment |
| Host reads | one per sweep, on top of those of the node solver |

If rationing makes the fill factors oscillate, try
`GaussSeidelSolver(nodes, relaxation=0.6)`. Each sweep then takes 60% of
the change from the fill factors used in that sweep to those implied by
its supplier densities. With `acceleration="aitken"` the first update uses
`relaxation` and later updates use a weight between 0.01 and 1, chosen
separately for each scenario from successive gaps across all nodes and
times. The stopping test always uses the full gap before damping.
Without rationing neither option affects the solve.

The node solver is `FixedPointSolver` or `NewtonSolver` for a
`FiniteHorizonProblem` and `ErgodicSolver` for an `ErgodicProblem`, and its
tolerance applies to the equations of every node. A batch of networks
returns what each scenario returns alone, and renaming the nodes of a
network permutes its solution. The test suite checks both on trees drawn
at random, for every node solver. The cost of a sweep follows the number
of levels and not the number of nodes, as
[Benchmarks](../benchmarks.md#scaling-with-the-network) measures.

::: meanflux.solvers.gauss_seidel.GaussSeidelSolver
    options:
      heading_level: 3

## Continuation

`ContinuationSolver` wraps one of the solvers above and follows an
equilibrium while a parameter of the game changes, by natural-parameter
continuation (Allgower and Georg, 1990). The sequence of games is one batch
dimension `dim` of the problem. Each point is solved from the density of
the point before, and the other batch dimensions remain scenarios, each
followed on its own.

```python
strengths = torch.linspace(0.0, 4.0, 33, dtype=torch.float64)
problem = ErgodicProblem(..., coupling_cost=LocalCouplingCost(strengths[:, None]))
solver = ErgodicSolver(tol=1e-10)
forward = ContinuationSolver(solver).solve(problem)
backward = ContinuationSolver(solver, reverse=True).solve(problem)
```

Two passes in opposite directions detect several equilibria. Where they
return different densities for one point, the game has at least two
equilibria there. Where they agree nothing is proved, since a branch that
neither pass reaches stays unseen.

<div class="mf-figure" data-figure="continuation" data-src="../../assets/figures/continuation.json"></div>
<p class="mf-caption">A stationary game whose coupling is not monotone,
followed over 33 targets of the Hamiltonian by
<code>ContinuationSolver</code> around <code>ErgodicSolver</code>, computed
with MeanFlux at build time. The firms are drawn to a target that saturates
in the mean of the population, and the means of the equilibria are known in
closed form, one outside the two folds and three between them. The forward
pass stays on the lowest equilibrium until that branch ends at the upper
fold and then moves to the other branch. The reverse pass stays on the
highest one down to the lower fold. Between the folds the passes differ,
and this hysteresis is the evidence of several equilibria. The rings are
the same targets solved as one batch without a guess. Several of them lie
on the middle equilibrium, which neither pass returns. Choose a pass, play
the animation, click a target, and hover for values.</p>

| A pass over the points | Behaviour |
| --- | --- |
| Points | the indices of the batch dimension `dim`, in order, or from the last one with `reverse=True` |
| Guess | the density of the point before. The `density_guess` of the problem starts the first point only |
| Result | that of the wrapped solver with the batch shape of the problem, and a status per point and scenario |
| Cost | one solve of the wrapped solver per point, one after another |
| Peak memory | the outputs of every point, the density of one point, and the peak of one point solve |
| Host reads | those of the wrapped solver, none added |
| Gradients | the guess is not detached, so a point is differentiated through the points before it |

A point on the branch of the point before starts next to its equilibrium.
In the figure such a point takes 2 to 6 iterations of `ErgodicSolver`. The
guess of the point after a fold lies on a branch that has ended. Newton's
method stalls there, and the policy iteration takes the point over after
five failed line searches.

::: meanflux.solvers.continuation
    options:
      members:
        - ContinuationSolver

[^1]: J. M. Ortega and W. C. Rheinboldt (1970). *Iterative Solution of Nonlinear Equations in Several Variables*. Academic Press.
