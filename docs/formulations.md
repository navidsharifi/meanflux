---
icon: lucide/sigma
---

# Mathematical formulations

This page states the equations that MeanFlux discretises. It covers the
mean field game system in one state dimension, the inventory game of a
single node with its exact linear-quadratic case, the finite-difference
scheme and its observed order of convergence, and the shortage-risk
functionals. The coupling between the tiers of a supply network will be
documented here as the corresponding solvers are released.

## Notation

| Symbol | Meaning |
| --- | --- |
| $x \in \mathbb{R}$ | Inventory level of a firm. A negative value is a backlog. |
| $m(t, x)$ | Density of the inventory levels in the population at time $t$. |
| $u(t, x)$ | Value function of a representative firm. |
| $\sigma$, $\nu = \sigma^2 / 2$ | Volatility and the diffusion coefficient it gives. |
| $H(x, p)$ | Hamiltonian. |
| $T$ | Time horizon. |
| $q$, $D$ | Order rate of a firm and the rate of its demand. |
| $c$, $c_h$, $c_b$ | Costs of ordering, of holding (or deviation) and of backlog. |
| $h$, $\Delta t$ | Spacings of the inventory grid and of the time grid. |

## Mean field game system

A representative firm controls the drift $\alpha_t$ of its state,

$$
dX_t = \alpha_t \, dt + \sigma \, dW_t ,
$$

where $W$ is a Brownian motion. Given the flow of densities $m$, the firm
minimises

$$
\mathbb{E}\left[ \int_0^T \Big( L(X_t, \alpha_t) + f\big(X_t, m(t)\big) \Big) \, dt + g(X_T) \right],
$$

with a running cost $L$ that is convex in the control, a coupling cost $f$
and a terminal cost $g$. The Hamiltonian is the Legendre transform

$$
H(x, p) = \sup_{\alpha} \big\{ -\alpha \, p - L(x, \alpha) \big\} .
$$

A mean field game equilibrium is a pair $(u, m)$ that solves the coupled
system of Lasry and Lions[^1], which Huang, Malhamé and Caines derived
independently[^2],

$$
\begin{aligned}
-\partial_t u - \nu \, \partial_{xx} u + H(x, \partial_x u) &= f(x, m),
& u(T, x) &= g(x), \\
\partial_t m - \nu \, \partial_{xx} m - \partial_x \big( m \, \partial_p H(x, \partial_x u) \big) &= 0,
& m(0, x) &= m_0(x) .
\end{aligned}
$$

The first equation is a Hamilton-Jacobi-Bellman (HJB) equation that runs
backward in time. It gives the optimal drift
$\alpha^*(t, x) = -\partial_p H(x, \partial_x u(t, x))$. The second is a
Fokker-Planck (FP) equation that runs forward in time and transports the
density under that drift. The two are coupled because the cost $f$ depends
on $m$ and the drift depends on $u$.

## Stationary system

The long-run behaviour is described by the ergodic system[^1]

$$
\begin{aligned}
\lambda - \nu \, u'' + H(x, u') &= f(x, m), \\
-\nu \, m'' - \big( m \, \partial_p H(x, u') \big)' &= 0,
\qquad \int m \, dx = 1, \quad \int u \, dx = 0 ,
\end{aligned}
$$

where the constant $\lambda$ is the long-run average cost and $m$ is the
stationary density. [`ErgodicProblem`](api/core.md#ergodic-problem) holds
the data of this system, and [`ErgodicSolver`](api/solvers.md#ergodic-solver)
solves its discretisation by Newton's method on $(u, \lambda)$. On the
grid with $\nu > 0$ the scheme moves from every point to each neighbour at
a rate of at least $\nu / h^2$, so its Markov chain is irreducible and the
discrete stationary density is unique and positive[^16]. The chain moves
to neighbours only, with the rates $a_i$ up and $b_i$ down. The FP
equations then say that the net flux $a_i m_i - b_{i+1} m_{i+1}$ is the same
across every face, and it vanishes at the reflecting ends, so
$a_i m_i = b_{i+1} m_{i+1}$ everywhere. The solver computes the stationary
density of a policy from $u$ in this closed form.

Over a long horizon the finite-horizon equilibrium spends most of its time
near the ergodic one. For the system on the torus with a local coupling,
Cardaliaguet, Lasry, Lions and Porretta proved that the density at time
$sT$ converges to the stationary density for every $s$ in $(0, 1)$, and
that $u(0, x) / T$ converges to $\lambda$[^17]. The figure shows the same
behaviour for the inventory game of the [next section](#inventory-game-of-one-node)
with the congestion cost $\beta = 1$, solved on the grid on horizons that
double.

<div class="mf-figure" data-figure="ergodic" data-src="../assets/figures/ergodic.json"></div>
<p class="mf-caption">The inventory game with <code>LocalCouplingCost</code>,
solved by <code>FixedPointSolver</code> on the horizons 2, 4, 8 and 16 at
the same time step, against the solution of the ergodic system on the same
grid by <code>ErgodicSolver</code>, all computed with MeanFlux at build
time. The density leaves its initial profile, stays close to the
stationary density (dashed) for most of the horizon, and moves away again
near the end, where the zero terminal cost lets the firms stop ordering.
On the logarithmic axis the distance falls and rises along straight lines,
and the window in which it stays below 0.01 grows with T. The expected
cost J(T) of a firm drawn from the initial density grows by &lambda; per
unit time, so the slope between consecutive horizons reaches the ergodic
constant (dashed) early, while J(T)&nbsp;/&nbsp;T still carries the cost of
the two ends divided by T. Choose T, play the animation, and hover over the
space-time panel or the distance to move in time.</p>

## Uniqueness

Suppose $H$ is strictly convex in $p$ and the coupling is monotone, that is

$$
\int \big( f(x, m_1) - f(x, m_2) \big) \, \big( m_1(x) - m_2(x) \big) \, dx \ge 0
$$

for all densities $m_1$ and $m_2$. Then the system has at most one
classical solution[^1].

## Inventory game of one node

In the inventory game of one node, a firm orders at rate $q_t$ and meets a
demand of rate $D$ with Brownian fluctuations, so that $\alpha_t = q_t - D$
and

$$
dX_t = (q_t - D) \, dt + \sigma \, dW_t .
$$

It pays $\tfrac{c}{2} q^2$ per unit of time for ordering and a running cost
$\ell(x)$ for its inventory, which gives the separable Hamiltonian
$H(x, p) = H_0(p) - \ell(x)$ with the optimal order rate $q^*(p)$. MeanFlux
implements two such [Hamiltonians](api/hamiltonians.md).

| | `OrderRateHamiltonian` | `LinearQuadraticHamiltonian` |
| --- | --- | --- |
| Orders | $q \ge 0$ | $q \in \mathbb{R}$ |
| $H_0(p)$ | $D p + \tfrac{1}{2c} (p^-)^2$ | $D p + \tfrac{1}{2c} p^2$ |
| $q^*(p)$ | $p^- / c$ | $-p / c$ |
| $\ell(x)$ | $c_h \, x^+ + c_b \, x^-$ | $\tfrac{c_h}{2} (x - \bar x)^2$ |

The first charges holding and backlog linearly, as in the classical
inventory models[^13]. The second drops the sign constraint on orders and
charges the squared distance from a target $\bar x$. With the
[mean-target coupling cost](api/coupling.md)

$$
f(x, m) = \frac{\kappa}{2} \big( x - \theta \, \bar m \big)^2 ,
\qquad \bar m = \int x \, m(x) \, dx ,
$$

each firm also tracks a multiple $\theta$ of the mean inventory of its
peers. Since $f(x, m_1) - f(x, m_2)$ is affine in $x$ and a difference of
densities has mass zero,

$$
\int \big( f(x, m_1) - f(x, m_2) \big) \big( m_1 - m_2 \big) \, dx
= -\kappa \, \theta \, \big( \bar m_1 - \bar m_2 \big)^2 ,
$$

so the coupling is monotone if and only if $\kappa \theta \le 0$, that is
when firms keep away from the mean. The [local coupling](api/coupling.md#local-coupling)

$$
f(x, m) = \beta \, m(x)
$$

charges a firm for the density of its peers at its own inventory level,
the local coupling $F\big(m(x)\big)$ of Lasry and Lions[^1] with a linear
$F$. Its pairing is $\beta \int (m_1 - m_2)^2 \, dx$, so it is strictly
monotone for $\beta > 0$. It has no closed form, and the test suite
checks its solves against the discrete system, the uncoupled limit
$\beta = 0$ and the first-order convergence of successive grids.

The linear-quadratic Hamiltonian with this coupling is a linear-quadratic
mean field game, and from a Gaussian initial density its equilibrium stays
Gaussian[^14] [^15]. The value function is
$u(t, x) = \tfrac12 P(t) x^2 + s(t) x + r(t)$. For a zero terminal cost
$P$ solves the Riccati equation

$$
P' = \frac{P^2}{c} - (c_h + \kappa) , \qquad P(T) = 0 ,
$$

and $s$ and $r$ follow from linear equations. Under the optimal drift
$-(P x + s) / c - D$ the mean $\bar m$ and the variance $\Sigma$ of the
density solve

$$
\bar m' = -\frac{P \bar m + s}{c} - D , \qquad
\Sigma' = -\frac{2 P \Sigma}{c} + \sigma^2 .
$$

The pair $(\bar m, s)$ solves a linear two-point boundary value problem,
and the decoupling $s = (Q - P) \bar m + \eta$ reduces it to a second
Riccati equation $Q' = Q^2 / c - \big(c_h + \kappa (1 - \theta)\big)$ with
$Q(T) = 0$. When $c_h + \kappa (1 - \theta) > 0$ both Riccati equations
have bounded solutions on $[0, T]$ and the equilibrium is unique, also for
$\theta > 0$, where the coupling is not monotone[^15]. The test suite uses
this closed form as the reference of every solver.

The stationary system of the same game has an explicit solution too[^18].
Matching the powers of $x$ in the ergodic HJB equation gives
$u'(x) = P (x - \bar m) - c D$ with $P = \sqrt{c (c_h + \kappa)}$, so the
optimal drift $-(P / c)(x - \bar m)$ is that of an Ornstein-Uhlenbeck
process. Its stationary density is normal with variance $\Sigma = \nu c / P$,
and its mean must be the one the coupling reads, which gives

$$
\bar m = \frac{c_h \bar x}{c_h + \kappa (1 - \theta)} , \qquad
\lambda = \nu P + \frac{c D^2}{2} + \frac{c_h}{2} (\bar m - \bar x)^2
+ \frac{\kappa}{2} (1 - \theta)^2 \bar m^2 .
$$

The mean does not depend on the demand, since the orders at $\bar m$ equal
$D$. As $T - t$ grows, $P(t)$ tends to $\sqrt{c (c_h + \kappa)}$, and in the
middle of a long horizon the finite-horizon equilibrium approaches this
one. It is the reference of `ErgodicSolver`.

## Discretisation

The solvers follow the finite-difference scheme of Achdou and
Capuzzo-Dolcetta[^3]. The state is truncated to a bounded interval
$[x_{\min}, x_{\max}]$ and both variables are discretised on uniform grids,

$$
x_i = x_{\min} + i \, h , \quad i = 0, \dots, N_x - 1 ,
\qquad
t_n = n \, \Delta t , \quad n = 0, \dots, N_t ,
$$

with $h = (x_{\max} - x_{\min}) / (N_x - 1)$ and $\Delta t = T / N_t$. These
are the classes [`Grid` and `TimeGrid`](api/core.md).

Time is discretised with implicit Euler steps. The gradient of the value
function enters through the one-sided differences
$(D^+ u)_i = (u_{i+1} - u_i) / h$ and $(D^- u)_i = (u_i - u_{i-1}) / h$,
and through a monotone upwind numerical Hamiltonian
$g(x_i, (D^+ u)_i, (D^- u)_i)$, which is nonincreasing in its first
difference and nondecreasing in its second. Linearised in $u$, the scheme
is the generator of a Markov chain on the grid[^7],

$$
(A u)_i = \left( \frac{b^\uparrow_i}{h} + \frac{\nu}{h^2} \right) (u_{i+1} - u_i)
+ \left( \frac{b^\downarrow_i}{h} + \frac{\nu}{h^2} \right) (u_{i-1} - u_i) ,
$$

with $b^\uparrow = -\partial_{q_1} g \ge 0$ and
$b^\downarrow = \partial_{q_2} g \ge 0$. Its off-diagonal entries are
nonnegative and its rows sum to zero. Both ends of the grid reflect, so no
rate leads out of it. The discrete FP operator is the transpose $A^\top$,
the adjoint of the linearised discrete HJB operator, and an implicit FP
step conserves the mass $h \sum_i m_i$ and keeps the density
nonnegative[^8].

The Hamiltonians of MeanFlux are separable, $H(x, p) = H_0(p) - \ell(x)$,
with a running cost $\ell$. For $H_0$ the scheme takes the numerical
Hamiltonian of Engquist and Osher[^11]. With the nonincreasing part
$H_\downarrow(p) = \int_0^p \min\big(H_0'(s), 0\big) \, ds$,

$$
g(q_1, q_2) = H_\downarrow(q_1) + H_0(q_2) - H_\downarrow(q_2) ,
\qquad
b^\uparrow = \big(-H_0'(q_1)\big)^+ , \quad b^\downarrow = \big(H_0'(q_2)\big)^+ .
$$

Opposite drifts are netted before the split, so the scheme adds the
numerical diffusion $\tfrac{h}{2} |H_0'|$ and not the sum of the separate
rates. The running cost enters through its exact average over each cell,
so a kink of $\ell$ at zero is integrated correctly whether or not zero is
a grid point.

Each implicit step of either equation is a tridiagonal linear system per
scenario and per node, with row $i$

$$
a_i \, x_{i-1} + b_i \, x_i + c_i \, x_{i+1} = d_i .
$$

The matrices $I - \Delta t \, A$ of the HJB steps are diagonally dominant
by rows, and their transposes, which the FP steps solve, by columns. Both
can be solved without pivoting[^5]. MeanFlux solves all of them at
once with a hybrid of parallel cyclic reduction and the Thomas
algorithm[^6]. Reduction levels split every system into independent
interleaved subsystems until there are enough of them to occupy the
device, and the Thomas algorithm then solves each subsystem in a few
sequential steps. The [API reference](api/numerics.md) gives the details.

## Fixed-point iteration

The HJB step from $t_{n+1}$ to $t_n$ reads the coupling cost at the density
of the later time, $f(x_i, m^{n+1})$, and the FP step is the adjoint of the
HJB step linearised at $u^n$. With this pairing the discrete system keeps
the duality of the continuous one, and it has at most one solution when
the coupling is monotone[^3].

An equilibrium is a fixed point of the map $\Phi$ that sends a density
trajectory $m$ to the density of the firms that respond optimally to it. One
evaluation of $\Phi$ is a backward sweep of HJB steps followed by a forward
sweep of FP steps. [`FixedPointSolver`](api/solvers.md) iterates

$$
m_{k+1} = (1 - \omega) \, m_k + \omega \, \Phi(m_k) ,
\qquad \omega \in (0, 1] ,
$$

which is the Picard iteration for $\omega = 1$ and a damped iteration for
$\omega < 1$[^12]. It stops when the largest residual of the discrete HJB
and FP equations, at the pair $(u_k, m_k)$, falls below a tolerance.

The relaxation that a game needs depends on its coupling cost and on the
grids. With `acceleration="aitken"` the solver chooses it for every
scenario and iteration by Aitken's $\Delta^2$ rule[^19], from the gaps
$r_k = \Phi(m_k) - m_k$ before and after a step,

$$
\omega_{k+1} = - \omega_k \,
\frac{\langle r_k , \, r_{k+1} - r_k \rangle}{\lVert r_{k+1} - r_k \rVert^2} ,
$$

kept in $[10^{-2}, 1]$, so that every iterate remains a convex combination
of densities.

## Convergence to the exact equilibrium

The implicit Euler steps and the one-sided differences have a truncation
error of first order in $\Delta t$ and $h$, so on a smooth solution the
errors should halve when both spacings are halved. The first figure
measures the observed order on the linear-quadratic game with
$\Delta t = h / 2$. The value function and the order rate are compared at
$t = 0$ in the bulk of the grid, away from the reflecting ends where the
truncated problem departs from the one on the whole line. The mean and the
variance of the density are compared at every time point.

<div class="mf-figure" data-figure="solver-convergence" data-src="../assets/figures/solvers.json"></div>
<p class="mf-caption">Largest errors of <code>FixedPointSolver</code>
against the Gaussian equilibrium of the mean-target game of the
<a href="api/coupling.md">coupling figure</a>, computed with MeanFlux at
build time on four grids, each half as fine as the one before. Every
error falls along the dashed line of slope one. The mass stays constant to
rounding and the density stays positive on every grid. Toggle a quantity,
and hover for the errors and the observed orders.</p>

The discrete ergodic system has the same first-order truncation error in
$h$. The second figure compares the solution of `ErgodicSolver` with the
stationary closed form at $\theta = -1$, where the coupling is monotone.
The value function, up to a constant, and the order rate are compared
within four standard deviations of the mean, and the density at every
grid point.

<div class="mf-figure" data-figure="ergodic-convergence" data-src="../assets/figures/ergodic.json"></div>
<p class="mf-caption">Largest errors of <code>ErgodicSolver</code> against
the Ornstein-Uhlenbeck equilibrium of the mean-target game, computed with
MeanFlux at build time on four grids, each half as fine as the one before.
Every error falls along the dashed line of slope one. The mean converges
faster than first order, and its largest error is listed under the chart
with that of the mass. Toggle a quantity, and hover for the errors and
the observed orders.</p>

## Shortage risk

Risk is measured on the equilibrium density. The stockout probability and
the expected backlog at time $t$ are

$$
\pi(t) = \int_{-\infty}^{0} m(t, x) \, dx ,
\qquad
B(t) = \int_{\mathbb{R}} x^- \, m(t, x) \, dx ,
$$

with $x^- = \max(-x, 0)$. The conditional value-at-risk of the shortfall at
level $\alpha \in (0, 1)$ uses the formula of Rockafellar and Uryasev[^4],

$$
\mathrm{CVaR}_\alpha = \min_{\eta \in \mathbb{R}} \left\{ \eta + \frac{1}{1 - \alpha} \int_{\mathbb{R}} \big( x^- - \eta \big)^+ \, m(T, x) \, dx \right\} .
$$

All three integrals are lower partial moments[^9] [^10],

$$
\mathrm{LPM}_k(a) = \int_{-\infty}^{a} (a - x)^k \, m(x) \, dx ,
$$

with $\pi = \mathrm{LPM}_0(0)$, $B = \mathrm{LPM}_1(0)$, and
$\int (x^- - \eta)^+ m \, dx = \mathrm{LPM}_1(-\eta)$ for $\eta \ge 0$. On the
grid the density is constant on each cell $[x_i - h/2, x_i + h/2]$, the
reading under which the upwind scheme conserves the mass $h \sum_i m_i$.
MeanFlux computes these moments exactly for that density at any threshold,
so the stockout threshold $x = 0$ need not be a grid point.

Without a coupling cost the stationary stockout probability of the
order-rate game has a closed form. Differentiating the ergodic HJB equation
in $x$ shows that $w = u'$ solves

$$
-\nu \, w'' + H_0'(w) \, w' = \ell'(x) .
$$

Multiply by the stationary density and integrate by parts. The left-hand
side becomes $\int w \, \big( -\nu \, m'' - (m \, H_0'(w))' \big) \, dx = 0$,
because $m$ solves the adjoint equation. Since $\ell' = c_h$ above zero and
$-c_b$ below it, this leaves $c_h (1 - \pi) = c_b \, \pi$, that is

$$
\pi = \frac{c_h}{c_h + c_b} ,
$$

the critical ratio of the newsvendor model[^20] [^13], whatever $H_0$ and
the volatility. The argument holds on the real line. On the grid the
scheme and the reflecting ends leave an error, which the figure measures.

<div class="mf-figure" data-figure="ergodic-newsvendor" data-src="../assets/figures/ergodic.json"></div>
<p class="mf-caption">Stationary densities and stockout probabilities of
four nodes without a coupling cost, solved by <code>ErgodicSolver</code>
and integrated with <code>lower_partial_moment</code> at build time. The
nodes differ in the ordering cost c, the demand D, the volatility
&sigma; and the fill factor &phi; of the
<a href="api/hamiltonians.md">order-rate Hamiltonian</a>, so their
densities differ, but for each cost pair the shaded mass below zero is
the same, and every point lies on the diagonal. The lower chart gives the
largest gap per node over the seven cost pairs on four grids. It falls
faster than first order, and the dashed line has slope two. Choose a
ratio or click a point, play the animation, and hover for the
values.</p>

[^1]: J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal of Mathematics*, 2(1), 229-260.
[^2]: M. Huang, R. P. Malhamé and P. E. Caines (2006). Large population stochastic dynamic games. *Communications in Information and Systems*, 6(3), 221-252.
[^3]: Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
[^4]: R. T. Rockafellar and S. Uryasev (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21-41.
[^5]: N. J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd edition, Section 9.5. SIAM.
[^6]: Y. Zhang, J. Cohen and J. D. Owens (2010). Fast tridiagonal solvers on the GPU. *Proceedings of the 15th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming*, 127-136.
[^7]: H. J. Kushner and P. Dupuis (2001). *Numerical Methods for Stochastic Control Problems in Continuous Time*, 2nd edition. Springer.
[^8]: Y. Achdou, J. Han, J.-M. Lasry, P.-L. Lions and B. Moll (2022). Income and wealth distribution in macroeconomics: a continuous-time approach. *The Review of Economic Studies*, 89(1), 45-86.
[^9]: V. S. Bawa (1975). Optimal rules for ordering uncertain prospects. *Journal of Financial Economics*, 2(1), 95-121.
[^10]: P. C. Fishburn (1977). Mean-risk analysis with risk associated with below-target returns. *The American Economic Review*, 67(2), 116-126.
[^11]: B. Engquist and S. Osher (1980). Stable and entropy satisfying approximations for transonic flow calculations. *Mathematics of Computation*, 34(149), 45-75.
[^12]: Y. Achdou and M. Laurière (2020). Mean field games and applications: numerical aspects. In *Mean Field Games*, Lecture Notes in Mathematics 2281, 249-307. Springer.
[^13]: P. H. Zipkin (2000). *Foundations of Inventory Management*. McGraw-Hill.
[^14]: M. Huang, P. E. Caines and R. P. Malhamé (2007). Large-population cost-coupled LQG problems with nonuniform agents: individual-mass behavior and decentralized $\varepsilon$-Nash equilibria. *IEEE Transactions on Automatic Control*, 52(9), 1560-1571.
[^15]: A. Bensoussan, J. Frehse and P. Yam (2013). *Mean Field Games and Mean Field Type Control Theory*. SpringerBriefs in Mathematics. Springer.
[^16]: J. R. Norris (1997). *Markov Chains*, Section 3.5. Cambridge University Press.
[^17]: P. Cardaliaguet, J.-M. Lasry, P.-L. Lions and A. Porretta (2012). Long time average of mean field games. *Networks and Heterogeneous Media*, 7(2), 279-301.
[^18]: M. Bardi (2012). Explicit solutions of some linear-quadratic mean field games. *Networks and Heterogeneous Media*, 7(2), 243-261.
[^19]: B. M. Irons and R. C. Tuck (1969). A version of the Aitken accelerator for computer iteration. *International Journal for Numerical Methods in Engineering*, 1(3), 275-277. The form used here is the dynamic relaxation of U. Küttler and W. A. Wall (2008). Fixed-point fluid-structure interaction solvers with dynamic relaxation. *Computational Mechanics*, 43, 61-72.
[^20]: K. J. Arrow, T. Harris and J. Marschak (1951). Optimal inventory policy. *Econometrica*, 19(3), 250-272.
