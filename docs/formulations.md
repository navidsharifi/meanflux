---
icon: lucide/sigma
---

# Mathematical formulations

This page states the equations that MeanFlux discretises. It currently
covers the general mean field game system in one state dimension and the
definitions of the shortage-risk functionals. The supply-chain model and
the coupling between tiers will be documented here as the corresponding
solvers are released.

## Notation

| Symbol | Meaning |
| --- | --- |
| $x \in \mathbb{R}$ | Inventory level of a firm. A negative value is a backlog. |
| $m(t, x)$ | Density of the inventory levels in the population at time $t$. |
| $u(t, x)$ | Value function of a representative firm. |
| $\sigma$, $\nu = \sigma^2 / 2$ | Volatility and the diffusion coefficient it gives. |
| $H(x, p)$ | Hamiltonian. |
| $T$ | Time horizon. |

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
stationary density.

## Uniqueness

Suppose $H$ is strictly convex in $p$ and the coupling is monotone, that is

$$
\int \big( f(x, m_1) - f(x, m_2) \big) \, \big( m_1(x) - m_2(x) \big) \, dx \ge 0
$$

for all densities $m_1$ and $m_2$. Then the system has at most one
classical solution[^1].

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
