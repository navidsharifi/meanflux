"""Tolerances shared by the test suite.

A test that compares two floating-point computations of the same quantity
takes its tolerance from here, so that "equal up to rounding" means the same
thing in every test file. A test that compares a Monte Carlo estimate with
its expectation takes its confidence band from here as well.
"""

import math

import torch


def rounding_tolerance(dtype: torch.dtype, *, multiple: float = 1e3) -> float:
    """Return a tolerance for two results that differ by rounding only.

    Args:
        dtype: Floating-point dtype of the compared tensors.
        multiple: Number of units of machine epsilon to allow. The default
            covers a few hundred well-conditioned operations.

    Returns:
        `multiple` times the machine epsilon of `dtype`, which is about
        `2.2e-13` for `float64` and `1.2e-4` for `float32` by default.
    """
    return multiple * torch.finfo(dtype).eps


def confidence_band(
    samples: torch.Tensor, *, confidence_level: float = 0.9999
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return the mean of independent samples and the half-width of its band.

    The first dimension of `samples` runs over $n$ independent samples, and
    every remaining entry is one quantity that a test compares with its
    expectation. The half-width of an entry is its standard error times the
    quantile of Student's t distribution with $n - 1$ degrees of freedom at
    $1 - \alpha / (2k)$, with $k$ the number of entries and $\alpha$ one
    minus `confidence_level`. This is the Bonferroni correction (Dunn,
    1961). For samples that are close to normal, all $k$ expectations then
    lie within their half-widths of the means with probability at least
    `confidence_level`, whatever the dependence between the entries. A test
    with a seeded generator is deterministic, and the level bounds how often
    it would fail on a new random stream.

    Args:
        samples: Independent samples, shape `(n, *shape)` with $n \ge 2$.
        confidence_level: Probability that every expectation lies in its
            band, in $(0, 1)$.

    Returns:
        The sample mean and the half-width of its confidence band, both of
        shape `shape`, with the dtype and device of `samples`.

    References:
        O. J. Dunn (1961). Multiple comparisons among means. *Journal of the
        American Statistical Association*, 56(293), 52-64.
    """
    # SciPy is a test dependency only, imported where it is used, as in
    # `tests/oracles.py`.
    from scipy import stats

    count = samples.shape[0]
    comparisons = max(samples[0].numel(), 1)
    tail = 0.5 * (1.0 - confidence_level) / comparisons
    multiple = float(stats.t.isf(tail, count - 1))
    error = samples.std(dim=0) / math.sqrt(count)
    return samples.mean(dim=0), multiple * error
