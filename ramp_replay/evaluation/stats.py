"""Small exact statistics, so every published rate comes with an interval."""
from __future__ import annotations

from math import comb, exp, lgamma, log, sqrt


def wilson(hits, n, z=1.96):
    """95% interval for a share. (0, 1) when there is nothing to go on."""
    if n == 0:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def _gamma_cdf(a, x):
    if x <= 0:
        return 0.0
    if x < a + 1:
        term = total = 1 / a
        n = a
        while term > total * 1e-13:
            n += 1
            term *= x / n
            total += term
        return total * exp(-x + a * log(x) - lgamma(a))
    b, c = x + 1 - a, 1e300
    d = h = 1 / b
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = 1 / max(abs(an * d + b), 1e-300) * (1 if an * d + b > 0 else -1)
        c = b + an / c
        h *= d * c
        if abs(d * c - 1) < 1e-13:
            break
    return 1 - exp(-x + a * log(x) - lgamma(a)) * h


def _gamma_quantile(p, a):
    lo, hi = 0.0, a + 10 * sqrt(a) + 20
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _gamma_cdf(a, mid) < p else (lo, mid)
    return (lo + hi) / 2


def poisson_rate(count, exposure, level=.95):
    """Events per unit of exposure with an exact interval. With no events the low end is 0 and the high end is not."""
    if exposure <= 0:
        return dict(rate=None, low=None, high=None, count=count, exposure=exposure)
    a = (1 - level) / 2
    low = _gamma_quantile(a, count) if count else 0.0
    return dict(rate=count / exposure, low=low / exposure, high=_gamma_quantile(1 - a, count + 1) / exposure, count=count, exposure=exposure)


def weighted_poisson(counts, weights, level=.95):
    """Sum of weight x count with the Fay and Feuer interval. This is how sampled minutes become a whole shift."""
    total = sum(c * w for c, w in zip(counts, weights))
    var, top, a = sum(c * w * w for c, w in zip(counts, weights)), max(weights), (1 - level) / 2
    low = _gamma_quantile(a, total ** 2 / var) * var / total if total else 0.0
    v2, t2 = var + top ** 2, total + top
    return total, low, _gamma_quantile(1 - a, t2 ** 2 / v2) * v2 / t2


def rate_change(count_a, exposure_a, count_b, exposure_b):
    """Two-sided exact p-value that two Poisson rates are equal, and the ratio b / a."""
    n = count_a + count_b
    if n == 0 or exposure_a <= 0 or exposure_b <= 0:
        return None, 1.0
    share = exposure_b / (exposure_a + exposure_b)
    chance = [comb(n, k) * share ** k * (1 - share) ** (n - k) for k in range(n + 1)] if n < 900 else None
    if chance is None:
        z = (count_b - n * share) / sqrt(n * share * (1 - share))
        from math import erfc
        p = erfc(abs(z) / sqrt(2))
    else:
        p = min(1.0, sum(c for c in chance if c <= chance[count_b] * (1 + 1e-9)))
    ratio = (count_b / exposure_b) / (count_a / exposure_a) if count_a else float("inf")
    return ratio, p
