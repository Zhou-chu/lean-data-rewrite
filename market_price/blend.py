"""Exact calibration on a specified decimal lattice."""
from dataclasses import dataclass
from fractions import Fraction

REGIONS = ("R1", "R2", "R3", "R4", "R5")
WEIGHTS = dict(zip(REGIONS, map(lambda n: Fraction(n, 100), (36, 5, 30, 6, 23))))


@dataclass(frozen=True)
class Moments:
    energy: int = 0
    rr: int = 0
    rd: int = 0
    dd: int = 0

    def __add__(self, other):
        return Moments(
            self.energy + other.energy, self.rr + other.rr,
            self.rd + other.rd, self.dd + other.dd,
        )


def collect(rows):
    buckets = {region: [0, 0, 0, 0] for region in REGIONS}
    for region, y, low, high in rows:
        r, d = y - low, high - low
        bucket = buckets[region]
        bucket[0] += y * y
        bucket[1] += r * r
        bucket[2] += r * d
        bucket[3] += d * d
    return {region: Moments(*bucket) for region, bucket in buckets.items()}


def coefficients(moments):
    # R(α) = A α² - 2 B α + C, with region-wise normalization.
    a = b = c = Fraction(0)
    for region, weight in WEIGHTS.items():
        stats = moments[region]
        if stats.energy <= 0:
            raise ValueError(f"{region} has zero price energy in this fold")
        factor = weight / stats.energy
        a += factor * stats.dd
        b += factor * stats.rd
        c += factor * stats.rr
    return a, b, c


def _at(coeff, k, grid):
    if grid < 1 or not 0 <= k <= grid:
        raise ValueError("expected 0 <= k <= grid with positive grid")
    a, b, c = coeff
    alpha = Fraction(k, grid)
    return (a * alpha - 2 * b) * alpha + c


def risk_at(moments, k, grid):
    return _at(coefficients(moments), k, grid)


def best_grid_weight(moments, grid):
    if grid < 1:
        raise ValueError("grid must be positive")
    coeff = coefficients(moments)
    a, b, _ = coeff
    if a == 0:
        return 0
    vertex = min(max(b / a, 0), 1) * grid
    left = vertex.numerator // vertex.denominator
    right = min(left + 1, grid)
    return min((left, right), key=lambda k: _at(coeff, k, grid))


def direct_grid_risk(rows, k, grid):
    largest = {region: 0 for region in REGIONS}
    energy = largest.copy()
    for region, y, low, high in rows:
        error = grid * (y - low) - k * (high - low)
        largest[region] += error * error
        energy[region] += y * y
    if any(value <= 0 for value in energy.values()):
        raise ValueError("a region has zero price energy in this fold")
    return sum(
        WEIGHTS[region] * Fraction(largest[region], grid * grid * energy[region])
        for region in REGIONS
    )


def scan_grid(rows, grid):
    return min(range(grid + 1), key=lambda k: direct_grid_risk(rows, k, grid))
