"""Trusted adapter for an integer quadratic accumulated by region."""
from itertools import product
from typing import NamedTuple

from .blend import REGIONS, best_grid_weight, collect, direct_grid_risk, risk_at

BINDING = "market-price.integer-residual-v1"
CONTRACT = "python-int;decimal-scale-1000000;fixed-regions-v1;positive-fold-energy"


class Candidate(NamedTuple):
    rr: int
    rd: int
    dd: int

    @classmethod
    def parse(cls, obj):
        if not isinstance(obj, dict) or set(obj) != {"rr", "rd", "dd"}:
            raise ValueError("candidate must contain exactly rr, rd and dd")
        if any(type(value) is not int or abs(value) > 16 for value in obj.values()):
            raise ValueError("coefficients must be integers between -16 and 16")
        return cls(obj["rr"], obj["rd"], obj["dd"])


class QuadraticFamily:
    binding = BINDING
    contract = CONTRACT
    source_files = ("MarketPrice/Blend.lean", "market_price/blend.py",
                    "market_price/rule.py", "market_price/dispatch.py", "market_price/models.py")
    prompt = {
        "goal": "Rewrite (g*r-k*d)^2 using the supplied three monomials over Int.",
        "terms": {"rr": "g*g*r*r", "rd": "g*k*r*d", "dd": "k*k*d*d"},
        "reply": {"rr": "integer", "rd": "integer", "dd": "integer"},
    }
    theorems = (
        "candidate_eq", "adapter_eq", "MarketPrice.collect_append",
        "MarketPrice.merge_assoc", "MarketPrice.merge_comm",
        "MarketPrice.expanded_eq_direct", "MarketPrice.completed_square",
        "MarketPrice.objective_order_iff_distance",
    )

    @staticmethod
    def parse(candidate):
        return Candidate.parse(candidate)

    @staticmethod
    def encode(candidate):
        return candidate._asdict()

    @staticmethod
    def counterexample(candidate):
        for r, d, k, g in product((-2, -1, 0, 1, 2), repeat=4):
            expected = (g * r - k * d)**2
            proposed = candidate.rr*g*g*r*r + candidate.rd*g*k*r*d + candidate.dd*k*k*d*d
            if expected != proposed:
                return {"r": r, "d": d, "k": k, "g": g, "direct": expected, "proposed": proposed}
        return None

    @classmethod
    def lean_source(cls, candidate):
        rr, rd, dd = candidate
        axioms = "\n".join(f"#print axioms {name}" for name in cls.theorems)
        return f"""import MarketPrice.Blend
set_option warningAsError true

theorem candidate_eq (r d k g : Int) :
    (g * r - k * d) * (g * r - k * d) =
      ({rr}) * g * g * r * r + ({rd}) * g * k * r * d + ({dd}) * k * k * d * d := by
  grind

theorem adapter_eq (s : MarketPrice.Moments) (k g : Int) :
    ({rr}) * g * g * s.rr + ({rd}) * g * k * s.rd + ({dd}) * k * k * s.dd =
      MarketPrice.expanded s k g := by
  simp only [MarketPrice.expanded]
  grind

{axioms}
"""

    @staticmethod
    def check_adapter(_candidate):
        cases = [
            [(-7, -2, -8), (11, 3, 23)],
            [(100, 0, 10)],
            [(1, 2, 3)],
            [(4, 2, 2)],
            [(3, 2, 4)],
            [(1, 10**40, -10**40), (-10**30, 10**30, 10**30)],
        ]
        count = 0
        for setup, grid in product(cases, (1, 3, 7, 100)):
            rows = [(r, y, low, high) for r in REGIONS for y, low, high in setup]
            stats = collect(rows)
            risks = [direct_grid_risk(rows, k, grid) for k in range(grid + 1)]
            if any(risk_at(stats, k, grid) != risk for k, risk in enumerate(risks)):
                raise ValueError("adapter numerical replay differs from direct row evaluation")
            if best_grid_weight(stats, grid) != min(range(grid + 1), key=risks.__getitem__):
                raise ValueError("adapter winner differs from direct row evaluation")
            count += len(risks)
        return count
