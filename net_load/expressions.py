"""Bounded affine expressions compiled by the same AST to Python, Lean and SQL."""
import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Affine:
    text: str
    tree: ast.AST

    @classmethod
    def parse(cls, text):
        if not isinstance(text, str) or len(text) > 100:
            raise ValueError("expected a short arithmetic expression")
        try:
            tree = ast.parse(text.strip(), mode="eval").body
        except SyntaxError as error:
            raise ValueError("invalid arithmetic expression") from error
        expr = cls(ast.unparse(tree), tree)
        expr.render({"state": "state", "old": "old", "new": "new"})
        return expr

    def _walk(self, node, var, lit, combine):
        if isinstance(node, ast.Name) and node.id in {"state", "old", "new"}:
            return var(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 16:
            return lit(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return combine(isinstance(node.op, ast.Add),
                           self._walk(node.left, var, lit, combine),
                           self._walk(node.right, var, lit, combine))
        raise ValueError("expressions use state, old, new, small constants and binary +/-")

    def render(self, names, *, hugeint_literals=False):
        literal = (lambda n: f"{n}::HUGEINT") if hugeint_literals else str
        return self._walk(self.tree, names.__getitem__, literal,
                          lambda add, a, b: f"({a} {'+' if add else '-'} {b})")

    def evaluate(self, state, old, new):
        return self._walk(self.tree, {"state": state, "old": old, "new": new}.__getitem__, int,
                          lambda add, a, b: a + b if add else a - b)

    def lean_tree(self):
        return self._walk(self.tree, lambda name: f"(.leaf {name})", lambda n: f"(.leaf {n})",
                          lambda add, left, right: f"(.{'add' if add else 'sub'} {left} {right})")


MISSING = {
    "observed == 0": ("n = 0", "observed = 0", lambda total, n: n == 0),
    "observed <= 0": ("n ≤ 0", "observed <= 0", lambda total, n: n <= 0),
    "observed < 1": ("n < 1", "observed < 1", lambda total, n: n < 1),
    "total == 0": ("_total = 0", "total = 0", lambda total, n: total == 0),
    "False": ("False", "FALSE", lambda total, n: False),
}
