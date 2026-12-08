"""DEAP primitive set, vectorized evaluation and tree simplification.

Terminals are the six normalized data features (``L_x, L_y, PPL, IFD, H_y,
D_div``) plus an ephemeral random constant in ``[-1, 1]``. Functions are
``add, sub, mul, aq, protected_log, sqrt_abs, max, min``.

``aq(a, b) = a / sqrt(1 + b^2)`` (analytic quotient) replaces protected
division: it is smooth and defined everywhere, so no discontinuity appears
when the denominator crosses zero.

Trees are evaluated with an explicit stack (no ``eval``), which also exposes
the output of every sub-tree (needed by semantic hoist mutation).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from deap import gp

from src.preprocessing.feature_extraction import FEATURE_NAMES

if TYPE_CHECKING:
    from src.gp.proxy_evaluator import CandidateResult

LOG_EPS = 1e-6
ERC_RANGE = (-1.0, 1.0)
ERC_NAME = "erc"
OUTPUT_CLIP = 1e12

Node = tuple[Any, ...]  # ("fn", name, children) | ("arg", name) | ("const", value)
_ARG_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def add(a: Any, b: Any) -> Any:
    """Sum."""
    return np.add(a, b)


def sub(a: Any, b: Any) -> Any:
    """Difference."""
    return np.subtract(a, b)


def mul(a: Any, b: Any) -> Any:
    """Product."""
    return np.multiply(a, b)


def aq(a: Any, b: Any) -> Any:
    """Analytic quotient ``a / sqrt(1 + b^2)`` (overflow-safe via hypot)."""
    with np.errstate(all="ignore"):
        return np.divide(a, np.hypot(1.0, b))


def protected_log(a: Any) -> Any:
    """``log(|a| + 1e-6)``; defined for every real input."""
    return np.log(np.abs(a) + LOG_EPS)


def sqrt_abs(a: Any) -> Any:
    """``sqrt(|a|)``."""
    return np.sqrt(np.abs(a))


def maximum(a: Any, b: Any) -> Any:
    """Element-wise maximum."""
    return np.maximum(a, b)


def minimum(a: Any, b: Any) -> Any:
    """Element-wise minimum."""
    return np.minimum(a, b)


FUNCTION_TABLE: dict[str, tuple[Callable[..., Any], int]] = {
    "add": (add, 2),
    "sub": (sub, 2),
    "mul": (mul, 2),
    "aq": (aq, 2),
    "protected_log": (protected_log, 1),
    "sqrt_abs": (sqrt_abs, 1),
    "max": (maximum, 2),
    "min": (minimum, 2),
}
COMMUTATIVE = frozenset({"add", "mul", "max", "min"})


def _random_constant() -> float:
    """Ephemeral constant generator (uses the global ``random`` for seeding)."""
    return random.uniform(*ERC_RANGE)


def make_pset(name: str = "GP") -> gp.PrimitiveSet:
    """Build the primitive set (safe to call repeatedly)."""
    pset = gp.PrimitiveSet(name, len(FEATURE_NAMES))
    pset.renameArguments(**{f"ARG{i}": n for i, n in enumerate(FEATURE_NAMES)})
    for fname, (func, arity) in FUNCTION_TABLE.items():
        pset.addPrimitive(func, arity, name=fname)
    pset.addEphemeralConstant(ERC_NAME, _random_constant)
    return pset


class GPIndividual(gp.PrimitiveTree):
    """A GP tree that carries its proxy evaluation ``result``."""

    def __init__(self, content: Sequence[Any]) -> None:
        """Create a tree from prefix-ordered nodes."""
        super().__init__(content)
        self.result: CandidateResult | None = None


def sanitize(values: Any) -> Any:
    """Replace NaN/inf and clip to ``±OUTPUT_CLIP``."""
    return np.clip(
        np.nan_to_num(values, nan=0.0, posinf=OUTPUT_CLIP, neginf=-OUTPUT_CLIP),
        -OUTPUT_CLIP,
        OUTPUT_CLIP,
    )


def evaluate_nodes(
    tree: Sequence[Any], X: np.ndarray, keep_all: bool = False
) -> list[np.ndarray] | np.ndarray:
    """Evaluate a tree on feature matrix ``X`` of shape ``(N, 6)``.

    Args:
        tree: Prefix-ordered nodes (a ``PrimitiveTree``).
        X: Feature matrix with columns in ``FEATURE_NAMES`` order.
        keep_all: Return the output of every node (prefix index order)
            instead of only the root output.

    Returns:
        Root output of shape ``(N,)``, or a list of per-node outputs.
    """
    n = X.shape[0]
    stack: list[np.ndarray] = []
    outputs: list[np.ndarray | None] = [None] * len(tree) if keep_all else []
    with np.errstate(all="ignore"):
        for i in range(len(tree) - 1, -1, -1):
            node = tree[i]
            if isinstance(node, gp.Primitive):
                args = [stack.pop() for _ in range(node.arity)]
                func = FUNCTION_TABLE[node.name][0]
                out = np.broadcast_to(sanitize(func(*args)), (n,))
            elif isinstance(node.value, str):
                out = X[:, _ARG_INDEX[node.value]]
            else:
                out = np.broadcast_to(np.float64(node.value), (n,))
            stack.append(out)
            if keep_all:
                outputs[i] = out
    if keep_all:
        return outputs  # type: ignore[return-value]
    return np.array(stack[0], dtype=np.float64)


def evaluate_tree(tree: Sequence[Any], X: np.ndarray) -> np.ndarray:
    """Per-sample scores ``f(x)`` of shape ``(N,)`` (always finite)."""
    return evaluate_nodes(tree, X)  # type: ignore[return-value]


def to_nested(tree: Sequence[Any]) -> Node:
    """Convert a prefix tree into a nested tuple structure."""

    def parse(i: int) -> tuple[Node, int]:
        node = tree[i]
        if isinstance(node, gp.Primitive):
            children: list[Node] = []
            j = i + 1
            for _ in range(node.arity):
                child, j = parse(j)
                children.append(child)
            return ("fn", node.name, tuple(children)), j
        if isinstance(node.value, str):
            return ("arg", node.value), i + 1
        return ("const", float(node.value)), i + 1

    return parse(0)[0]


def _make_constant(pset: gp.PrimitiveSet, value: float) -> gp.Terminal:
    """Instantiate an ERC terminal holding ``value``."""
    cls = pset.mapping.get(ERC_NAME)
    if cls is None:
        raise ValueError("Primitive set has no ephemeral constant")
    instance = cls()
    instance.value = float(value)
    return instance


def from_nested(
    node: Node, pset: gp.PrimitiveSet, cls: type[GPIndividual] = GPIndividual
) -> GPIndividual:
    """Rebuild a tree from :func:`to_nested` output."""
    flat: list[Any] = []

    def emit(current: Node) -> None:
        if current[0] == "fn":
            flat.append(pset.mapping[current[1]])
            for child in current[2]:
                emit(child)
        elif current[0] == "arg":
            flat.append(pset.mapping[current[1]])
        else:
            flat.append(_make_constant(pset, current[1]))

    emit(node)
    return cls(flat)


def tree_to_tokens(tree: Sequence[Any]) -> list[list[Any]]:
    """JSON-serializable prefix tokens (exact float round trip)."""
    tokens: list[list[Any]] = []
    for node in tree:
        if isinstance(node, gp.Primitive):
            tokens.append(["fn", node.name])
        elif isinstance(node.value, str):
            tokens.append(["arg", node.value])
        else:
            tokens.append(["const", float(node.value)])
    return tokens


def tokens_to_tree(
    tokens: Sequence[Sequence[Any]],
    pset: gp.PrimitiveSet,
    cls: type[GPIndividual] = GPIndividual,
) -> GPIndividual:
    """Inverse of :func:`tree_to_tokens`."""
    flat = [
        _make_constant(pset, tok[1]) if tok[0] == "const" else pset.mapping[tok[1]]
        for tok in tokens
    ]
    return cls(flat)


def _is_const(node: Node, value: float) -> bool:
    return node[0] == "const" and node[1] == value


def simplify_nested(node: Node) -> Node:
    """Bottom-up algebraic simplification (semantics preserving).

    Rules: constant folding; ``a+0, 0+a, a-0, a*1, 1*a, aq(a,0) -> a``;
    ``a*0, 0*a, aq(0,b) -> 0``; ``a-a -> 0``; ``max(a,a), min(a,a) -> a``.
    """
    if node[0] != "fn":
        return node
    name = node[1]
    children = tuple(simplify_nested(child) for child in node[2])
    if all(child[0] == "const" for child in children):
        func = FUNCTION_TABLE[name][0]
        with np.errstate(all="ignore"):
            value = float(sanitize(func(*[child[1] for child in children])))
        return ("const", value)

    if len(children) == 2:
        a, b = children
        if name == "add":
            if _is_const(b, 0.0):
                return a
            if _is_const(a, 0.0):
                return b
        elif name == "sub":
            if _is_const(b, 0.0):
                return a
            if a == b:
                return ("const", 0.0)
        elif name == "mul":
            if _is_const(a, 0.0) or _is_const(b, 0.0):
                return ("const", 0.0)
            if _is_const(b, 1.0):
                return a
            if _is_const(a, 1.0):
                return b
        elif name == "aq":
            if _is_const(a, 0.0):
                return ("const", 0.0)
            if _is_const(b, 0.0):
                return a
        elif name in ("max", "min") and a == b:
            return a
    return ("fn", name, children)


def simplify(tree: Sequence[Any], pset: gp.PrimitiveSet) -> GPIndividual:
    """Return a simplified copy of ``tree`` (``result`` is reset)."""
    return from_nested(simplify_nested(to_nested(tree)), pset)


def canonical_string(node: Node | Sequence[Any]) -> str:
    """Canonical text of a tree; commutative operands are sorted.

    Accepts a nested node or a ``PrimitiveTree``. Two trees that differ only
    by operand order of ``add/mul/max/min`` share the same string.
    """
    if not (isinstance(node, tuple) and node and node[0] in ("fn", "arg", "const")):
        node = to_nested(node)  # type: ignore[arg-type]
    if node[0] == "arg":
        return str(node[1])
    if node[0] == "const":
        return f"{node[1]:.6g}"
    parts = [canonical_string(child) for child in node[2]]
    if node[1] in COMMUTATIVE:
        parts.sort()
    return f"{node[1]}({', '.join(parts)})"


def node_count(tree: Sequence[Any]) -> int:
    """Number of nodes ``|T|``."""
    return len(tree)
