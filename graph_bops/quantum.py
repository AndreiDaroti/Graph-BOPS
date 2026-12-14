"""Clifford+T IR, paper §4.1 grid conventions and independent verifiers.

Columns are zero based. A CX has ordered operands (control, target).
Multiple CXs per column cannot be paired unambiguously with only ±6.
The clean-room codebook is one fixed solution to the paper's constraints.
It does not assume knowledge of the authors' particular basis.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import re
import subprocess
import sys

import numpy as np


SINGLE = ("h", "s", "sdg", "t", "tdg")
TOKEN_IDS = (0, 1, 2, 3, 4, 5, -6, 6)
_CONTROL, _TARGET = -6, 6


def _index(value):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value < 0):
        raise ValueError(f"expected a nonnegative integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    time: int

    def __post_init__(self):
        if self.name not in (*SINGLE, "cx"):
            raise ValueError(f"unsupported gate {self.name!r}")
        qs = tuple(map(_index, self.qubits))
        if len(qs) != (2 if self.name == "cx" else 1) or len(set(qs)) != len(qs):
            raise ValueError(f"invalid operands {qs} for {self.name}")
        object.__setattr__(self, "qubits", qs)
        object.__setattr__(self, "time", _index(self.time))


@dataclass(frozen=True)
class Circuit:
    n_qubits: int
    gates: tuple[Gate, ...] = ()

    def __post_init__(self):
        n = _index(self.n_qubits)
        gates = tuple(self.gates)
        if not n or any(not isinstance(g, Gate) for g in gates):
            raise ValueError("expected positive width and Gate records")
        # Preserve simultaneous gate IDs under wire relabeling.
        gates = tuple(sorted(gates, key=lambda g: g.time))
        occupied, cx_columns = set(), set()
        for g in gates:
            if g.name == "cx":
                if g.time in cx_columns:
                    raise ValueError("multiple CX pairs in one column")
                cx_columns.add(g.time)
            for q in g.qubits:
                if q >= n or (q, g.time) in occupied:
                    raise ValueError(f"unavailable cell {(q, g.time)}")
                occupied.add((q, g.time))
        object.__setattr__(self, "n_qubits", n)
        object.__setattr__(self, "gates", gates)

    @property
    def depth(self):
        return self.gates[-1].time + 1 if self.gates else 0

    @property
    def size(self):
        return len(self.gates)


def permute(circuit: Circuit, permutation) -> Circuit:
    """Relabel wire q as permutation[q], preserving ordered CX roles."""
    p = tuple(map(_index, permutation))
    if sorted(p) != list(range(circuit.n_qubits)):
        raise ValueError("expected a bijection on all wires")
    return Circuit(len(p), tuple(Gate(g.name, tuple(p[q] for q in g.qubits), g.time)
                                 for g in circuit.gates))


def tokens(circuit: Circuit, depth=None) -> np.ndarray:
    d = circuit.depth if depth is None else _index(depth)
    if d < circuit.depth:
        raise ValueError("would drop a gate")
    grid = np.zeros((circuit.n_qubits, d), dtype=np.int8)
    for g in circuit.gates:
        if g.name == "cx":
            grid[list(g.qubits), g.time] = _CONTROL, _TARGET
        else:
            grid[g.qubits[0], g.time] = SINGLE.index(g.name) + 1
    return grid


def batch_tokens(circuits, depth=None) -> np.ndarray:
    """Pad only time. Widths must match so padded wires cannot be optimized."""
    cs = tuple(circuits)
    if not cs or len({c.n_qubits for c in cs}) != 1:
        raise ValueError("expected a nonempty batch of equal width")
    d = max(c.depth for c in cs) if depth is None else depth
    return np.stack([tokens(c, d) for c in cs])


def _grid(grid):
    a = np.asarray(grid)
    if a.dtype.kind not in "iu" or not np.isin(a, TOKEN_IDS).all():
        raise ValueError("expected valid integer token IDs")
    return a.astype(np.int8, copy=False)


def resize(grid, depth: int) -> np.ndarray:
    """Pad or crop a (Q,D) or (B,Q,D) token grid, keeping every gate."""
    a, d = _grid(grid), _index(depth)
    if a.ndim not in (2, 3) or np.any(a[..., d:]):
        raise ValueError("invalid grid shape or nonempty cropped suffix")
    out = np.zeros((*a.shape[:-1], d), dtype=a.dtype)
    out[..., :a.shape[-1]] = a[..., :d]
    return out


def from_tokens(grid) -> Circuit:
    """Parse one grid, rejecting dangling, cross-column and ambiguous roles."""
    a = _grid(grid)
    if a.ndim != 2:
        raise ValueError("expected a (Q,D) token grid")
    gates = []
    for t, column in enumerate(a.T):
        controls = np.flatnonzero(column == _CONTROL)
        targets = np.flatnonzero(column == _TARGET)
        if len(controls) != len(targets) or len(controls) > 1:
            raise ValueError(f"invalid CX pairing in column {t}")
        for q in np.flatnonzero(column):
            token = int(column[q])
            if token == _CONTROL:
                gates.append(Gate("cx", (q, targets[0]), t))
            elif token != _TARGET:
                gates.append(Gate(SINGLE[token - 1], (q,), t))
    return Circuit(a.shape[0], tuple(gates))


def _helmert():
    # Eight orthogonal contrasts of nine coordinates, each with norm 3.
    rows = np.zeros((8, 9), dtype=np.float64)
    for k in range(1, 9):
        rows[k - 1, :k] = 1
        rows[k - 1, k] = -k
        rows[k - 1] *= 3 / np.sqrt(k * (k + 1))
    return rows.astype(np.float32)


CODEBOOK = _helmert()
CODEBOOK.flags.writeable = False


def embed(grid) -> np.ndarray:
    """Encode individual tokens or arbitrary batches along a new last axis."""
    a = _grid(grid)
    return CODEBOOK[np.where(a == _CONTROL, 6, np.where(a == _TARGET, 7, a))]


def decode(x) -> np.ndarray:
    """Cellwise cosine argmax. Ties (including zero) resolve in TOKEN_IDS order.

    Run from_tokens on each result before acceptance to validate CX pairing.
    """
    x = np.asarray(x)
    if (x.shape[-1:] != (9,) or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()):
        raise ValueError("expected finite real values with nine channels")
    x = x.astype(np.float64, copy=False)
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    x = x / np.where(scale > 0, scale, 1)
    # The input norm is a positive common denominator for nonzero cells.
    basis = CODEBOOK.astype(np.float64)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    return np.asarray(TOKEN_IDS, dtype=np.int8)[np.argmax(x @ basis.T, axis=-1)]


def to_qasm(circuit: Circuit) -> str:
    """Emit OpenQASM 2 with harmless timing comments for lossless reload."""
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circuit.n_qubits}];"]
    for gate in circuit.gates:
        qs = ", ".join(f"q[{q}]" for q in gate.qubits)
        lines.append(f"{gate.name} {qs}; // bops-column={gate.time}")
    return "\n".join(lines) + "\n"


def from_qasm(text: str) -> Circuit:
    """Strict flat OpenQASM 2 subset, one qreg, explicit indexed operands.

    Default to one statement per column. Timing comments can preserve idle
    gaps and simultaneous disjoint gates but cannot change execution order.
    """
    lines, times, count = [], {}, 0
    for line in text.splitlines():
        code, _, comment = line.partition("//")
        lines.append(code)
        count += code.count(";")
        if comment.strip().startswith("bops-column="):
            m = re.fullmatch(r"bops-column=([0-9]+)", comment.strip())
            if not m or not code.rstrip().endswith(";"):
                raise ValueError("bad timing annotation")
            times[count - 1] = int(m[1])
    parts = [s.strip() for s in "\n".join(lines).split(";")]
    if (parts[-1] or len(parts) < 3 or
            not re.fullmatch(r"OPENQASM\s+2\.0", parts[0])):
        raise ValueError("expected OpenQASM 2.0 and semicolon-terminated statements")
    first = 2 if re.fullmatch(r'include\s+"qelib1\.inc"', parts[1]) else 1
    decl = re.fullmatch(r"qreg\s+([a-z][a-zA-Z0-9_]*)\s*\[\s*([0-9]+)\s*\]", parts[first])
    if not decl or any(i <= first for i in times):
        raise ValueError("expected a single quantum register")
    reg, n = decl.groups()
    gates = []
    t = -1
    for i, statement in enumerate(parts[first + 1:-1], start=first + 1):
        fields = statement.split(None, 1)
        if len(fields) != 2:
            raise ValueError(f"invalid statement {statement!r}")
        name, args = fields
        qs = []
        for operand in args.split(","):
            m = re.fullmatch(rf"{reg}\s*\[\s*([0-9]+)\s*\]", operand.strip())
            if not m:
                raise ValueError(f"invalid operand {operand!r}")
            qs.append(int(m[1]))
        if times.get(i, t + 1) < t:
            raise ValueError("timing annotation would reorder gates")
        t = times.get(i, t + 1)
        gates.append(Gate(name, tuple(qs), t))
    return Circuit(int(n), tuple(gates))


DENSE_LIMIT = 10
EXACT_LIMIT = 8
NUMERIC_TOL = 1e-10
ZX_TIMEOUT_S = 10.0


def unitary(circuit: Circuit) -> np.ndarray:
    """All basis inputs, q[0] least significant, complex128. At most ten wires."""
    if circuit.n_qubits > DENSE_LIMIT:
        raise ValueError("dense verification width exceeded")
    dim = 1 << circuit.n_qubits
    u = np.eye(dim, dtype=np.complex128)
    rows = np.arange(dim)
    phases = {"s": 1j, "sdg": -1j, "t": (1 + 1j) / np.sqrt(2),
              "tdg": (1 - 1j) / np.sqrt(2)}
    for gate in circuit.gates:
        bit = 1 << gate.qubits[-1]
        indices = rows[(rows & bit) == 0]
        if gate.name == "h":
            other = indices | bit
            a, b = u[indices], u[other]
            u[indices], u[other] = (a + b) / np.sqrt(2), (a - b) / np.sqrt(2)
        elif gate.name == "cx":
            i = indices[(indices & (1 << gate.qubits[0])) != 0]
            u[i], u[i | bit] = u[i | bit], u[i]
        else:
            u[indices | bit] *= phases[gate.name]
    return u


def verify_numeric(a: Circuit, b: Circuit) -> str:
    """Numerical diagnostic only. Both process infidelity and maximum
    phase-aligned absolute entry error must be at most NUMERIC_TOL.
    """
    if a.n_qubits != b.n_qubits:
        return "inequivalent"
    if a.n_qubits > DENSE_LIMIT:
        return "unknown"
    left, right = unitary(a), unitary(b)
    tau = np.sum(left.conj() * right) / len(left)
    if not np.isfinite(tau):
        return "unknown"
    if abs(1 - abs(tau)**2) > NUMERIC_TOL:
        return "inequivalent"
    residual = np.max(np.abs(right - (tau / abs(tau)) * left))
    return "equivalent" if residual <= NUMERIC_TOL else "inequivalent"


_INVERSE = dict(h="h", s="sdg", sdg="s", t="tdg", tdg="t", cx="cx")
_POWER = dict(s=2, sdg=-2, t=1, tdg=-1)


def _reduced_product(a, b):
    """Cancel exact inverse pairs adjacent on *all* their wires in B†A."""
    stacks = [[] for _ in range(a.n_qubits)]
    live = {}
    steps = [(g.name, g.qubits) for g in a.gates]
    steps.extend((_INVERSE[g.name], g.qubits) for g in reversed(b.gates))
    for i, (name, qs) in enumerate(steps):
        stack = stacks[qs[0]]
        if (stack and live[stack[-1]] == (_INVERSE[name], qs)
                and all(stacks[q][-1] == stack[-1] for q in qs)):
            del live[stack[-1]]
            for q in qs:
                stacks[q].pop()
        else:
            live[i] = name, qs
            for q in qs:
                stacks[q].append(i)
    return tuple(live.values())


def _components(steps, width):
    """Independent wire components yield a tensor product. Since all factors
    are invertible, that product is scalar iff each factor is scalar.
    """
    labels = list(range(width))
    for name, qs in steps:
        if name == "cx":
            x, y = (labels[q] for q in qs)
            labels = [x if i == y else i for i in labels]
    groups = {}
    for name, qs in steps:
        groups.setdefault(labels[qs[0]], []).append((name, qs))
    return groups.values()


def _scalar_product(steps):
    """Exactly test whether the product is a scalar times the identity.

    Drop the global factor 1/sqrt(2) for each H and compute in Z[w], with
    w=exp(iπ/4), in the independent basis (1,w,w²,w³). A phase multiplies
    by w^k, a signed shift since w^4=-1. Each H at most doubles the largest
    coefficient, so 62 H are safe even with int64. Beyond that use Python
    integers. Invertibility guarantees any scalar found is nonzero.
    """
    wires = sorted({q for _, qs in steps for q in qs})
    bit = {q: 1 << i for i, q in enumerate(wires)}
    dim = 1 << len(wires)
    dtype = np.int64 if sum(name == "h" for name, _ in steps) <= 62 else object
    u = np.zeros((dim, dim, 4), dtype=dtype)
    rows = np.arange(dim)
    u[rows, rows, 0] = 1
    for name, qs in steps:
        mask = bit[qs[-1]]
        low = rows[rows & mask == 0]
        high = low | mask
        if name == "cx":
            low = low[low & bit[qs[0]] != 0]
            u[low], u[low | mask] = u[low | mask], u[low]
        elif name == "h":
            x, y = u[low], u[high]
            u[low], u[high] = x + y, x - y
        else:
            k = _POWER[name]
            rotated = np.roll(u[high], k, axis=-1)
            wrap = slice(0, k) if k > 0 else slice(k, None)
            rotated[..., wrap] *= -1
            u[high] = rotated
    if not np.all(u[rows, rows] == u[0, 0]):
        return False
    u[rows, rows] = 0
    return not np.any(u)


def _pyzx_proof(left_qasm, right_qasm):
    """Run in a child process. PyZX API targets 0.10.9."""
    import pyzx
    left, right = (pyzx.Circuit.from_qasm(s) for s in (left_qasm, right_qasm))
    proof = left.verify_equality(right, up_to_swaps=False, up_to_global_phase=True)
    return "equivalent" if proof is True else "unknown"


def verify_pyzx(a: Circuit, b: Circuit, timeout_s=ZX_TIMEOUT_S) -> str:
    """Optional symbolic proof with subprocess wall timeout. Missing package,
    incompatible API, worker error or incomplete reduction stays unknown.
    """
    if a.n_qubits != b.n_qubits:
        return "inequivalent"
    try:
        if importlib.util.find_spec("pyzx") is None:
            return "unknown"
        # Only pass canonical generated OpenQASM. Remove our timing comments.
        inputs = [re.sub(r" // bops-column=[0-9]+", "", to_qasm(c)) for c in (a, b)]
        result = subprocess.run(
            [sys.executable, __file__], input=json.dumps(inputs), text=True,
            capture_output=True, timeout=timeout_s, check=True,
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    except (subprocess.SubprocessError, ImportError, OSError, ValueError):
        return "unknown"
    return "equivalent" if result.stdout.strip() == "equivalent" else "unknown"


def verify(a: Circuit, b: Circuit) -> str:
    """Acceptance policy. Exact comparison through Q=8, ZX above.
    Only 'equivalent' accepts. Reject 'inequivalent', 'unknown' and 'timeout'.
    """
    if a.n_qubits != b.n_qubits:
        return "inequivalent"
    if a.n_qubits > EXACT_LIMIT:
        return verify_pyzx(a, b)
    components = _components(_reduced_product(a, b), a.n_qubits)
    return "equivalent" if all(map(_scalar_product, components)) else "inequivalent"


if __name__ == "__main__":
    print(_pyzx_proof(*json.load(sys.stdin)))
