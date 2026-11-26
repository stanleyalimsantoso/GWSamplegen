"""Forward analytic differentiation of the pinned v0.3.6 Keplerian kernel.

Reads original straight-line Cython assignments, preserving their order. This
is a correctness prototype, not an optimized replacement for compiled Cython.
Derivatives include initialization constants AND the compute-stage variables.
No finite differences, symbolic approximations, or hand-copied PN expressions.
"""
import ast
from . import checked_text
import math
import re
from pathlib import Path
from types import SimpleNamespace
import numpy as np

SOURCE_SHA256 = "9e77ee40e251c32211349a6c9a9b911719b87c217dea202bcd472508a0f304f6"
INPUTS = ("e", "z", "omega", "nu", "delta", "chiS", "chiA")
OUTPUTS = ("edot", "zdot", "xavg_omegainst")
ATTRIBUTES = ("edotExpResumParser", "zdotParser", "xAvgOmegaInstParser")
FLAGS = ("flagPN1", "flagPN2", "flagPN3", "flagPN32", "flagPN52")


class Dual:
    """Real scalar with a vector of first derivatives."""
    def __init__(self, value, derivative):
        self.value = float(value)
        self.derivative = np.asarray(derivative, dtype=float)

    def _pair(self, other):
        return other if isinstance(other, Dual) else Dual(other, np.zeros_like(self.derivative))

    def __add__(self, other):
        other = self._pair(other)
        return Dual(self.value + other.value, self.derivative + other.derivative)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.value, -self.derivative)

    def __sub__(self, other):
        return self + (-self._pair(other))

    def __rsub__(self, other):
        return self._pair(other) - self

    def __mul__(self, other):
        other = self._pair(other)
        return Dual(self.value * other.value, self.derivative * other.value + self.value * other.derivative)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._pair(other)
        value = self.value / other.value
        return Dual(value, (self.derivative - value * other.derivative) / other.value)

    def __rtruediv__(self, other):
        return self._pair(other) / self

    def __pow__(self, exponent):
        if isinstance(exponent, Dual):
            raise TypeError("This pinned kernel only needs constant exponents")
        exponent = float(exponent)
        value = math.pow(self.value, exponent)
        slope = 0.0 if exponent == 0 else exponent * math.pow(self.value, exponent - 1)
        return Dual(value, slope * self.derivative)


def _unary(name, x):
    if not isinstance(x, Dual):
        return getattr(math, name)(x)
    value = getattr(math, name)(x.value)
    if name == "sin":
        slope = math.cos(x.value)
    elif name == "cos":
        slope = -math.sin(x.value)
    elif name == "log":
        slope = 1 / x.value
    elif name == "sqrt":
        if value == 0:
            raise ValueError("Square-root branch boundary")
        slope = 0.5 / value
    elif name == "fabs":
        if x.value == 0:
            raise ValueError("Absolute-value branch boundary")
        slope = math.copysign(1, x.value)
    else:
        raise ValueError(f"Unsupported function {name}")
    return Dual(value, slope * x.derivative)


MATH = SimpleNamespace(**{name: (lambda x, name=name: _unary(name, x)) for name in ("sin", "cos", "log", "sqrt", "fabs")}, pow=lambda x, y: x ** y if isinstance(x, Dual) else math.pow(x, y))


def _extract_assignments(source):
    """Strict extraction for a hash-pinned source; refuse unsupported syntax."""
    statements = []
    active = False
    signature = False
    docstring = False
    for line in source.splitlines():
        if line.startswith("    cdef void _initialize(self") or line.startswith("    cdef void _compute(self"):
            # Ignore abstract base's one-line declarations.
            active = not line.rstrip().endswith("):")
            signature = active
            continue
        if active and re.match(r"    (?:cdef |cpdef |def )", line):
            active = False
        if not active:
            continue
        text = line.strip()
        if signature:
            if text == "):":
                signature = False
            continue
        if text.startswith('"""'):
            docstring = not docstring
            continue
        if docstring or not text or text.startswith("#") or text == "cdef:":
            continue
        if text.startswith("double "):
            text = text[len("double "):]
        tree = ast.parse(text)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
            raise ValueError(f"Unsupported source statement: {text[:80]}")
        allowed = (ast.Module, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Attribute, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Call)
        for node in ast.walk(tree):
            if not isinstance(node, allowed):
                raise ValueError(f"Unsupported syntax: {type(node).__name__}")
            if isinstance(node, ast.Attribute) and (not isinstance(node.value, ast.Name) or node.value.id not in ("self", "cmath")):
                raise ValueError("Unexpected source attribute")
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Attribute) or node.func.value.id != "cmath" or node.func.attr not in vars(MATH)):
                raise ValueError("Unexpected source call")
        statements.extend(tree.body)
    if not statements:
        raise ValueError("No kernel assignments found")
    return compile(ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[])), "<pinned_keplerian_assignments>", "exec")


class KeplerianTangent:
    def __init__(self, source_path):
        source = checked_text(Path(source_path), SOURCE_SHA256)
        self.source_sha256 = SOURCE_SHA256
        self.code = _extract_assignments(source)

    def evaluate(self, values, flags=None, differentiate=True):
        """Return outputs(3), Jacobian(3,7), with columns in INPUTS order.

        nu and delta are independent kernel arguments. Physical ln(q) derivative
        must chain BOTH columns using dnu/dlnq=-nu*delta, ddelta/dlnq=2*nu.
        """
        values = np.asarray(values, dtype=float)
        if values.shape != (7,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected seven finite inputs in INPUTS order")
        e, z, omega, nu, delta, chiS, chiA = values
        if not 0 <= e < 1 or omega <= 0 or not 0 < nu <= 0.25:
            raise ValueError("Kernel inputs are outside the basic physical domain")
        flags = dict.fromkeys(FLAGS, 1) if flags is None else dict(flags)
        if set(flags) != set(FLAGS) or any(value not in (0, 1) for value in flags.values()):
            raise ValueError("Supply all five PN flags as 0 or 1")
        identity = np.eye(7)
        env = dict(zip(INPUTS, [Dual(value, identity[i]) for i, value in enumerate(values)] if differentiate else values.tolist()))
        state = SimpleNamespace()
        env.update(flags, self=state, cmath=MATH, M_EULER_GAMA=0.5772156649015329)
        exec(self.code, {"__builtins__": {}}, env)
        outputs = [getattr(state, name) for name in ATTRIBUTES]
        if differentiate:
            primal = np.array([x.value if isinstance(x, Dual) else x for x in outputs])
            jacobian = np.array([x.derivative if isinstance(x, Dual) else np.zeros(7) for x in outputs])
        else:
            primal, jacobian = np.asarray(outputs), None
        if not np.all(np.isfinite(primal)) or (jacobian is not None and not np.all(np.isfinite(jacobian))):
            raise ValueError("Nonfinite kernel result")
        return primal, jacobian


# Keep the readable implementation as the accuracy and performance baseline.
# The extension changes arithmetic execution only, not the derivative method.
_PythonDual = Dual
try:
    from ._dual import Dual
except ModuleNotFoundError as error:
    if error.name != (__package__ + "._dual" if __package__ else "_dual"):
        raise
