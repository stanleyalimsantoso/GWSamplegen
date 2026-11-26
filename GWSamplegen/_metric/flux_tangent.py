"""Analytic first-order tangent of the SEOBNRv5EHM eccentric flux and 6-state RHS.

Targets pyseobnr v0.3.6 (commit bbc6c0b6c1d0377cab3642e575246a51aa9bb36e).
The production derivative is forward algorithmic differentiation of the pinned
source algebra.  Finite differences are not used here.

The exact equal-mass odd-m modes are handled with a truncated Laurent series in
Delta=(m1-m2)/(m1+m2).  This differentiates the smooth one-sided q>=1 limit of
the *product* Newtonian-prefix x residual-amplitude, so the removable 1/Delta
singularities in f_lm never appear numerically.
"""
from __future__ import annotations

import cmath
import dis
from . import checked_text
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .keplerian_tangent import KeplerianTangent, FLAGS as KEP_FLAGS
from .next_tangents import HamiltonianTangent, RRCorrectionTangent, rr_force_partials

EXPECTED_COMMIT = "bbc6c0b6c1d0377cab3642e575246a51aa9bb36e"
WAVEFORM_PATH = "pyseobnr/eob/waveform/waveform.pyx"
MODES_PATH = "pyseobnr/eob/waveform/modes_ecc_corr_NS_v5EHM_v1_flags/_implementation.pyx"
KEPLERIAN_PATH = "pyseobnr/eob/dynamics/Keplerian_evolution_equations_flags/_implementation.pyx"
EXPECTED_SOURCE_HASHES = {
    WAVEFORM_PATH: "712c6ae986c903e9c6f8c1f5b6470a4d168a0d79362d246eea63b63d87b69cef",
    MODES_PATH: "8f7b482fbfdbd72ac828ccb36c24988803e871c7b183490de097e554d7e792d1",
}
PN_LIMIT = 11
ELL_MAX = 8

FLUX_INPUTS = ("pphi", "e", "z", "x", "omega", "Hflux", "ln_q", "chi1z", "chi2z")
RHS_INPUTS = ("r", "phi", "prstar", "pphi", "e", "z", "ln_q", "chi1z", "chi2z")
PARAMETER_INPUTS = ("ln_q", "chi1z", "chi2z")

MODE_FLAGS = (
    "flagMemory", "flagPA", "flagPN1", "flagPN12", "flagPN2",
    "flagPN3", "flagPN32", "flagPN52", "flagTail",
)

# waveform.pyx lines 41--100, indexed as ylms[m][ell].
YLMS = np.array([
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.3454941494713355, 0.0, 0.3231801841141506, 4.055554344078009e-17, 0.32028164857621516, 8.000317029649286e-17, 0.31937046138540076, 1.1920022960993937e-16],
    [0.0, 0.0, 0.3862742020231896, 0.0, 0.33452327177864466, 4.447491653287784e-17, 0.32569524293385776, 8.531070568407408e-17, 0.32254835519288305],
    [0.0, 0.0, 0.0, 0.4172238236327842, 0.0, 0.34594371914684025, 4.8749755603568385e-17, 0.331899519333737, 9.130149959227967e-17],
    [0.0, 0.0, 0.0, 0.0, 0.4425326924449826, 0.0, 0.3567812628539981, 5.310595586255289e-17, 0.3382915688890245],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.46413220344085826, 0.0, 0.3669287245764378, 5.745136532071183e-17],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.48308411358006625, 0.0, 0.3764161087284946],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5000395635705508, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5154289843972844],
], dtype=float)


def _real_scalar(value, name="value"):
    value = complex(value)
    if abs(value.imag) > 2e-11 * max(1.0, abs(value.real)):
        raise ValueError(f"{name} unexpectedly complex: {value}")
    return float(value.real)


class Jet:
    """Complex-capable scalar with a vector of first derivatives."""
    __array_priority__ = 1000

    def __init__(self, value, derivative):
        self.value = complex(value)
        self.derivative = np.asarray(derivative, dtype=np.complex128)

    @classmethod
    def constant(cls, value, ndim):
        return cls(value, np.zeros(ndim, dtype=np.complex128))

    def _pair(self, other):
        return other if isinstance(other, Jet) else Jet.constant(other, len(self.derivative))

    def __add__(self, other):
        other = self._pair(other)
        return Jet(self.value + other.value, self.derivative + other.derivative)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.value, -self.derivative)

    def __sub__(self, other):
        return self + (-self._pair(other))

    def __rsub__(self, other):
        return self._pair(other) - self

    def __mul__(self, other):
        other = self._pair(other)
        return Jet(self.value * other.value, self.derivative * other.value + self.value * other.derivative)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._pair(other)
        if other.value == 0:
            raise ZeroDivisionError("Jet division by zero")
        value = self.value / other.value
        return Jet(value, (self.derivative - value * other.derivative) / other.value)

    def __rtruediv__(self, other):
        return self._pair(other) / self

    def __pow__(self, exponent):
        if isinstance(exponent, Jet):
            if self.value == 0:
                raise ValueError("Jet variable exponent at zero base")
            value = self.value ** exponent.value
            derivative = value * (exponent.derivative * cmath.log(self.value) + exponent.value * self.derivative / self.value)
            return Jet(value, derivative)
        exponent = float(exponent)
        value = self.value ** exponent
        if exponent == 0:
            derivative = np.zeros_like(self.derivative)
        else:
            derivative = exponent * (self.value ** (exponent - 1)) * self.derivative
        return Jet(value, derivative)

    def __bool__(self):
        return bool(self.value.real != 0 or self.value.imag != 0)


def _parameter_key(value):
    """A coefficient depends on both its value and its derivative seed basis."""
    if isinstance(value, Jet):
        return value.value, value.derivative.shape, value.derivative.tobytes()
    return complex(value)


def _copy_parameter(value):
    # Cached coefficients must not share a caller's mutable derivative seed.
    return Jet(value.value, value.derivative.copy()) if isinstance(value, Jet) else value


def _jet_unary(x, func, deriv):
    if not isinstance(x, Jet):
        return func(x)
    value = func(x.value)
    return Jet(value, deriv(x.value, value) * x.derivative)


def _exp(x):
    return _jet_unary(x, cmath.exp, lambda z, out: out)


def _log(x):
    return _jet_unary(x, cmath.log, lambda z, out: 1 / z)


def _sin(x):
    return _jet_unary(x, cmath.sin, lambda z, out: cmath.cos(z))


def _cos(x):
    return _jet_unary(x, cmath.cos, lambda z, out: -cmath.sin(z))


def _sqrt(x):
    return _pow(x, 0.5)


def _pow(x, exponent):
    if isinstance(x, (Jet, Laurent)):
        return x ** exponent
    return x ** exponent


def _fabs(x):
    if isinstance(x, Laurent):
        raise TypeError("fabs is not required for Laurent rho-coefficient algebra")
    if not isinstance(x, Jet):
        return abs(x)
    value = _real_scalar(x.value, "fabs input")
    if value == 0:
        raise ValueError("fabs branch boundary")
    sign = 1.0 if value > 0 else -1.0
    return Jet(abs(value), sign * x.derivative)


def _complex(real, imag=0.0):
    if isinstance(real, Jet) or isinstance(imag, Jet):
        if not isinstance(real, Jet):
            real = Jet.constant(real, len(imag.derivative))
        if not isinstance(imag, Jet):
            imag = Jet.constant(imag, len(real.derivative))
        return real + 1j * imag
    return complex(real, imag)


class _IndexedCallable:
    """Compatibility object for Cython template syntax such as f[double](...)."""
    def __init__(self, function):
        self.function = function

    def __getitem__(self, _key):
        return self.function

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)


def _cython_namespace():
    """Runtime fallbacks for every external namespace used by the pinned kernels.

    Most Cython spellings are translated to the local AD helpers.  These
    fallbacks deliberately remain available so an un-rewritten but valid
    expression such as ``ccomplex.complex[double](...)`` cannot survive
    compilation only to fail later with NameError.
    """
    ccomplex = SimpleNamespace(
        complex=_IndexedCallable(_complex),
        exp=_exp,
        log=_log,
        sqrt=_sqrt,
        sin=_sin,
        cos=_cos,
        pow=_pow,
    )
    cmath_ns = SimpleNamespace(
        pow=_pow, exp=_exp, fabs=_fabs, log=_log, sqrt=_sqrt, sin=_sin, cos=_cos,
    )
    return dict(
        ccomplex=ccomplex, cmath=cmath_ns, double=float, int=int, bool=bool, bint=bool,
        _complex=_complex, _exp=_exp, _pow=_pow, _fabs=_fabs, _log=_log,
        _sqrt=_sqrt, _sin=_sin, _cos=_cos,
        M_EULER_GAMA=0.5772156649015329, pi=math.pi, abs=abs,
        RuntimeError=RuntimeError, ValueError=ValueError,
        __builtins__={"range": range, "abs": abs, "float": float, "int": int, "bool": bool},
    )


def _audit_generated_function(function, namespace, label):
    """Fail at construction time if generated Python references an unknown global."""
    unresolved = sorted({
        ins.argval for ins in dis.get_instructions(function)
        if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME")
        and ins.argval not in namespace
        and ins.argval not in namespace.get("__builtins__", {})
    })
    if unresolved:
        raise NameError(f"{label} has unresolved generated globals: {unresolved}")


def _abs2(x):
    if not isinstance(x, Jet):
        return float(abs(x) ** 2)
    value = abs(x.value) ** 2
    derivative = 2.0 * np.real(np.conjugate(x.value) * x.derivative)
    return Jet(value, derivative)


def _real_jet(x):
    if not isinstance(x, Jet):
        return x
    value = _real_scalar(x.value)
    if np.max(np.abs(x.derivative.imag), initial=0.0) > 2e-10 * max(1.0, np.max(np.abs(x.derivative.real), initial=0.0)):
        raise ValueError("Expected real Jet derivative")
    return Jet(value, x.derivative.real)


class Laurent:
    """Truncated Laurent series in dm with Jet coefficients.

    It is used only at exact equal mass, and only to expose the removable
    odd-m 1/dm singularities.  Terms through dm^4 are retained; the final
    mode product needs only coefficients dm^0 and dm^1.
    """
    MIN_POWER = -2
    MAX_POWER = 4

    def __init__(self, coefficients=None):
        self.c = {}
        for power, coefficient in (coefficients or {}).items():
            power = int(power)
            if self.MIN_POWER <= power <= self.MAX_POWER:
                self.c[power] = coefficient

    @classmethod
    def constant(cls, value):
        return cls({0: value})

    @classmethod
    def variable(cls, ndim):
        return cls({1: Jet.constant(1.0, ndim)})

    def _pair(self, other):
        return other if isinstance(other, Laurent) else Laurent.constant(other)

    def coeff(self, power, ndim=None):
        if power in self.c:
            return self.c[power]
        if ndim is None:
            for value in self.c.values():
                if isinstance(value, Jet):
                    ndim = len(value.derivative)
                    break
        return Jet.constant(0.0, ndim or 1)

    def __add__(self, other):
        other = self._pair(other)
        powers = set(self.c) | set(other.c)
        return Laurent({p: self.c.get(p, 0.0) + other.c.get(p, 0.0) for p in powers})

    __radd__ = __add__

    def __neg__(self):
        return Laurent({p: -v for p, v in self.c.items()})

    def __sub__(self, other):
        return self + (-self._pair(other))

    def __rsub__(self, other):
        return self._pair(other) - self

    def __mul__(self, other):
        other = self._pair(other)
        result = {}
        for p, a in self.c.items():
            for q, b in other.c.items():
                k = p + q
                if self.MIN_POWER <= k <= self.MAX_POWER:
                    result[k] = result.get(k, 0.0) + a * b
        return Laurent(result)

    __rmul__ = __mul__

    def reciprocal(self):
        nonzero = []
        for power, coefficient in self.c.items():
            value = coefficient.value if isinstance(coefficient, Jet) else coefficient
            if abs(value) > 0:
                nonzero.append(power)
        if not nonzero:
            raise ZeroDivisionError("zero Laurent series")
        p0 = min(nonzero)
        a0 = self.c[p0]
        # inverse of A(d)=a0+a1 d+..., then shift by d^-p0
        max_n = self.MAX_POWER + p0
        inv = {0: 1.0 / a0}
        for n in range(1, max(0, max_n) + 1):
            accum = 0.0
            for j in range(1, n + 1):
                accum += self.c.get(p0 + j, 0.0) * inv[n - j]
            inv[n] = -accum / a0
        return Laurent({n - p0: value for n, value in inv.items()})

    def __truediv__(self, other):
        return self * self._pair(other).reciprocal()

    def __rtruediv__(self, other):
        return self._pair(other) / self

    def __pow__(self, exponent):
        exponent_f = float(exponent)
        if not exponent_f.is_integer():
            # Only constant-in-dm series need fractional powers in this module.
            powers = [p for p, v in self.c.items() if abs(v.value if isinstance(v, Jet) else v) > 0]
            if powers != [0]:
                raise TypeError("fractional Laurent power requires a dm-independent series")
            return Laurent.constant(self.c[0] ** exponent_f)
        exponent_i = int(exponent_f)
        if exponent_i < 0:
            return (self.reciprocal()) ** (-exponent_i)
        result = Laurent.constant(1.0)
        base = self
        n = exponent_i
        while n:
            if n & 1:
                result = result * base
            base = base * base
            n >>= 1
        return result


def _series_log(x):
    if not isinstance(x, Laurent):
        return _log(x)
    nonzero = [p for p, v in x.c.items() if abs(v.value if isinstance(v, Jet) else v) > 0]
    if nonzero != [0]:
        raise TypeError("log only used on dm-independent Laurent values")
    return Laurent.constant(_log(x.c[0]))


def _seed(values):
    values = np.asarray(values, dtype=float)
    eye = np.eye(len(values))
    return [Jet(value, eye[i]) for i, value in enumerate(values)]


def _unpack_scalar(x):
    if isinstance(x, Jet):
        return _real_scalar(x.value), np.asarray(x.derivative.real, dtype=float)
    return float(x), np.zeros(0)


def _strip_docstrings(lines):
    result, in_doc = [], False
    for line in lines:
        if '"""' in line:
            count = line.count('"""')
            if count == 2 and not in_doc:
                continue
            in_doc = not in_doc
            continue
        if not in_doc:
            result.append(line)
    return result


def _method_body(source, marker):
    lines = source.splitlines()
    starts = [i for i, line in enumerate(lines) if marker in line]
    if not starts:
        raise ValueError(f"Missing source marker {marker}")
    start = starts[-1]
    signature_end = next(i for i in range(start, len(lines)) if lines[i].strip() == "):")
    end = len(lines)
    for i in range(signature_end + 1, len(lines)):
        line = lines[i]
        if re.match(r"    (?:cdef|cpdef|def) ", line):
            end = i
            break
    return lines[signature_end + 1:end]


def _translate_cython_lines(lines, force_dm_nonzero=False):
    """Translate the algebraic subset used by v0.3.6 generated kernels."""
    lines = _strip_docstrings(lines)
    out = []
    in_cdef_block = False
    for raw in lines:
        # class methods have eight spaces of base indentation
        line = raw[8:] if raw.startswith("        ") else raw.lstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.strip() == "cdef:":
            in_cdef_block = True
            continue
        # Declarations under a Cython ``cdef:`` block are indented one extra
        # level, but that level disappears when the declaration wrapper is
        # removed.  The first subsequent base-indented statement ends it.
        if in_cdef_block:
            if line.startswith("    "):
                line = line[4:]
            else:
                in_cdef_block = False
        indent = line[:len(line) - len(line.lstrip())]
        text = line.lstrip()
        # Declarations inside cdef blocks and stand-alone cdef declarations.
        # IMPORTANT: generated expressions sometimes put a bare variable on its
        # own continuation line, e.g. ``chiS2`` followed by ``* (...)``.  An
        # earlier translator version mistook any bare identifier for a Cython
        # declaration and silently deleted it.  Only discard a no-assignment
        # line when the ORIGINAL text actually carried a Cython type/declaration.
        original_text = text
        declaration = bool(re.match(
            r"^(?:cdef\s+)?(?:double\s+complex|ccomplex\.complex\[double\]|double|int|bool|bint)\s+",
            original_text,
        ))
        text = re.sub(r"^cdef\s+", "", text)
        text = re.sub(r"^(?:double\s+complex|ccomplex\.complex\[double\]|double|int|bool|bint)\s+", "", text)
        if declaration and "=" not in text and re.match(r"^[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*\s*$", text):
            continue
        # Cython scalar casts occur both as <double>(expr) and <double>3.
        # Python does not need the cast; removing the token preserves algebra.
        text = re.sub(r"<(?:double|int|bool|bint)>", "", text)
        text = text.replace("ccomplex.complex[double]", "_complex")
        text = text.replace("ccomplex.exp", "_exp")
        text = text.replace("ccomplex.log", "_log")
        text = text.replace("ccomplex.sqrt", "_sqrt")
        text = text.replace("ccomplex.sin", "_sin")
        text = text.replace("ccomplex.cos", "_cos")
        text = text.replace("ccomplex.pow", "_pow")
        text = text.replace("cmath.pow", "_pow")
        text = text.replace("cmath.exp", "_exp")
        text = text.replace("cmath.fabs", "_fabs")
        text = text.replace("cmath.log", "_log")
        text = text.replace("cmath.sqrt", "_sqrt")
        text = text.replace("cmath.sin", "_sin")
        text = text.replace("cmath.cos", "_cos")
        if force_dm_nonzero and text.strip() == "if dm2:":
            text = "if True:"

        # Cython accepts a few arithmetic continuations that are not valid as
        # standalone Python physical lines, e.g.
        #
        #     value = expression
        #         * another_expression
        #
        # When there is no open bracket from the previous line, Python parses
        # the second line as a starred expression.  Fold only those zero-depth
        # leading binary-operator continuations into the preceding line.
        rendered = indent + text
        stripped = text.lstrip()
        if out and stripped.startswith(("*", "/", "+", "-")):
            depth = 0
            for previous in out:
                # The generated source contains no string literals in these
                # algebraic kernels after docstrings/comments are removed.
                depth += previous.count("(") + previous.count("[") + previous.count("{")
                depth -= previous.count(")") + previous.count("]") + previous.count("}")
            if depth == 0:
                out[-1] = out[-1].rstrip() + " " + stripped
                continue
        out.append(rendered)
    return out


def _compile_method(source, marker, arguments, force_dm_nonzero=False):
    body = _translate_cython_lines(_method_body(source, marker), force_dm_nonzero=force_dm_nonzero)
    code = "def generated(" + ",".join(arguments) + "):\n"
    code += "\n".join("    " + line for line in body)
    code += "\n    return self\n"
    namespace = _cython_namespace()
    try:
        exec(compile(code, f"<{marker}>", "exec"), namespace)
    except Exception as error:
        lines = code.splitlines()
        lineno = getattr(error, "lineno", None) or 1
        lo = max(0, lineno - 8)
        hi = min(len(lines), lineno + 7)
        context = "\n".join(f"{i+1:04d}: {lines[i]}" for i in range(lo, hi))
        raise SyntaxError(f"Could not translate {marker}: {error}\nOffending generated context:\n{context}") from error
    function = namespace["generated"]
    _audit_generated_function(function, namespace, marker)
    return function


def _extract_rho_body(source):
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("cpdef void compute_rho_coeffs("))
    signature_end = next(i for i in range(start, len(lines)) if lines[i].strip() == "):")
    end = next(i for i in range(signature_end + 1, len(lines)) if lines[i].startswith("@cython.") and i > signature_end + 10)
    return lines[signature_end + 1:end]


def _compile_rho(source, force_dm_nonzero=False):
    raw = _extract_rho_body(source)
    # top-level function body has four spaces, while nested blocks have more
    stripped = []
    for line in raw:
        stripped.append(line[4:] if line.startswith("    ") else line)
    body = _translate_cython_lines(["        " + line for line in stripped], force_dm_nonzero=force_dm_nonzero)
    code = "def generated(nu,dm,a,chiS,chiA,rho_coeffs,rho_coeffs_log,f_coeffs,f_coeffs_vh,extra_PN_terms):\n"
    code += "\n".join("    " + line for line in body)
    code += "\n    return rho_coeffs,rho_coeffs_log,f_coeffs,f_coeffs_vh\n"
    namespace = _cython_namespace()
    try:
        exec(compile(code, "<compute_rho_coeffs>", "exec"), namespace)
    except Exception as error:
        lines = code.splitlines()
        lineno = getattr(error, "lineno", None) or 1
        lo = max(0, lineno - 8)
        hi = min(len(lines), lineno + 7)
        context = "\n".join(f"{i+1:04d}: {lines[i]}" for i in range(lo, hi))
        raise SyntaxError(f"Could not translate compute_rho_coeffs: {error}\nOffending generated context:\n{context}") from error
    function = namespace["generated"]
    _audit_generated_function(function, namespace, "compute_rho_coeffs")
    return function


def _double_factorial(n):
    result = 1
    while n > 1:
        result *= n
        n -= 2
    return result


def _n_abs(l, m):
    epsilon = (l + m) % 2
    im_power_abs = float(abs(m) ** l)
    if epsilon == 0:
        mult1 = 8.0 * math.pi / _double_factorial(2 * l + 1)
        mult2 = math.sqrt(((l + 1) * (l + 2)) / (l * (l - 1)))
    else:
        mult1 = 16.0 * math.pi / _double_factorial(2 * l + 1)
        mult2 = math.sqrt(((2 * l + 1) * (l + 2) * (l * l - m * m)) / ((2 * l - 1) * (l + 1) * l * (l - 1)))
    return im_power_abs * mult1 * mult2


def _prefix_abs(nu, dm, l, m):
    """Production prefix magnitude away from equal mass; smooth q>=1 sign."""
    epsilon = (l + m) % 2
    power = l + epsilon - 1
    x1 = (1 + dm) / 2
    x2 = (1 - dm) / 2
    if m % 2 == 0:
        cabs = x2 ** power + x1 ** power
    else:
        # For m odd and q>=1, x2^p-x1^p <= 0, so abs(c) = -c.
        cabs = x1 ** power - x2 ** power
    return _n_abs(l, m) * nu * cabs


def _tail(omega, H, l, m):
    hathatk = H * (m * omega)
    a = 4.0 * math.pi * hathatk
    prefactor = _sqrt(a / (1.0 - _exp(-a)))
    product = 1.0
    four_h2 = 4.0 * hathatk * hathatk
    for j in range(1, l + 1):
        product *= four_h2 + j * j
    return prefactor * _sqrt(product) / math.factorial(l)


def _gsf_extra(nu, as_series=False):
    """Exact v0.3.6 GSF_amplitude_fits with AD preserved."""
    coeffs = [
        21.2,
        -411.0,
        12.0,
        -215.0,
        1.65,
        26.5,
        80.0,
        -3.56,
        15.6,
        -216.0,
        -2.61,
        1.25,
        -35.7,
        0.333,
        -6.5,
        98.0 - (1312549797426453052 / 176264081083715625) / nu,
        (18778864 / 12629925) / nu,
        -0.654,
        -3.69,
        18.5 - (2465107182496333 / 460490801971200) / nu,
        (174381 / 67760) / nu,
    ]
    values = [nu * item for item in coeffs]
    keys = [
        (2,2,8,False),(2,2,10,False),(3,3,8,False),(3,3,10,False),
        (2,1,6,False),(2,1,8,False),(2,1,10,False),
        (4,4,6,False),(4,4,8,False),(4,4,10,False),
        (5,5,4,False),(5,5,6,False),(5,5,8,False),
        (3,2,6,False),(3,2,8,False),(3,2,10,False),(3,2,10,True),
        (4,3,4,False),(4,3,6,False),(4,3,8,False),(4,3,8,True),
    ]
    extra = np.empty((9,9,PN_LIMIT), dtype=object)
    extra_log = np.empty((9,9,PN_LIMIT), dtype=object)
    extra.fill(0.0); extra_log.fill(0.0)
    for key, value in zip(keys, values):
        l,m,power,is_log = key
        if as_series and not isinstance(value, Laurent):
            value = Laurent.constant(value)
        (extra_log if is_log else extra)[l,m,power] = value
    return extra, extra_log


def _empty_coefficients():
    arrays = []
    for _ in range(4):
        a = np.empty((9,9,PN_LIMIT), dtype=object)
        a.fill(0.0)
        arrays.append(a)
    return arrays


def _rholm(v, vh, nu, l, m, rho, rho_log, f, f_vh, extra, extra_log, series=False):
    powers = [1.0]
    for _ in range(1, PN_LIMIT):
        powers.append(powers[-1] * v)
    elog = 0.5772156649015329 + (_series_log(2.0 * m * v) if series else _log(2.0 * m * v))
    rho_value = 1.0
    f_value = 0.0
    for j in range(1, PN_LIMIT):
        rho_value += (rho[l,m,j] + extra[l,m,j] + (rho_log[l,m,j] + extra_log[l,m,j]) * elog) * powers[j]
        if m % 2:
            f_value += f[l,m,j] * powers[j]
    if l == 3 and m == 3:
        f_value += 1j * (vh ** 6) * f_vh[3,3,6]
    return rho_value ** l + f_value


class EccentricModeTangent:
    """AD adapter for the generated eccentric mode-correction source."""
    def __init__(self, source_root, flags=None):
        path = Path(source_root) / MODES_PATH
        source = checked_text(path, EXPECTED_SOURCE_HASHES[MODES_PATH])
        if "class hlm_ecc_corr_NS_v5EHM_v1_flags" not in source or "h22EccCorrResum" not in source:
            raise ValueError("Unexpected eccentric-mode source")
        self.source_sha256 = EXPECTED_SOURCE_HASHES[MODES_PATH]
        self.init = _compile_method(
            source, "cdef void _initialize(self",
            ["self"] + list(MODE_FLAGS) + ["nu"],
        )
        self.compute = _compile_method(source, "cdef void _compute(self", ["self", "e", "x", "z"])
        self.flags = dict.fromkeys(MODE_FLAGS, 1)
        if flags is not None:
            self.flags.update(flags)
        if set(self.flags) != set(MODE_FLAGS) or any(v not in (0,1) for v in self.flags.values()):
            raise ValueError("Supply all eccentric mode flags as 0 or 1")
        self._initialization_key = None
        self._initialized_state = None

    def evaluate_jets(self, e, x, z, nu):
        # The generated v0.3.6 kernel intentionally leaves some eccentric
        # corrections as exact constants (notably h81, h83, h85 and h87 = 1).
        # Normalize every output to Jet so callers can rely on a uniform
        # value/derivative contract; a literal scalar has the correct zero
        # derivative rather than representing a lost AD path.
        jet_dims = {len(item.derivative) for item in (e, x, z, nu) if isinstance(item, Jet)}
        if len(jet_dims) > 1:
            raise ValueError(f"Inconsistent Jet derivative dimensions: {sorted(jet_dims)}")
        ndim = next(iter(jet_dims), 0)

        flags = tuple(self.flags[name] for name in MODE_FLAGS)
        key = (_parameter_key(nu), flags)
        if key != self._initialization_key:
            initialized = SimpleNamespace()
            self.init(initialized, *flags, _copy_parameter(nu))
            self._initialized_state = initialized
            self._initialization_key = key
        # _initialize depends only on nu and PN flags. Keep its Jets, including
        # d/dnu, but compute fresh orbital quantities at every integration node.
        state = SimpleNamespace(**vars(self._initialized_state))
        self.compute(state, e, x, z)

        result = {}
        for l in range(2, 9):
            for m in range(1, l + 1):
                value = getattr(state, f"h{l}{m}EccCorrResum")
                if not isinstance(value, Jet):
                    value = Jet.constant(value, ndim)
                elif len(value.derivative) != ndim:
                    raise ValueError(f"Mode {(l, m)} returned derivative dimension {len(value.derivative)}; expected {ndim}")
                result[(l, m)] = value
        return result


class ModeFluxTangent:
    """Forward analytic derivative of compute_flux_ecc before division by nu."""
    def __init__(self, source_root, mode_flags=None, extra_PN_terms=True):
        self.source_root = Path(source_root)
        waveform_path = self.source_root / WAVEFORM_PATH
        source = checked_text(waveform_path, EXPECTED_SOURCE_HASHES[WAVEFORM_PATH])
        required = ("compute_rho_coeffs", "compute_rholm_single", "calculate_multipole_prefix")
        if any(token not in source for token in required):
            raise ValueError("Unexpected waveform.pyx source")
        self.source_sha256 = EXPECTED_SOURCE_HASHES[WAVEFORM_PATH]
        self.rho = _compile_rho(source, force_dm_nonzero=False)
        self.rho_unequal = _compile_rho(source, force_dm_nonzero=True)
        self.ecc_modes = EccentricModeTangent(source_root, mode_flags)
        self.extra_PN_terms = bool(extra_PN_terms)
        self._rho_key = self._extra_key = None
        self._rho_coefficients = self._extra_coefficients = None

    @staticmethod
    def _physical(kappa, chi1, chi2):
        q = _exp(kappa)
        m1 = q / (1 + q)
        m2 = 1 / (1 + q)
        nu = m1 * m2
        dm = m1 - m2
        chiS = (chi1 + chi2) / 2
        chiA = (chi1 - chi2) / 2
        a = (1 - 2 * nu) * chiS + dm * chiA
        return m1,m2,nu,dm,chiS,chiA,a

    def _normal_coeffs(self, nu, dm, a, chiS, chiA):
        parameters = (nu, dm, a, chiS, chiA)
        key = (tuple(_parameter_key(value) for value in parameters), self.extra_PN_terms)
        if key != self._rho_key:
            rho, rho_log, f, f_vh = _empty_coefficients()
            self.rho(*(_copy_parameter(value) for value in parameters), rho, rho_log, f, f_vh, self.extra_PN_terms)
            self._rho_coefficients = rho, rho_log, f, f_vh
            self._rho_key = key
        # Consumers read these arrays; orbital powers and logs remain uncached.
        return self._rho_coefficients

    def _extra_coeffs(self, nu):
        key = _parameter_key(nu)
        if key != self._extra_key:
            self._extra_coefficients = _gsf_extra(_copy_parameter(nu))
            self._extra_key = key
        return self._extra_coefficients

    def _equal_odd_prefix_rholm(self, v, vh, nu, chiS, chiA, a, l, m, ndim, kappa_index):
        """Smooth q>=1 equal-mass limit of prefix_abs*rholm for odd m."""
        d = Laurent.variable(ndim)
        nu_s = Laurent.constant(nu)
        chiS_s = Laurent.constant(chiS)
        chiA_s = Laurent.constant(chiA)
        # Reconstruct a consistently as dm varies.  The odd modes reset a=0
        # inside compute_rho_coeffs, but keeping the physical expression makes
        # this robust to future algebra before that reset.
        a_s = (1 - 2 * nu_s) * chiS_s + d * chiA_s
        rho,rho_log,f,f_vh = _empty_coefficients()
        self.rho_unequal(nu_s,d,a_s,chiS_s,chiA_s,rho,rho_log,f,f_vh,self.extra_PN_terms)
        extra,extra_log = _gsf_extra(nu_s, as_series=True)
        v_s, vh_s = Laurent.constant(v), Laurent.constant(vh)
        residual = _rholm(v_s,vh_s,nu_s,l,m,rho,rho_log,f,f_vh,extra,extra_log,series=True)
        prefix = _prefix_abs(nu_s,d,l,m)
        product = prefix * residual
        c0 = product.c.get(0, Jet.constant(0.0, ndim))
        c1 = product.c.get(1, Jet.constant(0.0, ndim))
        derivative = np.array(c0.derivative, copy=True)
        # dm/d ln(q) = 2 nu = 1/2 at equal mass.
        derivative[kappa_index] += c1.value * _real_scalar(2 * nu.value)
        return Jet(c0.value, derivative)

    def evaluate(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (len(FLUX_INPUTS),) or not np.all(np.isfinite(values)):
            raise ValueError(f"Expected {len(FLUX_INPUTS)} finite values in FLUX_INPUTS order")
        jets = _seed(values)
        pphi,e,z,x,omega,H,kappa,chi1,chi2 = jets
        if values[3] <= 0 or values[4] <= 0:
            raise ValueError("x and omega must be positive")
        _,_,nu,dm,chiS,chiA,a = self._physical(kappa,chi1,chi2)
        v = _sqrt(x)
        vh = _pow(H * _pow(x, 1.5), 1/3)
        omega_avg = _pow(x,1.5)
        source1 = (H*H - 1) / (2*nu) + 1
        source2 = v * pphi
        rho,rho_log,f,f_vh = self._normal_coeffs(nu,dm,a,chiS,chiA)
        extra,extra_log = self._extra_coeffs(nu)
        ecc = self.ecc_modes.evaluate_jets(e,x,z,nu)
        total = Jet.constant(0.0, len(values))
        equal = abs(_real_scalar(dm.value)) < 1e-15
        for l in range(2, ELL_MAX+1):
            for m in range(1,l+1):
                epsilon = (l+m) % 2
                y = YLMS[m,l-epsilon]
                if equal and (m % 2):
                    pref_rho = self._equal_odd_prefix_rholm(v,vh,nu,chiS,chiA,a,l,m,len(values),FLUX_INPUTS.index("ln_q"))
                else:
                    prefix = _prefix_abs(nu,dm,l,m)
                    residual = _rholm(v,vh,nu,l,m,rho,rho_log,f,f_vh,extra,extra_log)
                    pref_rho = prefix * residual
                hnewton_without_prefix = (x ** ((l+epsilon)/2.0)) * y
                source = source1 if epsilon == 0 else source2
                tail = _tail(omega_avg,H,l,m)
                hlm = hnewton_without_prefix * source * tail * pref_rho * ecc[l,m]
                total += (m*m) * (omega*omega) * _abs2(hlm)
        total = _real_jet(total / (8*math.pi))
        return _real_scalar(total.value), np.asarray(total.derivative.real, dtype=float)


class EccentricRHSTangent:
    """Full six-state dissipative RHS and Jacobian for fixed initial state.

    Output Jacobian columns are RHS_INPUTS.  The state block is columns 0:6;
    physical geometric-unit parameters are (ln_q, chi1z, chi2z) in columns 6:9.
    ln(M) is absent from the dimensionless EOB RHS and enters later through
    initial/reference-frequency conditions and physical-unit conversion.
    """
    def __init__(self, source_root, mode_flags=None, rr_flags=None, kep_flags=None):
        self.source_root = Path(source_root)
        self.H = HamiltonianTangent(source_root)
        self.K = KeplerianTangent(self.source_root / KEPLERIAN_PATH)
        self.RRcorr = RRCorrectionTangent(source_root)
        self.flux = ModeFluxTangent(source_root, mode_flags=mode_flags)
        self.rr_flags = dict.fromkeys(KEP_FLAGS,1) if rr_flags is None else dict(rr_flags)
        self.kep_flags = dict.fromkeys(KEP_FLAGS,1) if kep_flags is None else dict(kep_flags)

    @staticmethod
    def _jet_from_external(value, derivative, ndim, columns):
        d = np.zeros(ndim, dtype=np.complex128)
        for source_col, target_col in enumerate(columns):
            d[target_col] = derivative[source_col]
        return Jet(value,d)

    def evaluate(self, values):
        values = np.asarray(values,dtype=float)
        if values.shape != (len(RHS_INPUTS),) or not np.all(np.isfinite(values)):
            raise ValueError(f"Expected {len(RHS_INPUTS)} finite values in RHS_INPUTS order")
        ndim=len(values)
        r,phi,pr,pphi,e,z,kappa,chi1,chi2 = _seed(values)
        # Hamiltonian: local inputs (r,phi,pr,pphi,kappa,chi1,chi2)
        h_point = values[[0,1,2,3,6,7,8]]
        h_val,h_jac = self.H.evaluate(h_point)
        h_columns=[0,1,2,3,6,7,8]
        hd=[self._jet_from_external(h_val[i],h_jac[i],ndim,h_columns) for i in range(6)]
        dHdr,dHdphi,dHdpr,dHdpphi,Hval,xi=hd
        omega=dHdpphi

        # Physical mass/spin combinations as Jets.
        _,_,nu,dm,chiS,chiA,_=ModeFluxTangent._physical(kappa,chi1,chi2)

        # Keplerian kernel partials, chained through omega and physical parameters.
        kin=[e,z,omega,nu,dm,chiS,chiA]
        kval=np.array([_real_scalar(item.value) for item in kin])
        k_out,k_jac=self.K.evaluate(kval,flags=self.kep_flags)
        k_input_jac=np.vstack([item.derivative.real for item in kin])
        k_total=k_jac @ k_input_jac
        edot=Jet(k_out[0],k_total[0]); zdot=Jet(k_out[1],k_total[1]); xavg=Jet(k_out[2],k_total[2])

        # Flux takes Hflux = nu*Hval exactly as RR_force_ecc does in v0.3.6.
        Hflux=nu*Hval
        fin=[pphi,e,z,xavg,omega,Hflux,kappa,chi1,chi2]
        fvals=np.array([_real_scalar(item.value) for item in fin])
        flux_value,flux_jac_local=self.flux.evaluate(fvals)
        f_input_jac=np.vstack([item.derivative.real for item in fin])
        flux=Jet(flux_value,flux_jac_local @ f_input_jac)

        # Eccentric RR correction factors C_r,C_phi.
        cin=[e,z,xavg,nu]
        cvals=np.array([_real_scalar(item.value) for item in cin])
        c_out,c_jac=self.RRcorr.evaluate(cvals,flags=self.rr_flags)
        c_input_jac=np.vstack([item.derivative.real for item in cin])
        c_total=c_jac @ c_input_jac
        Cr=Jet(c_out[0],c_total[0]); Cphi=Jet(c_out[1],c_total[1])

        # Assemble RR force using the already-audited algebraic kernel.
        rr_inputs=[pr,pphi,flux,nu,omega,Cr,Cphi]
        rr_values=np.array([_real_scalar(item.value) for item in rr_inputs])
        rr_out,rr_jac=rr_force_partials(rr_values)
        rr_input_jac=np.vstack([item.derivative.real for item in rr_inputs])
        rr_total=rr_jac @ rr_input_jac
        Fr=Jet(rr_out[0],rr_total[0]); Fphi=Jet(rr_out[1],rr_total[1])

        rhs=[xi*dHdpr,omega,-dHdr*xi+Fr,-dHdphi+Fphi,edot,zdot]
        primal=np.array([_real_scalar(item.value) for item in rhs])
        jac=np.array([item.derivative.real for item in rhs],dtype=float)
        if not np.all(np.isfinite(primal)) or not np.all(np.isfinite(jac)):
            raise ValueError("Nonfinite dissipative tangent RHS")
        return primal,jac

    def partials(self,t,y,parameters):
        """State/parameter partials for production variational trajectories.

        y=(r,phi,prstar,pphi,e,z), parameters=(ln_q,chi1z,chi2z).
        Returns F, dF/dy, dF/dparameters.
        """
        point=np.concatenate([np.asarray(y,dtype=float),np.asarray(parameters,dtype=float)])
        value,jac=self.evaluate(point)
        return value,jac[:,:6],jac[:,6:]


_PythonJet = Jet
try:
    from ._jet import Jet
except ModuleNotFoundError as error:
    if error.name != (__package__ + "._jet" if __package__ else "_jet"):
        raise
