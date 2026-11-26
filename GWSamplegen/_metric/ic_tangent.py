"""Analytic eccentric-initial-condition and secular-backward tangents for SEOBNRv5EHM.

Targets pyseobnr v0.3.6, commit bbc6c0b6c1d0377cab3642e575246a51aa9bb36e.
Finite differences are deliberately absent from this module; they belong only in
validation scripts.

Native geometric-unit input coordinates are
    (omega_avg, eccentricity, rel_anomaly, ln_q, chi1z, chi2z).
The total-mass derivative is chained later through omega_avg when the physical
reference frequency is held fixed.
"""
from __future__ import annotations

import ast
from . import source_digest
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, root_scalar

from .flux_tangent import Jet, ModeFluxTangent, _cos, _fabs, _log, _pow, _real_scalar, _sin, _sqrt
from .keplerian_tangent import Dual, FLAGS, MATH, _extract_assignments
from .next_tangents import H_PATH, FIT_PATH, HamiltonianTangent, RRCorrectionTangent, _ScalarComparisons, checked_source, extract_body, rr_force_partials

EXPECTED_COMMIT = "bbc6c0b6c1d0377cab3642e575246a51aa9bb36e"
UTILS_PATH = "pyseobnr/eob/utils/utils_eccentric.py"
SECULAR_PATH = "pyseobnr/eob/dynamics/secular_evolution_equations_flags/_implementation.pyx"
IC_PATH = "pyseobnr/eob/dynamics/initial_conditions_aligned_ecc_opt.py"
EXPECTED_SOURCE_HASHES = {
    UTILS_PATH: "3a3d9800964deb8608b7ad82e5c33fecec846b762741ebcfffa6c764402aea57",
    SECULAR_PATH: "3467e80f8b759d3ce09f2396ad5dcf8f66f6e832e481c03598a8309616978187",
    IC_PATH: "cb5c15905921950d673baa3b1a516a836d41282a15b8b64761cb8ff3e9d3b507",
}

IC_INPUTS = ("omega_avg", "eccentricity", "rel_anomaly", "ln_q", "chi1z", "chi2z")
IC_OUTPUTS = ("r0", "pphi0", "prstar0")
SECULAR_OUTPUTS = ("t_start", "eccentricity", "rel_anomaly", "omega_avg")

PN_FUNCTIONS = (
    "dot_phi_omega_avg_e_z",
    "r_omega_avg_e_z",
    "pphi_omega_avg_e_z",
    "r_diss_omega_avg_e_z",
    "pphi_diss_omega_avg_e_z",
    "prstar_omega_avg_e_z",
    "dot_prstar_omega_avg_e_z",
    "dot_r_pphi_e_z",
    "dot_r_diss_ecc_pphi_e_z",
)


def _sha256(path):
    return source_digest(Path(path))


def _seed_jets(values):
    values = np.asarray(values, dtype=float)
    eye = np.eye(len(values))
    return [Jet(value, eye[i]) for i, value in enumerate(values)]


def _as_jet(value, ndim):
    return value if isinstance(value, Jet) else Jet.constant(value, ndim)


def _jet_primal(x):
    return _real_scalar(x.value if isinstance(x, Jet) else x)


def _jet_derivative(x, ndim):
    if isinstance(x, Jet):
        return np.asarray(x.derivative.real, dtype=float)
    return np.zeros(ndim, dtype=float)


class Jet2:
    """Real scalar carrying first and second derivatives."""
    __array_priority__ = 2000

    def __init__(self, value, gradient, hessian):
        self.value = float(value)
        self.gradient = np.asarray(gradient, dtype=float)
        self.hessian = np.asarray(hessian, dtype=float)
        n = len(self.gradient)
        if self.hessian.shape != (n, n):
            raise ValueError("Jet2 Hessian has the wrong shape")

    @classmethod
    def constant(cls, value, ndim):
        return cls(value, np.zeros(ndim), np.zeros((ndim, ndim)))

    @classmethod
    def variable(cls, value, ndim, index):
        g = np.zeros(ndim)
        g[index] = 1.0
        return cls(value, g, np.zeros((ndim, ndim)))

    def _pair(self, other):
        return other if isinstance(other, Jet2) else Jet2.constant(other, len(self.gradient))

    def __add__(self, other):
        other = self._pair(other)
        return Jet2(self.value + other.value, self.gradient + other.gradient, self.hessian + other.hessian)

    __radd__ = __add__

    def __neg__(self):
        return Jet2(-self.value, -self.gradient, -self.hessian)

    def __sub__(self, other):
        return self + (-self._pair(other))

    def __rsub__(self, other):
        return self._pair(other) - self

    def __mul__(self, other):
        other = self._pair(other)
        g = self.gradient * other.value + self.value * other.gradient
        H = (
            self.hessian * other.value
            + self.value * other.hessian
            + np.outer(self.gradient, other.gradient)
            + np.outer(other.gradient, self.gradient)
        )
        return Jet2(self.value * other.value, g, H)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * self._pair(other) ** -1.0

    def __rtruediv__(self, other):
        return self._pair(other) / self

    def __pow__(self, exponent):
        if isinstance(exponent, Jet2):
            raise TypeError("Jet2 only needs constant exponents for the pinned Hamiltonian")
        p = float(exponent)
        value = self.value ** p
        if p == 0:
            return Jet2.constant(1.0, len(self.gradient))
        fp = p * self.value ** (p - 1)
        fpp = p * (p - 1) * self.value ** (p - 2) if p != 1 else 0.0
        H = fp * self.hessian + fpp * np.outer(self.gradient, self.gradient)
        return Jet2(value, fp * self.gradient, H)


def _j2_unary(x, f, fp, fpp):
    if not isinstance(x, Jet2):
        return f(x)
    value = f(x.value)
    first = fp(x.value, value)
    second = fpp(x.value, value)
    return Jet2(value, first * x.gradient, first * x.hessian + second * np.outer(x.gradient, x.gradient))


def _j2_log(x):
    return _j2_unary(x, math.log, lambda z, out: 1.0 / z, lambda z, out: -1.0 / (z * z))


def _j2_sqrt(x):
    return _j2_unary(x, math.sqrt, lambda z, out: 0.5 / out, lambda z, out: -0.25 / (z * out))


def _j2_exp(x):
    return _j2_unary(x, math.exp, lambda z, out: out, lambda z, out: out)


def _j2_value(x):
    if isinstance(x, Jet2):
        return x.value
    return x.value if isinstance(x, Dual) else x


class HamiltonianSecondOrder:
    """Second-order AD of the already-audited pinned Hamiltonian dynamics body.

    For output ``dHdr``, its gradient contains the ordinary Hamiltonian Hessian
    row and its Hessian contains the third derivatives needed by IC_diss_ecc.
    Likewise grad(xi)[r] is production ``auxderivs()[3]`` and its derivative is
    obtained from Hessian(xi).
    """

    def __init__(self, source_root):
        self.source_root = Path(source_root)
        # Reuse the hash guards and calibration definitions from the validated
        # first-order implementation.
        base = HamiltonianTangent(source_root)
        self.a6, self.dSO = base.a6, base.dSO
        source = checked_source(source_root, H_PATH)
        body = extract_body(source, "dynamics")
        energy = extract_body(source, "evaluate_H")
        code = "def evaluate_H(q,p,chi_1,chi_2,m_1,m_2,M,nu,X_1,X_2,a6,dSO):\n" + "\n".join("    " + line for line in energy.splitlines())
        code += "\ndef evaluate(self,q,p,chi_1,chi_2,m_1,m_2):\n" + "\n".join("    " + line for line in body.splitlines())
        tree = ast.fix_missing_locations(_ScalarComparisons().visit(ast.parse(code)))
        namespace = {"log": _j2_log, "sqrt": _j2_sqrt, "_value": _j2_value, "ValueError": ValueError, "__builtins__": {}}
        exec(compile(tree, "<pinned_hamiltonian_second_order>", "exec"), namespace)
        self.function = namespace["evaluate"]

    def evaluate(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (7,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected seven Hamiltonian inputs")
        if values[0] <= 0 or values[4] < 0 or max(abs(values[5]), abs(values[6])) > 1:
            raise ValueError("Invalid Hamiltonian coordinates")
        n = 7
        r, phi, pr, pphi, kappa, chi1, chi2 = [Jet2.variable(v, n, i) for i, v in enumerate(values)]
        qratio = _j2_exp(kappa)
        m1, m2 = qratio / (1 + qratio), 1 / (1 + qratio)
        M = m1 + m2
        nu = m1 * m2 / M**2
        X1, X2 = m1 / M, m2 / M
        nu_fit = qratio / (1 + qratio) ** 2
        calibration = SimpleNamespace(a6=self.a6(nu_fit), dSO=self.dSO(nu_fit, m1 * chi1 + m2 * chi2, m1 * chi1 - m2 * chi2))
        parameters = SimpleNamespace(M=M, nu=nu, X_1=X1, X_2=X2)
        state = SimpleNamespace(EOBpars=SimpleNamespace(c_coeffs=calibration, p_params=parameters))
        output = self.function(state, (r, phi), (pr, pphi), chi1, chi2, m1, m2)
        output = [x if isinstance(x, Jet2) else Jet2.constant(x, n) for x in output]
        primal = np.array([x.value for x in output], dtype=float)
        jac = np.array([x.gradient for x in output], dtype=float)
        hess = np.array([x.hessian for x in output], dtype=float)
        if not np.all(np.isfinite(primal)) or not np.all(np.isfinite(jac)) or not np.all(np.isfinite(hess)):
            raise ValueError("Nonfinite second-order Hamiltonian result")
        return primal, jac, hess


class PNInitialDataTangent:
    """AD-compatible copies of the exact pinned Python PN IC expressions."""

    def __init__(self, source_root):
        path = Path(source_root) / UTILS_PATH
        if _sha256(path) != EXPECTED_SOURCE_HASHES[UTILS_PATH]:
            raise ValueError(f"Unaudited source {UTILS_PATH}: {_sha256(path)}")
        tree = ast.parse(path.read_text())
        definitions = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in PN_FUNCTIONS:
                node.decorator_list = []
                definitions.append(node)
        found = {node.name for node in definitions}
        missing = set(PN_FUNCTIONS) - found
        if missing:
            raise ValueError(f"Missing pinned PN functions: {sorted(missing)}")
        np_ad = SimpleNamespace(cos=_cos, sin=_sin, sqrt=_sqrt, pi=math.pi)
        namespace = {"np": np_ad}
        exec(compile(ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[])), "<pinned_utils_eccentric>", "exec"), namespace)
        self.functions = {name: namespace[name] for name in PN_FUNCTIONS}

    def __getattr__(self, name):
        try:
            return self.functions[name]
        except KeyError:
            raise AttributeError(name) from None


class SecularKernelTangent:
    """Forward AD of the pinned (e,z,x) secular generated kernel."""

    @staticmethod
    def _compile(source):
        # Same strict assignment subset used by keplerian_tangent, but place
        # the statements inside one Python function so an ODE evaluation does
        # not pay an exec() cost at every RHS call.
        statements = []
        active = False
        signature = False
        docstring = False
        for line in source.splitlines():
            if line.startswith("    cdef void _initialize(self") or line.startswith("    cdef void _compute(self"):
                active = not line.rstrip().endswith("):")
                signature = active
                continue
            if active and __import__('re').match(r"    (?:cdef |cpdef |def )", line):
                active = False
            if not active:
                continue
            text = line.strip()
            if signature:
                if text == '):':
                    signature = False
                continue
            if text.startswith('"""'):
                docstring = not docstring
                continue
            if docstring or not text or text.startswith("#") or text == "cdef:":
                continue
            if text.startswith("double "):
                text = text[len("double "):]
            node = ast.parse(text).body
            if len(node) != 1 or not isinstance(node[0], ast.Assign):
                raise ValueError(f"Unsupported secular source statement: {text[:100]}")
            statements.append(node[0])
        if not statements:
            raise ValueError("No secular generated assignments found")
        args = ["e", "z", "x", "nu", "delta", "chiS", "chiA"] + list(FLAGS)
        function = ast.FunctionDef(
            name="generated",
            args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=a) for a in args], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[
                ast.Assign(targets=[ast.Name(id="self", ctx=ast.Store())], value=ast.Call(func=ast.Name(id="SimpleNamespace", ctx=ast.Load()), args=[], keywords=[])),
                *statements,
                ast.Return(value=ast.Tuple(elts=[
                    ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="edotExpResumParser", ctx=ast.Load()),
                    ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="zdotParser", ctx=ast.Load()),
                    ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="xdotExpResumParser", ctx=ast.Load()),
                ], ctx=ast.Load())),
            ],
            decorator_list=[],
        )
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        namespace = {"SimpleNamespace": SimpleNamespace, "cmath": MATH, "M_EULER_GAMA": 0.5772156649015329, "__builtins__": {}}
        exec(compile(module, "<pinned_secular_generated>", "exec"), namespace)
        return namespace["generated"]

    def __init__(self, source_root, flags=None):
        path = Path(source_root) / SECULAR_PATH
        actual = _sha256(path)
        if actual != EXPECTED_SOURCE_HASHES[SECULAR_PATH]:
            raise ValueError(f"Unaudited source {SECULAR_PATH}: {actual}")
        self.function = self._compile(path.read_text())
        self.flags = dict.fromkeys(FLAGS, 1) if flags is None else dict(flags)
        if set(self.flags) != set(FLAGS) or any(v not in (0, 1) for v in self.flags.values()):
            raise ValueError("Supply all five secular PN flags as 0 or 1")

    def kernel(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (7,):
            raise ValueError("Expected (e,z,x,nu,delta,chiS,chiA)")
        eye = np.eye(7)
        variables = [Dual(v, eye[i]) for i, v in enumerate(values)]
        outputs = self.function(*variables, *[self.flags[name] for name in FLAGS])
        primal = np.array([o.value if isinstance(o, Dual) else o for o in outputs], dtype=float)
        jac = np.array([o.derivative if isinstance(o, Dual) else np.zeros(7) for o in outputs], dtype=float)
        return primal, jac

    def evaluate(self, values):
        """Inputs (e,z,x,ln_q,chi1z,chi2z), outputs (edot,zdot,xdot)."""
        values = np.asarray(values, dtype=float)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected six secular tangent inputs")
        e, z, x, kappa, chi1, chi2 = values
        if not (0 <= e < 1) or x <= 0 or kappa < 0:
            raise ValueError("Invalid secular inputs")
        q = math.exp(kappa)
        m1, m2 = q / (1 + q), 1 / (1 + q)
        nu = m1 * m2
        delta = m1 - m2
        chiS = 0.5 * (chi1 + chi2)
        chiA = 0.5 * (chi1 - chi2)
        primal, kernel_jac = self.kernel([e, z, x, nu, delta, chiS, chiA])
        transform = np.zeros((7, 6))
        transform[0, 0] = 1
        transform[1, 1] = 1
        transform[2, 2] = 1
        transform[3, 3] = -nu * delta
        transform[4, 3] = 2 * nu
        transform[5, 4] = 0.5
        transform[5, 5] = 0.5
        transform[6, 4] = 0.5
        transform[6, 5] = -0.5
        return primal, kernel_jac @ transform


class SecularBackwardTangent:
    """Continuous secular-backward tangent stopped at r(e,z,x)=r_stop.

    The tangent is defined for the underlying continuous ODE/event map.
    Production pySEOBNR locates the same event after adaptive GSL stepping
    using a CubicSpline/root reconstruction, so tiny primal discrepancies
    from production are numerical integration artefacts, not differentiated.
    """

    def __init__(self, source_root, flags=None):
        self.kernel = SecularKernelTangent(source_root, flags=flags)
        self.pn = PNInitialDataTangent(source_root)
        self.flags = dict.fromkeys(FLAGS, 1)
        if flags is not None:
            self.flags.update(flags)

    def _event_jet(self, e, z, x, kappa, chi1, chi2, r_stop):
        jets = [e, z, x, kappa, chi1, chi2]
        ndim = next(len(j.derivative) for j in jets if isinstance(j, Jet))
        e, z, x, kappa, chi1, chi2 = [_as_jet(v, ndim) for v in jets]
        _, _, nu, delta, chiS, chiA, _ = ModeFluxTangent._physical(kappa, chi1, chi2)
        flags = dict(self.flags)
        flags["flagPA"] = 1
        r = self.pn.r_omega_avg_e_z(x ** 1.5, e, z, nu, delta, chiA, chiS, flags)
        return r - r_stop

    def evaluate(self, values, r_stop, rtol=1e-11, atol=1e-12, max_abs_time=1e7):
        values = np.asarray(values, dtype=float)
        if values.shape != (6,):
            raise ValueError("Expected IC_INPUTS")
        omega0, e0, z0, kappa, chi1, chi2 = values
        if omega0 <= 0 or not (0 <= e0 < 1) or r_stop <= 0:
            raise ValueError("Invalid secular-backward inputs")
        x0 = omega0 ** (2.0 / 3.0)
        y0 = np.array([e0, z0, x0], dtype=float)
        S0 = np.zeros((3, 6))
        S0[0, 1] = 1
        S0[1, 2] = 1
        S0[2, 0] = (2.0 / 3.0) * omega0 ** (-1.0 / 3.0)
        params = np.array([kappa, chi1, chi2], dtype=float)

        # Require the event to be in the backward direction.
        event0 = _jet_primal(self._event_jet(
            Jet.constant(e0, 1), Jet.constant(z0, 1), Jet.constant(x0, 1),
            Jet.constant(kappa, 1), Jet.constant(chi1, 1), Jet.constant(chi2, 1), r_stop,
        ))
        if event0 >= 0:
            raise ValueError("Secular backward integration requested although r_start >= r_stop")

        def aug_rhs(t, aug):
            y = aug[:3]
            S = aug[3:].reshape(3, 6)
            F, jac = self.kernel.evaluate(np.concatenate([y, params]))
            A = jac[:, :3]
            B = jac[:, 3:]
            P = np.zeros((3, 6))
            P[:, 3:] = np.eye(3)
            return np.concatenate([F, (A @ S + B @ P).ravel()])

        def event(t, aug):
            e, z, x = aug[:3]
            one = np.zeros(6)
            # Event value only; derivative is evaluated analytically below.
            j = self._event_jet(
                Jet(e, one), Jet(z, one), Jet(x, one),
                Jet(kappa, one), Jet(chi1, one), Jet(chi2, one), r_stop,
            )
            return _jet_primal(j)

        event.terminal = True
        event.direction = 0
        aug0 = np.concatenate([y0, S0.ravel()])
        sol = solve_ivp(aug_rhs, (0.0, -abs(float(max_abs_time))), aug0, method="DOP853", rtol=rtol, atol=atol, events=event)
        if not sol.success or not len(sol.t_events[0]):
            raise RuntimeError("Secular tangent integration did not reach r_stop")
        te = float(sol.t_events[0][0])
        aug_e = sol.y_events[0][0]
        y = aug_e[:3]
        S = aug_e[3:].reshape(3, 6)
        F, _ = self.kernel.evaluate(np.concatenate([y, params]))

        # Analytic event derivative g_y S + g_lambda over g_y F.
        dim = 6
        ej = Jet(y[0], np.eye(dim)[0])
        zj = Jet(y[1], np.eye(dim)[1])
        xj = Jet(y[2], np.eye(dim)[2])
        kj = Jet(kappa, np.eye(dim)[3])
        c1j = Jet(chi1, np.eye(dim)[4])
        c2j = Jet(chi2, np.eye(dim)[5])
        gj = self._event_jet(ej, zj, xj, kj, c1j, c2j, r_stop)
        grad = np.asarray(gj.derivative.real, dtype=float)
        gy, gp = grad[:3], grad[3:]
        P = np.zeros((3, 6)); P[:, 3:] = np.eye(3)
        numerator = gy @ S + gp @ P
        denominator = float(gy @ F)
        if abs(denominator) < 1e-12:
            raise RuntimeError("Secular r=r_stop event is tangent/grazing")
        dt = -numerator / denominator
        S_event = S + F[:, None] * dt[None, :]

        e1, z1, x1 = y
        omega1 = x1 ** 1.5
        domega = 1.5 * math.sqrt(x1) * S_event[2]
        z_wrapped = float(z1 % (2 * math.pi))
        if min(z_wrapped, 2 * math.pi - z_wrapped) < 1e-8:
            raise RuntimeError("Rel-anomaly wrapping boundary; derivative is branch-dependent")
        output = np.array([te, e1, z_wrapped, omega1], dtype=float)
        jac = np.vstack([dt, S_event[0], S_event[1], domega])
        return output, jac


class DirectICTangent:
    """Analytic tangent of compute_IC_ecc_opt for EccIC=1 at fixed branch."""

    def __init__(self, source_root, flags=None, mode_flags=None, rr_flags=None):
        self.source_root = Path(source_root)
        ic_path = self.source_root / IC_PATH
        if _sha256(ic_path) != EXPECTED_SOURCE_HASHES[IC_PATH]:
            raise ValueError(f"Unaudited source {IC_PATH}: {_sha256(ic_path)}")
        self.H1 = HamiltonianTangent(source_root)
        self.H2 = HamiltonianSecondOrder(source_root)
        self.pn = PNInitialDataTangent(source_root)
        self.flux = ModeFluxTangent(source_root, mode_flags=mode_flags)
        self.rrcorr = RRCorrectionTangent(source_root)
        self.flags = dict.fromkeys(FLAGS, 1)
        if flags is not None:
            self.flags.update(flags)
        self.rr_flags = dict(self.flags) if rr_flags is None else dict(rr_flags)

    @staticmethod
    def _physical(kappa, chi1, chi2):
        return ModeFluxTangent._physical(kappa, chi1, chi2)

    def _pn_bundle(self, jets):
        omega, e, z, kappa, chi1, chi2 = jets
        _, _, nu, delta, chiS, chiA, _ = self._physical(kappa, chi1, chi2)
        cons = dict(self.flags); cons["flagPA"] = 0
        diss = dict(self.flags); diss["flagPA"] = 1
        return dict(
            omega_inst=self.pn.dot_phi_omega_avg_e_z(omega, e, z, nu, delta, chiA, chiS, cons),
            r_guess=self.pn.r_omega_avg_e_z(omega, e, z, nu, delta, chiA, chiS, cons),
            pphi_guess=self.pn.pphi_omega_avg_e_z(omega, e, z, nu, delta, chiA, chiS, cons),
            pr_star=self.pn.prstar_omega_avg_e_z(omega, e, z, nu, delta, chiA, chiS, cons),
            dot_prstar=self.pn.dot_prstar_omega_avg_e_z(omega, e, z, nu, delta, chiA, chiS, cons),
            r_diss=self.pn.r_diss_omega_avg_e_z(omega, e, z, nu, diss),
            pphi_diss=self.pn.pphi_diss_omega_avg_e_z(omega, e, z, nu, diss),
            nu=nu, delta=delta, chiS=chiS, chiA=chiA,
        )

    def _cons_residual_primal(self, u, pr_star, dot_prstar, omega_inst, kappa, chi1, chi2):
        point = np.array([u[0], 0.0, pr_star, u[1], kappa, chi1, chi2], dtype=float)
        h, _ = self.H1.evaluate(point)
        return np.array([h[3] - omega_inst, dot_prstar + h[5] * h[0]], dtype=float)

    def _solve_cons(self, guess, pr_star, dot_prstar, omega_inst, kappa, chi1, chi2):
        args = (pr_star, dot_prstar, omega_inst, kappa, chi1, chi2)
        def f(u):
            return self._cons_residual_primal(u, *args)
        count = 0
        try:
            count += 1
            res = root(f, guess, tol=6e-12, method="hybr", options={"factor": 0.1, "eps": 1e-3})
            if not res.success:
                count += 1
                res = root(f, res.x, tol=6e-12, method="hybr", options={"factor": 0.1, "eps": 1e-3})
            if res.success:
                return np.asarray(res.x, dtype=float), count
        except Exception:
            pass
        for method in ["broyden1", "diagbroyden", "lm", "broyden2", "anderson", "linearmixing", "excitingmixing", "krylov", "df-sane"]:
            try:
                count += 1
                res = root(f, guess, tol=6e-12, method=method)
                if res.success:
                    return np.asarray(res.x, dtype=float), count
                count += 1
                res2 = root(f, res.x, tol=6e-12)
                if res2.success:
                    return np.asarray(res2.x, dtype=float), count
            except Exception:
                continue
        raise ValueError("Conservative eccentric IC root failed")

    def _cons_tangent(self, u, bundle, inputs):
        ndim = len(inputs)
        pr_star = bundle["pr_star"]
        dot_prstar = bundle["dot_prstar"]
        omega_inst = bundle["omega_inst"]
        _, _, _, kappa, chi1, chi2 = inputs
        hval, hjac, _ = self.H2.evaluate([u[0], 0.0, _jet_primal(pr_star), u[1], _jet_primal(kappa), _jet_primal(chi1), _jet_primal(chi2)])
        # R_u from analytic Hamiltonian derivatives.
        R_u = np.array([
            [hjac[3, 0], hjac[3, 3]],
            [hjac[5, 0] * hval[0] + hval[5] * hjac[0, 0], hjac[5, 3] * hval[0] + hval[5] * hjac[0, 3]],
        ], dtype=float)
        # Fixed-u physical-input chain.
        local_map = np.zeros((7, ndim))
        local_map[2] = _jet_derivative(pr_star, ndim)
        local_map[4, 3] = 1
        local_map[5, 4] = 1
        local_map[6, 5] = 1
        dh = hjac @ local_map
        R_lambda = np.vstack([
            dh[3] - _jet_derivative(omega_inst, ndim),
            _jet_derivative(dot_prstar, ndim) + dh[5] * hval[0] + hval[5] * dh[0],
        ])
        if np.linalg.cond(R_u) > 1e12:
            raise RuntimeError("Conservative IC implicit Jacobian is ill-conditioned")
        du = -np.linalg.solve(R_u, R_lambda)
        return Jet(u[0], du[0]), Jet(u[1], du[1]), R_u

    def _rr_force(self, pr, pphi, e, z, x, omega, Hval, kappa, chi1, chi2):
        ndim = len(pr.derivative)
        _, _, nu, _, _, _, _ = self._physical(kappa, chi1, chi2)
        Hflux = nu * Hval
        fin = [pphi, e, z, x, omega, Hflux, kappa, chi1, chi2]
        fvals = np.array([_jet_primal(v) for v in fin])
        fv, fj = self.flux.evaluate(fvals)
        fmap = np.vstack([_jet_derivative(v, ndim) for v in fin])
        flux = Jet(fv, fj @ fmap)
        cin = [e, z, x, nu]
        cvals = np.array([_jet_primal(v) for v in cin])
        cv, cj = self.rrcorr.evaluate(cvals, flags=self.rr_flags)
        cmap = np.vstack([_jet_derivative(v, ndim) for v in cin])
        ctot = cj @ cmap
        Cr, Cphi = Jet(cv[0], ctot[0]), Jet(cv[1], ctot[1])
        rin = [pr, pphi, flux, nu, omega, Cr, Cphi]
        rval = np.array([_jet_primal(v) for v in rin])
        rv, rj = rr_force_partials(rval)
        rmap = np.vstack([_jet_derivative(v, ndim) for v in rin])
        rtot = rj @ rmap
        return Jet(rv[0], rtot[0]), Jet(rv[1], rtot[1])

    def _diss_residual_jet(self, pr_value, r0, pphi0, dot_r_cons, dot_r_diss, inputs):
        # Augmented directions: [prroot, six native inputs].
        n_global = len(inputs)
        ndim = n_global + 1
        omega_avg, e, z, kappa, chi1, chi2 = inputs
        def augment_global(j):
            return Jet(_jet_primal(j), np.concatenate([[0.0], _jet_derivative(j, n_global)]))
        r = augment_global(r0); pphi = augment_global(pphi0)
        drc = augment_global(dot_r_cons); drd = augment_global(dot_r_diss)
        omavg = augment_global(omega_avg); ej = augment_global(e); zj = augment_global(z)
        kj = augment_global(kappa); c1j = augment_global(chi1); c2j = augment_global(chi2)
        pr = Jet(pr_value, np.r_[1.0, np.zeros(n_global)])

        local_values = [_jet_primal(r), 0.0, pr_value, _jet_primal(pphi), _jet_primal(kj), _jet_primal(c1j), _jet_primal(c2j)]
        hval, hjac, hhess = self.H2.evaluate(local_values)
        Jloc = np.zeros((7, ndim))
        Jloc[0] = r.derivative.real
        Jloc[2] = pr.derivative.real
        Jloc[3] = pphi.derivative.real
        Jloc[4] = kj.derivative.real
        Jloc[5] = c1j.derivative.real
        Jloc[6] = c2j.derivative.real
        h = [Jet(hval[i], hjac[i] @ Jloc) for i in range(6)]
        dHdr, _, dHdpr, omega, Hval, xi = h
        dxidr = Jet(hjac[5, 0], hhess[5, 0] @ Jloc)
        d2Hdr2 = Jet(hjac[0, 0], hhess[0, 0] @ Jloc)
        d2HdrdL = Jet(hjac[0, 3], hhess[0, 3] @ Jloc)
        x = omavg ** (2.0 / 3.0)
        Fr, Fphi = self._rr_force(pr, pphi, ej, zj, x, omega, Hval, kj, c1j, c2j)
        dotH = dHdpr * Fr + omega * Fphi
        denom = omega * d2Hdr2 + dHdr * (dxidr * omega / xi - d2HdrdL)
        rdot = drc + drd - dotH * d2HdrdL / denom
        return rdot - xi * dHdpr

    def _solve_pr(self, r0, pphi0, dot_r_cons, dot_r_diss, inputs, guess):
        def f(pr):
            return _jet_primal(self._diss_residual_jet(float(np.asarray(pr).item()), r0, pphi0, dot_r_cons, dot_r_diss, inputs))
        try:
            sol = root_scalar(f, bracket=[-1.0, 1.0], xtol=1e-12, rtol=1e-10)
            if sol.converged:
                return float(sol.root)
        except Exception:
            pass
        sol = root(lambda u: np.array([f(u)]), np.array([guess]), tol=6e-12, method="hybr", options={"factor": 0.1, "eps": 1e-3})
        if not sol.success:
            raise ValueError("Dissipative eccentric IC root failed")
        return float(sol.x[0])

    def evaluate(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected IC_INPUTS")
        omega, e, z, kappa, chi1, chi2 = values
        if omega <= 0 or not (0 <= e < 1) or kappa < 0:
            raise ValueError("Invalid eccentric IC inputs")
        inputs = _seed_jets(values)
        bundle = self._pn_bundle(inputs)
        guess = np.array([_jet_primal(bundle["r_guess"]), _jet_primal(bundle["pphi_guess"])])
        u, attempts = self._solve_cons(
            guess, _jet_primal(bundle["pr_star"]), _jet_primal(bundle["dot_prstar"]),
            _jet_primal(bundle["omega_inst"]), kappa, chi1, chi2,
        )
        r_cons, pphi_cons, R_u = self._cons_tangent(u, bundle, inputs)
        r0 = r_cons + bundle["r_diss"]
        pphi0 = pphi_cons + bundle["pphi_diss"]
        _, _, nu, delta, chiS, chiA, _ = self._physical(inputs[3], inputs[4], inputs[5])
        cons = dict(self.flags); cons["flagPA"] = 0
        diss = dict(self.flags); diss["flagPA"] = 1
        dot_r_cons = self.pn.dot_r_pphi_e_z(pphi_cons, inputs[1], inputs[2], nu, delta, chiA, chiS, cons)
        dot_r_diss = self.pn.dot_r_diss_ecc_pphi_e_z(pphi_cons, inputs[1], inputs[2], nu, diss)
        pr_guess = self.pn.prstar_omega_avg_e_z(inputs[0], inputs[1], inputs[2], nu, delta, chiA, chiS, diss)
        pr0_value = self._solve_pr(r0, pphi0, dot_r_cons, dot_r_diss, inputs, _jet_primal(pr_guess))
        G = self._diss_residual_jet(pr0_value, r0, pphi0, dot_r_cons, dot_r_diss, inputs)
        Gd = np.asarray(G.derivative.real, dtype=float)
        if abs(Gd[0]) < 1e-12:
            raise RuntimeError("Dissipative IC implicit derivative is singular")
        dpr = -Gd[1:] / Gd[0]
        pr0 = Jet(pr0_value, dpr)
        out = [r0, pphi0, pr0]
        primal = np.array([_jet_primal(v) for v in out])
        jac = np.array([_jet_derivative(v, 6) for v in out])
        diagnostics = dict(
            conservative_root_attempts=int(attempts),
            conservative_condition=float(np.linalg.cond(R_u)),
            dissipative_root_slope=float(Gd[0]),
            conservative_root=[float(u[0]), float(u[1])],
        )
        return primal, jac, diagnostics


class RetryBranchICTangent:
    """IC map for a fixed successful retry branch r_start_min in {10,15,20}."""

    def __init__(self, source_root, flags=None, mode_flags=None, rr_flags=None):
        self.direct = DirectICTangent(source_root, flags=flags, mode_flags=mode_flags, rr_flags=rr_flags)
        self.secular = SecularBackwardTangent(source_root, flags=flags)
        self.pn = self.direct.pn
        self.flags = self.direct.flags

    def starting_separation(self, values):
        jets = _seed_jets(values)
        omega, e, z, kappa, chi1, chi2 = jets
        _, _, nu, delta, chiS, chiA, _ = ModeFluxTangent._physical(kappa, chi1, chi2)
        flags = dict(self.flags); flags["flagPA"] = 1
        r = self.pn.r_omega_avg_e_z(omega, e, z, nu, delta, chiA, chiS, flags)
        return _jet_primal(r), _jet_derivative(r, 6)

    def evaluate(self, values, r_start_min=10.0, secular_bwd_int=True):
        values = np.asarray(values, dtype=float)
        if float(r_start_min) not in (10.0, 15.0, 20.0):
            raise ValueError("This research retry wrapper uses r_start_min in {10,15,20}")
        r_start, dr_start = self.starting_separation(values)
        if secular_bwd_int and r_start < r_start_min:
            sec, Jsec = self.secular.evaluate(values, float(r_start_min))
            # direct IC coordinates are (omega,e,z,kappa,chi1,chi2)
            new_values = np.array([sec[3], sec[1], sec[2], values[3], values[4], values[5]])
            T = np.zeros((6, 6))
            T[0] = Jsec[3]
            T[1] = Jsec[1]
            T[2] = Jsec[2]
            T[3:, 3:] = np.eye(3)
            ic, Jlocal, diag = self.direct.evaluate(new_values)
            J = Jlocal @ T
            meta = dict(
                r_start=float(r_start), r_start_min=float(r_start_min), used_secular=True,
                secular_output=sec.tolist(), secular_jacobian=Jsec.tolist(),
                direct_input=new_values.tolist(), direct_diagnostics=diag,
            )
        else:
            ic, J, diag = self.direct.evaluate(values)
            meta = dict(
                r_start=float(r_start), r_start_min=float(r_start_min), used_secular=False,
                direct_input=values.tolist(), direct_diagnostics=diag,
            )
        meta["r_start_derivative"] = dr_start.tolist()
        return ic, J, meta
