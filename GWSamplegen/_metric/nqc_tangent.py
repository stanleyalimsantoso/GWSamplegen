"""Analytic/semi-analytic tangent of the pySEOBNR v0.3.6 SEOBNRv5EHM NQC stage.

Pinned source: pyseobnr v0.3.6, commit
bbc6c0b6c1d0377cab3642e575246a51aa9bb36e.

This file deliberately does not differentiate the eccentric/QC dynamics or the
QC/eccentric alignment.  Those quantities enter through the explicit tangent
interface below.  The NQC coefficient solves and the cubic-spline interpolation
(including moving knots and moving evaluation time) are differentiated
analytically.

An optional attachment_response supplies physical time jets of the underlying
variational solution. In that mode the native splines still supply coefficient
values, while the response solves use those physical jets. It approximates the
smooth physical family, not the exact derivative of sampled spline artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping
import warnings

import numpy as np

PINNED_COMMIT = "bbc6c0b6c1d0377cab3642e575246a51aa9bb36e"
PINNED_VERSION = "0.3.6"


class NQCTangentError(RuntimeError):
    pass


@dataclass
class NQCDiagnostics:
    attachment_time: Dict[tuple[int, int], float]
    stencil: Dict[tuple[int, int], tuple[int, int, int]]
    condition_Q: Dict[tuple[int, int], float]
    condition_P: Dict[tuple[int, int], float]
    nonsmooth: list[str]


class Dual:
    """Small forward-mode scalar dual number with a vector derivative."""

    __array_priority__ = 10000

    def __init__(self, val: Any, der: Any):
        self.val = float(val)
        self.der = np.asarray(der, dtype=float)

    @staticmethod
    def coerce(x: Any, n: int) -> "Dual":
        if isinstance(x, Dual):
            return x
        return Dual(x, np.zeros(n, dtype=float))

    def _bin(self, other: Any, op: str) -> "Dual":
        other = Dual.coerce(other, self.der.size)
        if op == "add":
            return Dual(self.val + other.val, self.der + other.der)
        if op == "sub":
            return Dual(self.val - other.val, self.der - other.der)
        if op == "mul":
            return Dual(self.val * other.val, self.der * other.val + self.val * other.der)
        if op == "div":
            return Dual(self.val / other.val, (self.der * other.val - self.val * other.der) / other.val**2)
        raise NotImplementedError(op)

    def __add__(self, other: Any) -> "Dual": return self._bin(other, "add")
    def __radd__(self, other: Any) -> "Dual": return self.__add__(other)
    def __sub__(self, other: Any) -> "Dual": return self._bin(other, "sub")
    def __rsub__(self, other: Any) -> "Dual": return Dual.coerce(other, self.der.size)._bin(self, "sub")
    def __mul__(self, other: Any) -> "Dual": return self._bin(other, "mul")
    def __rmul__(self, other: Any) -> "Dual": return self.__mul__(other)
    def __truediv__(self, other: Any) -> "Dual": return self._bin(other, "div")
    def __rtruediv__(self, other: Any) -> "Dual": return Dual.coerce(other, self.der.size)._bin(self, "div")
    def __neg__(self) -> "Dual": return Dual(-self.val, -self.der)
    def __pos__(self) -> "Dual": return self

    def __pow__(self, power: Any) -> "Dual":
        if isinstance(power, Dual):
            if self.val <= 0:
                raise NQCTangentError("Dual exponent requires positive base")
            val = self.val**power.val
            der = val * (power.der * np.log(self.val) + power.val * self.der / self.val)
            return Dual(val, der)
        power = float(power)
        val = self.val**power
        if power == 0:
            return Dual(val, np.zeros_like(self.der))
        return Dual(val, power * self.val ** (power - 1.0) * self.der)

    def __rpow__(self, base: Any) -> "Dual":
        base = float(base)
        val = base**self.val
        return Dual(val, val * np.log(base) * self.der)

    def __abs__(self) -> "Dual":
        if self.val > 0:
            return Dual(self.val, self.der)
        if self.val < 0:
            return Dual(-self.val, -self.der)
        if np.any(self.der != 0.0):
            warnings.warn("Derivative of abs(x) is non-unique at x=0; using 0.", RuntimeWarning)
        return Dual(0.0, np.zeros_like(self.der))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        n = self.der.size
        vals = [Dual.coerce(x, n) if isinstance(x, (Dual, int, float, np.number)) else x for x in inputs]
        if ufunc is np.add: return vals[0] + vals[1]
        if ufunc is np.subtract: return vals[0] - vals[1]
        if ufunc is np.multiply: return vals[0] * vals[1]
        if ufunc in (np.divide, np.true_divide): return vals[0] / vals[1]
        if ufunc is np.negative: return -vals[0]
        if ufunc in (np.absolute, np.fabs): return abs(vals[0])
        if ufunc is np.sqrt:
            x = vals[0]
            val = np.sqrt(x.val)
            if val == 0.0:
                if np.all(x.der == 0.0):
                    return Dual(0.0, np.zeros_like(x.der))
                warnings.warn("Derivative of sqrt(x) is singular/non-smooth at x=0; using 0.", RuntimeWarning)
                return Dual(0.0, np.zeros_like(x.der))
            return Dual(val, x.der / (2.0 * val))
        if ufunc is np.exp:
            x = vals[0]
            val = np.exp(x.val)
            return Dual(val, val * x.der)
        if ufunc is np.log:
            x = vals[0]
            return Dual(np.log(x.val), x.der / x.val)
        if ufunc is np.power:
            return vals[0] ** vals[1]
        return NotImplemented


def _vd(x: Any, npar: int) -> tuple[float, np.ndarray]:
    if isinstance(x, Dual):
        return x.val, np.asarray(x.der, dtype=float)
    return float(x), np.zeros(npar, dtype=float)


def _check_tangent(name: str, value: np.ndarray, tangent: np.ndarray, npar: int) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(value)
    tangent = np.asarray(tangent)
    if tangent.shape != (npar,) + value.shape:
        raise ValueError(f"{name} tangent has shape {tangent.shape}; expected {(npar,) + value.shape}")
    return value, tangent


def _eta_tangent(m1: float, m2: float, dm1: np.ndarray, dm2: np.ndarray) -> tuple[float, np.ndarray]:
    mt = m1 + m2
    dmt = dm1 + dm2
    eta = m1 * m2 / mt**2
    deta = (dm1 * m2 + m1 * dm2) / mt**2 - 2.0 * m1 * m2 * dmt / mt**3
    return eta, deta


def nr_delta_t_tangent(m1: float, m2: float, chi1: float, chi2: float,
                       dm1: np.ndarray, dm2: np.ndarray, dchi1: np.ndarray,
                       dchi2: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact tangent of the two v0.3.6 NR_deltaT fits used by SEOBNRv5EHM."""
    npar = len(dm1)
    M1, M2 = Dual(m1, dm1), Dual(m2, dm2)
    C1, C2 = Dual(chi1, dchi1), Dual(chi2, dchi2)
    nu = M1 * M2 / (M1 + M2) ** 2
    ap = M1 * C1 + M2 * C2
    am = M1 * C1 - M2 * C2

    spin_poly = (
        8.39238879807543 * am**2 * ap - 16.9056858928167 * am**2 * nu
        + 7.23410583477034 * am**2 + 6.38975598319936 * am * ap**2
        + 179.569824846781 * am * ap * nu - 40.6063653476775 * am * ap
        + 144.253395844761 * am * nu**2 - 90.1929138487509 * am * nu
        + 14.2203101910927 * am - 6.78913884987037 * ap**4
        + 5.39962303470497 * ap**3 - 132.224950777226 * ap**2 * nu
        + 49.8016443361381 * ap**2 + 384.201018794943 * ap * nu**2
        - 141.253181790353 * ap * nu + 17.5710132409988 * ap
    )
    spin = nu ** (-1.0 / 5.0) * spin_poly

    p0, p1, p2, p3, p4 = (1.00513217e01, -5.96231800e01, -1.05687385e03, -9.79317619e03, 5.55652392e04)
    nonspin = nu ** (-1.0 / 5.0 + p0 * nu) * (p1 + p2 * nu + p3 * nu**2 + p4 * nu**3)
    out = nonspin + spin
    val, der = _vd(out, npar)
    return val, der


def input_value_fits_tangent(m1: float, m2: float, chi1: float, chi2: float,
                             dm1: np.ndarray, dm2: np.ndarray, dchi1: np.ndarray,
                             dchi2: np.ndarray) -> tuple[dict[str, dict], dict[str, dict]]:
    """Differentiate the authoritative pure-Python InputValueFits by forward AD.

    This avoids duplicating the long fit formulae.  np.abs/sqrt in IV_fits.py are
    handled piecewise by ``Dual``; exact zeros are non-smooth and emit a warning.
    """
    from pyseobnr.eob.fits.IV_fits import InputValueFits

    npar = len(dm1)
    iv = InputValueFits(Dual(m1, dm1), Dual(m2, dm2), [0.0, 0.0, Dual(chi1, dchi1)], [0.0, 0.0, Dual(chi2, dchi2)])
    primal = InputValueFits(m1, m2, [0.0, 0.0, chi1], [0.0, 0.0, chi2])
    methods = {"amp": iv.habs, "damp": iv.hdot, "ddamp": iv.hdotdot, "omega": iv.omega, "domega": iv.omegadot}
    fits: dict[str, dict] = {}
    dfits: dict[str, dict] = {}
    for name, fn in methods.items():
        vals = fn()
        fits[name], dfits[name] = {}, {}
        for mode, value in vals.items():
            fits[name][mode], dfits[name][mode] = _vd(value, npar)
        fits[name] = getattr(primal, {"amp": "habs", "damp": "hdot", "ddamp": "hdotdot", "omega": "omega", "domega": "omegadot"}[name])()
    return fits, dfits


def _notaknot_system(x: np.ndarray, dx: np.ndarray, y: np.ndarray, dy: np.ndarray):
    n = len(x)
    if n < 4:
        raise NQCTangentError("Cubic not-a-knot interpolation needs at least 4 stencil points")
    npar = dx.shape[0]
    h = np.diff(x)
    dh = np.diff(dx, axis=1)
    if np.any(h <= 0):
        raise NQCTangentError("Spline time knots must be strictly increasing")

    A = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)
    dA = np.zeros((npar, n, n), dtype=float)
    db = np.zeros((npar, n), dtype=float)

    A[0, 0], A[0, 1], A[0, 2] = -h[1], h[0] + h[1], -h[0]
    dA[:, 0, 0], dA[:, 0, 1], dA[:, 0, 2] = -dh[:, 1], dh[:, 0] + dh[:, 1], -dh[:, 0]
    A[-1, -3], A[-1, -2], A[-1, -1] = -h[-1], h[-2] + h[-1], -h[-2]
    dA[:, -1, -3], dA[:, -1, -2], dA[:, -1, -1] = -dh[:, -1], dh[:, -2] + dh[:, -1], -dh[:, -2]

    for i in range(1, n - 1):
        hm, hp = h[i - 1], h[i]
        dhm, dhp = dh[:, i - 1], dh[:, i]
        A[i, i - 1], A[i, i], A[i, i + 1] = hm, 2.0 * (hm + hp), hp
        dA[:, i, i - 1], dA[:, i, i], dA[:, i, i + 1] = dhm, 2.0 * (dhm + dhp), dhp
        up = (y[i + 1] - y[i]) / hp
        um = (y[i] - y[i - 1]) / hm
        b[i] = 6.0 * (up - um)
        dup = (dy[:, i + 1] - dy[:, i]) / hp - (y[i + 1] - y[i]) * dhp / hp**2
        dum = (dy[:, i] - dy[:, i - 1]) / hm - (y[i] - y[i - 1]) * dhm / hm**2
        db[:, i] = 6.0 * (dup - dum)

    M = np.linalg.solve(A, b)
    dM = np.empty((npar, n), dtype=float)
    for p in range(npar):
        dM[p] = np.linalg.solve(A, db[p] - dA[p] @ M)
    return M, dM


class NotAKnotSplineTangent:
    """Cubic not-a-knot interpolant matching InterpolatedUnivariateSpline(k=3)."""

    def __init__(self, x: np.ndarray, dx: np.ndarray, y: np.ndarray, dy: np.ndarray):
        self.x = np.asarray(x, dtype=float)
        self.dx = np.asarray(dx, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.dy = np.asarray(dy, dtype=float)
        self.npar = self.dx.shape[0]
        self.M, self.dM = _notaknot_system(self.x, self.dx, self.y, self.dy)
        from scipy.interpolate import InterpolatedUnivariateSpline
        self.spline = InterpolatedUnivariateSpline(self.x, self.y)

    def derivatives(self, xstar: float, dxstar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i = int(np.searchsorted(self.x, xstar, side="right") - 1)
        i = min(max(i, 0), len(self.x) - 2)
        Xi = Dual(self.x[i], self.dx[:, i])
        Xj = Dual(self.x[i + 1], self.dx[:, i + 1])
        Yi = Dual(self.y[i], self.dy[:, i])
        Yj = Dual(self.y[i + 1], self.dy[:, i + 1])
        Mi = Dual(self.M[i], self.dM[:, i])
        Mj = Dual(self.M[i + 1], self.dM[:, i + 1])
        X = Dual(xstar, dxstar)
        h = Xj - Xi
        u = X - Xi
        bb = (Yj - Yi) / h - h * (2.0 * Mi + Mj) / 6.0
        cc = Mi / 2.0
        dd = (Mj - Mi) / (6.0 * h)
        vals_dual = [Yi + bb * u + cc * u**2 + dd * u**3,
                     bb + 2.0 * cc * u + 3.0 * dd * u**2,
                     2.0 * cc + 6.0 * dd * u,
                     6.0 * dd]
        if self.x[0] <= xstar <= self.x[-1]:
            vals = np.asarray(self.spline.derivatives(xstar), dtype=float)
        else:
            # Production (compute_hlms.py) evaluates intrp(t_a) and
            # intrp.derivative()(t_a) with the default ext=0, so it extrapolates
            # the end polynomial when t_attach leaves the 10-point window.
            # spalde refuses; match production. The dual part above already
            # uses the end interval's cubic, which is the same polynomial.
            vals = np.array([float(self.spline(xstar))] + [float(self.spline.derivative(n)(xstar)) for n in (1, 2, 3)])
        ders = np.stack([v.der for v in vals_dual], axis=1)
        return vals, ders


def _amp_phase_tangent(h: np.ndarray, dh: np.ndarray, window: slice | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Amplitude/phase and tangents over the whole array, like production.

    window: the samples actually used. Only those must have a nonzero
    amplitude; tangents outside it may be nonfinite and must not be used.
    """
    amp = np.abs(h)
    if np.any(amp[slice(None) if window is None else window] < 1e-14):
        raise NQCTangentError("Mode amplitude is too close to zero for a differentiable phase tangent")
    with np.errstate(divide="ignore", invalid="ignore"):
        damp = np.real(np.conj(h)[None, :] * dh) / amp[None, :]
        dphase = np.imag(dh / h[None, :])
    phase = np.unwrap(np.angle(h))
    return amp, damp, phase, dphase


def _nqc_basis(r: np.ndarray, pr: np.ndarray, omega: np.ndarray,
               dr: np.ndarray, dpr: np.ndarray, domega: np.ndarray):
    rO = r * omega
    drO = dr * omega[None, :] + r[None, :] * domega
    q1 = pr**2 / rO**2
    dq1 = 2.0 * pr[None, :] * dpr / rO[None, :]**2 - 2.0 * pr[None, :]**2 * drO / rO[None, :]**3
    q2 = q1 / r
    dq2 = dq1 / r[None, :] - q1[None, :] * dr / r[None, :]**2
    sr = np.sqrt(r)
    q3 = q2 / sr
    dq3 = dq2 / sr[None, :] - 0.5 * q2[None, :] * dr / r[None, :]**1.5
    p1 = pr / rO
    dp1 = dpr / rO[None, :] - pr[None, :] * drO / rO[None, :]**2
    p2 = p1 * pr**2
    dp2 = dp1 * pr[None, :]**2 + 2.0 * p1[None, :] * pr[None, :] * dpr
    return (q1, q2, q3, p1, p2), (dq1, dq2, dq3, dp1, dp2)


def _attachment_time(mode: tuple[int, int], t_peak: float, dt_peak: np.ndarray,
                     nr_delta_t: float, dnr_delta_t: np.ndarray, time: np.ndarray,
                     dtime: np.ndarray, nonsmooth: list[str]):
    ell, m = mode
    extra = -10.0 if mode == (5, 5) else 0.0
    nr_eff = nr_delta_t - extra
    tstar = t_peak - nr_eff
    dtstar = dt_peak - dnr_delta_t
    branch = "free"
    if tstar > time[-1]:
        tstar = time[-1]
        dtstar = dtime[:, -1].copy()
        branch = "upper_clip"
        if ell == 5 and m == 5:
            tstar -= 10.0
            branch += "+55_shift"
    if tstar < time[0]:
        tstar = time[0]
        dtstar = dtime[:, 0].copy()
        branch = "lower_clip"
    distances = np.abs(time - tstar)
    idx = int(np.argmin(distances))
    order = np.argsort(distances)
    if len(order) > 1:
        margin = distances[order[1]] - distances[order[0]]
        if margin < 1e-8 * max(1.0, abs(tstar)):
            nonsmooth.append(f"{mode}: nearest-stencil selection is near a tie")
    # A clipped endpoint moves with that endpoint. Its total derivative is
    # well-defined on the selected clip branch, despite lying on a knot.
    if branch == "free" and np.min(np.abs(time - tstar)) < 1e-12:
        nonsmooth.append(f"{mode}: attachment lies on a spline knot; second-derivative tangent is one-sided")
    left = max(0, idx - 5)
    right = min(idx + 5, len(time))
    if right - left < 4:
        raise NQCTangentError(f"{mode}: only {right-left} spline points available")
    return tstar, dtstar, idx, left, right, branch


def compute_nqc_coefficients_tangent(
    inspiral_modes: Mapping[tuple[int, int], np.ndarray],
    dinspiral_modes: Mapping[tuple[int, int], np.ndarray],
    time: np.ndarray,
    dtime: np.ndarray,
    r: np.ndarray,
    dr: np.ndarray,
    pr: np.ndarray,
    dpr: np.ndarray,
    omega_orb: np.ndarray,
    domega_orb: np.ndarray,
    t_peak: float,
    dt_peak: np.ndarray,
    nr_delta_t: float,
    dnr_delta_t: np.ndarray,
    m1: float,
    dm1: np.ndarray,
    m2: float,
    dm2: np.ndarray,
    chi1: float,
    dchi1: np.ndarray,
    chi2: float,
    dchi2: np.ndarray,
    dA_dict: Mapping[str, float] | None = None,
    dw_dict: Mapping[str, float] | None = None,
    attachment_response=None,
):
    """Return production-equivalent NQC coefficients and their parameter tangent.

    Tangent arrays use shape ``(n_parameter, n_time)``.  Node-value tangents are
    total derivatives of the stored samples.  Thus, if upstream supplies an
    Eulerian partial derivative, convert it first via
    ``dQ_node = partial_Q + Qdot * dtime``.
    attachment_response selects physical variational time jets in place of
    high-order derivatives of the sparse cubic interpolant.
    """
    time = np.asarray(time, dtype=float)
    dtime = np.asarray(dtime, dtype=float)
    if dtime.ndim != 2 or dtime.shape[1] != len(time):
        raise ValueError("dtime must have shape (n_parameter, len(time))")
    npar = dtime.shape[0]
    scalar_tangents = [dt_peak, dnr_delta_t, dm1, dm2, dchi1, dchi2]
    if any(np.asarray(x).shape != (npar,) for x in scalar_tangents):
        raise ValueError("All scalar tangents must have shape (n_parameter,)")
    r, dr = _check_tangent("r", r, dr, npar)
    pr, dpr = _check_tangent("pr", pr, dpr, npar)
    omega_orb, domega_orb = _check_tangent("omega_orb", omega_orb, domega_orb, npar)
    if not (len(r) == len(pr) == len(omega_orb) == len(time)):
        raise ValueError("time, r, pr and omega_orb must have the same length")

    dA_dict = {} if dA_dict is None else dict(dA_dict)
    dw_dict = {} if dw_dict is None else dict(dw_dict)
    fits, dfits = input_value_fits_tangent(m1, m2, chi1, chi2, np.asarray(dm1), np.asarray(dm2), np.asarray(dchi1), np.asarray(dchi2))
    eta, deta = _eta_tangent(m1, m2, np.asarray(dm1), np.asarray(dm2))
    basis, dbasis = _nqc_basis(r, pr, omega_orb, dr, dpr, domega_orb)
    q1, q2, q3, p1, p2 = basis
    dq1, dq2, dq3, dp1, dp2 = dbasis
    coeffs: dict[tuple[int, int], dict[str, float]] = {}
    dcoeffs: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    nonsmooth: list[str] = []
    diag = NQCDiagnostics({}, {}, {}, {}, nonsmooth)

    for mode, h in inspiral_modes.items():
        ell, m = mode
        if (m % 2 and abs(m1 - m2) < 1e-4 and abs(chi1) < 1e-4 and abs(chi2) < 1e-4) or (m % 2 and abs(m1 - m2) < 1e-4 and abs(chi1 - chi2) < 1e-4):
            nonsmooth.append(f"{mode}: production odd-m equal-mass skip branch active")
            continue
        if mode not in dinspiral_modes:
            raise KeyError(f"Missing mode tangent for {mode}")
        h = np.asarray(h, dtype=complex)
        dh = np.asarray(dinspiral_modes[mode], dtype=complex)
        if dh.shape != (npar, len(time)) or h.shape != time.shape:
            raise ValueError(f"Bad mode/tangent shape for {mode}")
        tstar, dtstar, idx, left, right, _ = _attachment_time(mode, t_peak, np.asarray(dt_peak), nr_delta_t, np.asarray(dnr_delta_t), time, dtime, nonsmooth)
        diag.attachment_time[mode] = tstar
        diag.stencil[mode] = (idx, left, right)
        sl = slice(left, right)
        # Production (EOB_fits.py) uses only time[left:right]; a zero elsewhere,
        # e.g. after t_attach, never enters the waveform.
        amp, damp_node, phase, dphase_node = _amp_phase_tangent(h, dh, window=sl)

        amp_scale = 1.0 + dA_dict.get(f"{ell},{m}", 0.0)
        omega_scale = 1.0 + dw_dict.get(f"{ell},{m}", 0.0)
        fit_amp = fits["amp"][mode] * amp_scale
        dfit_amp = dfits["amp"][mode] * amp_scale
        fit_damp = fits["damp"][mode]
        dfit_damp = dfits["damp"][mode]
        fit_ddamp = fits["ddamp"][mode]
        dfit_ddamp = dfits["ddamp"][mode]
        fit_omega = fits["omega"][mode] * omega_scale
        dfit_omega = dfits["omega"][mode] * omega_scale
        fit_domega = fits["domega"][mode]
        dfit_domega = dfits["domega"][mode]

        qLM = [q1 * amp, q2 * amp, q3 * amp]
        dqLM = [dq1 * amp[None, :] + q1[None, :] * damp_node,
                dq2 * amp[None, :] + q2[None, :] * damp_node,
                dq3 * amp[None, :] + q3[None, :] * damp_node]
        Q = np.empty((3, 3), dtype=float)
        Q_response = np.empty_like(Q)
        dQ = np.empty((npar, 3, 3), dtype=float)
        for j in range(3):
            sp = NotAKnotSplineTangent(time[sl], dtime[:, sl], qLM[j][sl], dqLM[j][:, sl])
            vv, ddv = sp.derivatives(tstar, dtstar)
            Q[:, j] = vv[:3]
            Q_response[:, j] = vv[:3]
            dQ[:, :, j] = ddv[:, :3]

        sp_amp = NotAKnotSplineTangent(time[sl], dtime[:, sl], amp[sl], damp_node[:, sl])
        ampv, dampv = sp_amp.derivatives(tstar, dtstar)
        target = np.array([eta * fit_amp, eta * fit_damp, eta * fit_ddamp])
        dtarget = np.stack([deta * fit_amp + eta * dfit_amp,
                            deta * fit_damp + eta * dfit_damp,
                            deta * fit_ddamp + eta * dfit_ddamp], axis=1)
        if attachment_response is not None:
            response = attachment_response[mode]
            Q_response, dQ, dampv = response["Q"], response["dQ"], response["damp"]
        rhs_a = target - ampv[:3]
        drhs_a = dtarget - dampv[:, :3]
        avec = np.linalg.solve(Q, rhs_a)
        response_avec = avec if attachment_response is None else np.linalg.solve(Q_response, target-response["amp"])
        davec = np.empty((npar, 3), dtype=float)
        for p in range(npar):
            davec[p] = np.linalg.solve(Q_response, drhs_a[p] - dQ[p] @ response_avec)
        diag.condition_Q[mode] = float(np.linalg.cond(Q))

        P = np.empty((2, 2), dtype=float)
        P_response = np.empty_like(P)
        dP = np.empty((npar, 2, 2), dtype=float)
        for j, (pj, dpj) in enumerate(((p1, dp1), (p2, dp2))):
            sp = NotAKnotSplineTangent(time[sl], dtime[:, sl], pj[sl], dpj[:, sl])
            vv, ddv = sp.derivatives(tstar, dtstar)
            P[:, j] = -vv[1:3]
            P_response[:, j] = -vv[1:3]
            dP[:, :, j] = -ddv[:, 1:3]

        sp_phase = NotAKnotSplineTangent(time[sl], dtime[:, sl], phase[sl], dphase_node[:, sl])
        phv, dphv = sp_phase.derivatives(tstar, dtstar)
        om, omdot = phv[1], phv[2]
        dom, domdot = dphv[:, 1].copy(), dphv[:, 2].copy()
        if attachment_response is not None:
            P_response, dP = response["P"], response["dP"]
            dom, domdot = response["dphase"][:, 1], response["dphase"][:, 2]
        # Exact production branch: preserve the sign relation of omega and omegaDot.
        product_positive = om * omdot > 0.0
        if abs(om) < 1e-13 or abs(omdot) < 1e-13:
            nonsmooth.append(f"{mode}: phase-frequency abs/sign branch near zero")
        som = 1.0 if om >= 0 else -1.0
        somdot = 1.0 if omdot >= 0 else -1.0
        om_abs, dom_abs = abs(om), som * dom
        if product_positive:
            omdot_signed, domdot_signed = abs(omdot), somdot * domdot
        else:
            omdot_signed, domdot_signed = -abs(omdot), -somdot * domdot

        sf = 1.0 if fit_omega >= 0 else -1.0
        sdf = 1.0 if fit_domega >= 0 else -1.0
        target_o = np.array([abs(fit_omega), abs(fit_domega)])
        dtarget_o = np.stack([sf * dfit_omega, sdf * dfit_domega], axis=1)
        rhs_b = target_o - np.array([om_abs, omdot_signed])
        drhs_b = dtarget_o - np.stack([dom_abs, domdot_signed], axis=1)
        bvec = np.linalg.solve(P, rhs_b)
        if attachment_response is None:
            response_bvec = bvec
        else:
            physical_omega, physical_omegadot = response["phase"][1:3]
            physical_frequency = np.array([abs(physical_omega), abs(physical_omegadot) if physical_omega*physical_omegadot > 0 else -abs(physical_omegadot)])
            response_bvec = np.linalg.solve(P_response, target_o-physical_frequency)
        dbvec = np.empty((npar, 2), dtype=float)
        for p in range(npar):
            dbvec[p] = np.linalg.solve(P_response, drhs_b[p] - dP[p] @ response_bvec)
        diag.condition_P[mode] = float(np.linalg.cond(P))

        coeffs[mode] = {"a1": avec[0], "a2": avec[1], "a3": avec[2], "a3S": 0.0, "a4": 0.0, "a5": 0.0,
                        "b1": bvec[0], "b2": bvec[1], "b3": 0.0, "b4": 0.0}
        z = np.zeros(npar, dtype=float)
        dcoeffs[mode] = {"a1": davec[:, 0], "a2": davec[:, 1], "a3": davec[:, 2], "a3S": z.copy(), "a4": z.copy(), "a5": z.copy(),
                         "b1": dbvec[:, 0], "b2": dbvec[:, 1], "b3": z.copy(), "b4": z.copy()}

    return coeffs, dcoeffs, diag


def apply_nqc_corrections_tangent(
    modes: Mapping[tuple[int, int], np.ndarray],
    dmodes: Mapping[tuple[int, int], np.ndarray],
    coeffs: Mapping[tuple[int, int], Mapping[str, float]],
    dcoeffs: Mapping[tuple[int, int], Mapping[str, np.ndarray]],
    r: np.ndarray,
    dr: np.ndarray,
    pr: np.ndarray,
    dpr: np.ndarray,
    omega_orb: np.ndarray,
    domega_orb: np.ndarray,
):
    """Apply the v0.3.6 NQC multiplier and differentiate the corrected modes."""
    r = np.asarray(r, dtype=float)
    dr = np.asarray(dr, dtype=float)
    npar = dr.shape[0]
    pr, dpr = _check_tangent("pr", pr, dpr, npar)
    omega_orb, domega_orb = _check_tangent("omega_orb", omega_orb, domega_orb, npar)
    basis, dbasis = _nqc_basis(r, pr, omega_orb, dr, dpr, domega_orb)
    q1, _, _, p1, p2 = basis
    dq1, _, _, dp1, dp2 = dbasis
    invr = 1.0 / r
    dinvr = -dr / r[None, :]**2
    invr32 = r ** (-1.5)
    dinvr32 = -1.5 * dr * r[None, :] ** (-2.5)

    out, dout, multipliers, dmultipliers = {}, {}, {}, {}
    from pyseobnr.eob.fits.EOB_fits import EOBNonQCCorrectionImpl
    production = EOBNonQCCorrectionImpl(r, None, pr, None, omega_orb)
    for mode, h in modes.items():
        h = np.asarray(h, dtype=complex)
        dh = np.asarray(dmodes[mode], dtype=complex)
        if mode not in coeffs:
            out[mode] = h.copy()
            dout[mode] = dh.copy()
            multipliers[mode] = np.ones_like(h)
            dmultipliers[mode] = np.zeros((npar, len(h)), dtype=complex)
            continue
        c, dc = coeffs[mode], dcoeffs[mode]
        # EHM explicitly zeros a3S,a4,a5,b3,b4, but keep the exact reduced form.
        Bmag = c["a1"] + c["a2"] * invr + c["a3"] * invr32
        dBmag = dc["a1"][:, None] + dc["a2"][:, None] * invr[None, :] + c["a2"] * dinvr + dc["a3"][:, None] * invr32[None, :] + c["a3"] * dinvr32
        mag = 1.0 + q1 * Bmag
        dmag = dq1 * Bmag[None, :] + q1[None, :] * dBmag
        phase = c["b1"] * p1 + c["b2"] * p2
        dphase = dc["b1"][:, None] * p1[None, :] + c["b1"] * dp1 + dc["b2"][:, None] * p2[None, :] + c["b2"] * dp2
        eiph = np.exp(1j * phase)
        mult = production.get_nqc_multiplier(c)
        dmult = eiph[None, :] * (dmag + 1j * mag[None, :] * dphase)
        out[mode] = h * mult
        dout[mode] = dh * mult[None, :] + h[None, :] * dmult
        multipliers[mode], dmultipliers[mode] = mult, dmult
    return out, dout, multipliers, dmultipliers


__all__ = [
    "PINNED_COMMIT", "PINNED_VERSION", "NQCTangentError", "NQCDiagnostics",
    "nr_delta_t_tangent", "input_value_fits_tangent", "NotAKnotSplineTangent",
    "compute_nqc_coefficients_tangent", "apply_nqc_corrections_tangent",
]
