"""Analytic/semi-analytic tangent of the pySEOBNR v0.3.6 merger-ringdown stage.

Pinned source: pyseobnr v0.3.6, commit
bbc6c0b6c1d0377cab3642e575246a51aa9bb36e.

This block starts from NQC-corrected inspiral/plunge modes and differentiates
SEOBNRv5EHM's interpolation + ``compute_IMR_modes`` merger-ringdown map.  The
only numerical derivative in the production tangent is the derivative of the
external ``qnm`` package's one-dimensional spin interpolant; all pySEOBNR
fits, moving-spline attachment values, constrained MR coefficients and mode
mixing are differentiated analytically.

Tangent convention
------------------
Array tangents have shape ``(n_parameter, n_sample)`` and are TOTAL
sensitivities of stored samples, including motion of their sample times.  A
caller holding Eulerian/fixed-time derivatives should first convert via
``D Q_j = partial_theta Q(t_j) + Qdot(t_j) D t_j``.

Discrete choices (nearest stencil, integer ringdown length, zero-mode branch,
Nyquist branch, peak index) are held fixed locally.  Diagnostics identify the
important branch choices; the metric should reject/one-side parameter points
where a perturbation changes one of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ast
from pathlib import Path
from typing import Any, Mapping
import warnings

import numpy as np

from .nqc_tangent import Dual, NotAKnotSplineTangent, input_value_fits_tangent

PINNED_COMMIT = "bbc6c0b6c1d0377cab3642e575246a51aa9bb36e"
PINNED_VERSION = "0.3.6"


class MRTangentError(RuntimeError):
    pass


@dataclass
class MRDiagnostics:
    final_mass: float = np.nan
    final_spin: float = np.nan
    ringdown_time: int = 0
    idx_attach: int = -1
    idx_attach_55: int = -1
    stencils: dict[tuple[int, int], tuple[int, int, int]] = field(default_factory=dict)
    mixed_zero_branch: list[tuple[int, int]] = field(default_factory=list)
    constrained_22_branch: bool = False
    nonsmooth: list[str] = field(default_factory=list)
    qnm_spin_derivative: str = "five-point derivative of external qnm spin interpolant"


def _val(x: Any) -> float:
    return x.val if isinstance(x, Dual) else float(x)


def _vd(x: Any, npar: int) -> tuple[float, np.ndarray]:
    if isinstance(x, Dual):
        return float(x.val), np.asarray(x.der, dtype=float)
    return float(x), np.zeros(npar, dtype=float)


def _check_scalar_tangent(name: str, d: np.ndarray, npar: int) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    if d.shape != (npar,):
        raise ValueError(f"{name} tangent has shape {d.shape}; expected {(npar,)}")
    return d


def _check_array_tangent(name: str, x: np.ndarray, dx: np.ndarray, npar: int, dtype=None):
    x = np.asarray(x, dtype=dtype)
    dx = np.asarray(dx, dtype=dtype)
    if dx.shape != (npar,) + x.shape:
        raise ValueError(f"{name} tangent has shape {dx.shape}; expected {(npar,) + x.shape}")
    return x, dx


def _eta_tangent(m1, m2, dm1, dm2):
    mt = m1 + m2
    dmt = dm1 + dm2
    eta = m1 * m2 / mt**2
    deta = (dm1 * m2 + m1 * dm2) / mt**2 - 2.0 * m1 * m2 * dmt / mt**3
    return eta, deta


def _load_functions(root: Path, relative: str, names: list[str], env: dict[str, Any]):
    tree = ast.parse((root / relative).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        missing = set(names) - {n.name for n in nodes}
        raise MRTangentError(f"Missing pinned source functions in {relative}: {sorted(missing)}")
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec"), env)
    return env


def _dual_isco_radius(a: Dual | float):
    """Kerr ISCO with an implicit derivative, regular at a=0."""
    av = _val(a)
    if abs(av) >= 1.0:
        raise MRTangentError("Final-spin ISCO derivative is singular/extremal")
    z1 = 1.0 + (1.0 - av * av) ** (1.0 / 3.0) * (
        (1.0 + av) ** (1.0 / 3.0) + (1.0 - av) ** (1.0 / 3.0)
    )
    z2 = np.sqrt(3.0 * av * av + z1 * z1)
    r = 3.0 + z2 - np.sign(av) * np.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
    if not isinstance(a, Dual):
        return r
    # Prograde/retrograde Kerr ISCO satisfies r^2-6r+8 a sqrt(r)-3a^2=0.
    den = 2.0 * r - 6.0 + 4.0 * av / np.sqrt(r)
    if abs(den) < 1e-12:
        raise MRTangentError("Tangential Kerr-ISCO implicit derivative")
    slope = -(8.0 * np.sqrt(r) - 6.0 * av) / den
    return Dual(r, slope * a.der)


def _uib_setup_dual(m1, m2, chi1, chi2):
    """Dual-compatible q>=1 branch of pySEOBNR's bbh_UIBfits_setup."""
    if _val(m1) < 0 or _val(m2) < 0 or _val(m1 + m2) <= 0:
        raise ValueError("Invalid masses")
    if abs(_val(chi1)) > 1 or abs(_val(chi2)) > 1:
        raise ValueError("Invalid aligned spin")
    m = m1 + m2
    msq = m * m
    m1sq, m2sq = m1 * m1, m2 * m2
    eta = m1 * m2 / msq
    eta2, eta3, eta4 = eta * eta, eta * eta * eta, eta * eta * eta * eta
    S1, S2 = chi1 * m1sq / msq, chi2 * m2sq / msq
    Stot = S1 + S2
    Shat = (chi1 * m1sq + chi2 * m2sq) / (m1sq + m2sq)
    Shat2, Shat3, Shat4 = Shat * Shat, Shat * Shat * Shat, Shat**4
    # SEOBNRv5EHM uses m1>=m2.  On that physical half-space
    # sqrt(1-4 eta)=(m1-m2)/(m1+m2), which gives the correct one-sided
    # equal-mass tangent without a sqrt(0) singularity.
    if _val(m1) >= _val(m2):
        chidiff = chi1 - chi2
        sqrt1m4eta = (m1 - m2) / m
    else:
        chidiff = chi2 - chi1
        sqrt1m4eta = (m2 - m1) / m
    chidiff2 = chidiff * chidiff
    return (
        m, eta, eta2, eta3, eta4, Stot, Shat, Shat2, Shat3, Shat4,
        chidiff, chidiff2, np.sqrt(2.0), np.sqrt(3.0), sqrt1m4eta,
    )


def _hbr_setup_dual(m1, m2, chi1, chi2):
    return m1, m2, chi1, chi2, m2 / m1


class FinalStateTangent:
    """Analytic tangent of the exact v0.3.6 aligned remnant mass/spin fits."""

    def __init__(self, source_root: str | Path):
        root = Path(source_root)
        env: dict[str, Any] = {
            "np": np,
            "bbh_UIBfits_setup": _uib_setup_dual,
            "_bbh_HBR2016_setup": _hbr_setup_dual,
            "calc_isco_radius": _dual_isco_radius,
        }
        _load_functions(root, "pyseobnr/eob/utils/nr_utils.py", [
            "bbh_final_mass_non_precessing_UIB2016",
            "_bbh_HBR2016_ell",
            "bbh_final_spin_non_precessing_HBR2016",
        ], env)
        self.env = env

    def evaluate(self, m1, m2, chi1, chi2, dm1, dm2, dchi1, dchi2):
        from pyseobnr.eob.utils.nr_utils import (
            bbh_final_mass_non_precessing_UIB2016,
            bbh_final_spin_non_precessing_HBR2016,
        )
        dm1 = np.asarray(dm1, float); npar = dm1.size
        dm2 = _check_scalar_tangent("dm2", dm2, npar)
        dchi1 = _check_scalar_tangent("dchi1", dchi1, npar)
        dchi2 = _check_scalar_tangent("dchi2", dchi2, npar)
        M1, M2 = Dual(m1, dm1), Dual(m2, dm2)
        C1, C2 = Dual(chi1, dchi1), Dual(chi2, dchi2)
        mf_d = self.env["bbh_final_mass_non_precessing_UIB2016"](M1, M2, C1, C2)
        af_d = self.env["bbh_final_spin_non_precessing_HBR2016"](M1, M2, C1, C2, version="M3J4")
        mf, dmf = _vd(mf_d, npar)
        af, daf = _vd(af_d, npar)
        # Use production primals and assert that our source-extracted algebra agrees.
        mf_prod = float(bbh_final_mass_non_precessing_UIB2016(m1, m2, chi1, chi2))
        af_prod = float(bbh_final_spin_non_precessing_HBR2016(m1, m2, chi1, chi2, version="M3J4"))
        if not np.allclose([mf, af], [mf_prod, af_prod], rtol=2e-12, atol=2e-12):
            raise MRTangentError(f"Final-state primal mismatch: AD={(mf,af)}, production={(mf_prod,af_prod)}")
        return mf_prod, dmf, af_prod, daf


def mr_fits_tangent(m1, m2, chi1, chi2, dm1, dm2, dchi1, dchi2):
    """Forward-AD tangent of the authoritative pure-Python MR coefficient fits."""
    from pyseobnr.eob.fits.MR_fits import MergerRingdownFits
    npar = len(dm1)
    obj = MergerRingdownFits(
        Dual(m1, dm1), Dual(m2, dm2),
        [0.0, 0.0, Dual(chi1, dchi1)], [0.0, 0.0, Dual(chi2, dchi2)],
    )
    fits, dfits = {}, {}
    for name in ("c1f", "c2f", "d1f", "d2f"):
        vals = getattr(obj, name)()
        fits[name], dfits[name] = {}, {}
        for mode, v in vals.items():
            fits[name][mode], dfits[name][mode] = _vd(v, npar)
    return fits, dfits


def _qnm_dimless(ell: int, m: int, af: float) -> complex:
    from pyseobnr.eob.fits.EOB_fits import compute_QNM
    return complex(compute_QNM(ell, m, 0, af, 1.0))


def _qnm_spin_slope(ell: int, m: int, af: float) -> complex:
    """Derivative of the external qnm package's 1-D spin interpolant.

    pySEOBNR exposes only value evaluation for this external interpolant.  We
    therefore use a fourth-order 5-point derivative of that single scalar fit.
    This is the sole numerical derivative in the Stage-9 production tangent.
    """
    h = 2.0e-5 * max(1.0, abs(af))
    # Stay on one side of the af=0 implementation branch and inside |a|<1.
    central_ok = abs(af) > 2.5 * h and abs(af) + 2.5 * h < 0.999
    if central_ok:
        return (
            -_qnm_dimless(ell, m, af + 2*h)
            + 8*_qnm_dimless(ell, m, af + h)
            - 8*_qnm_dimless(ell, m, af - h)
            + _qnm_dimless(ell, m, af - 2*h)
        ) / (12*h)
    if af >= 0:
        vals = [_qnm_dimless(ell, m, af + k*h) for k in range(5)]
        return (-25*vals[0] + 48*vals[1] - 36*vals[2] + 16*vals[3] - 3*vals[4]) / (12*h)
    vals = [_qnm_dimless(ell, m, af - k*h) for k in range(5)]
    return (25*vals[0] - 48*vals[1] + 36*vals[2] - 16*vals[3] + 3*vals[4]) / (12*h)


def qnm_tangent(ell, m, final_spin, dfinal_spin, final_mass, dfinal_mass, conjugate=False):
    base = _qnm_dimless(ell, m, final_spin)
    slope = _qnm_spin_slope(ell, m, final_spin)
    omega = base / final_mass
    domega = slope * np.asarray(dfinal_spin) / final_mass - base * np.asarray(dfinal_mass) / final_mass**2
    if conjugate:
        return np.conj(omega), np.conj(domega)
    return omega, domega


def _amp_phase_tangent(h: np.ndarray, dh: np.ndarray, window=None):
    """Whole-array amplitude/phase like production; only window must be nonzero."""
    h = np.asarray(h, complex); dh = np.asarray(dh, complex)
    amp = np.abs(h)
    if np.any(amp[slice(None) if window is None else window] < 1e-14):
        raise MRTangentError("Mode crosses zero on an interpolation stencil; phase tangent undefined")
    with np.errstate(divide="ignore", invalid="ignore"):
        damp = np.real(np.conj(h)[None, :] * dh) / amp[None, :]
        dphase = np.imag(dh / h[None, :])
    phase = np.unwrap(np.angle(h))
    return amp, damp, phase, dphase


def _nearest_stencil(time, tstar, half=5, nonsmooth=None):
    time = np.asarray(time)
    dist = np.abs(time - tstar)
    idx = int(np.argmin(dist))
    if nonsmooth is not None and len(time) > 1:
        order = np.argsort(dist)
        if dist[order[1]] - dist[order[0]] < 1e-9 * max(1.0, abs(tstar)):
            nonsmooth.append(f"nearest-grid selection near tie at t={tstar:.12g}")
    left, right = max(0, idx-half), min(idx+half, len(time))
    if right-left < 4:
        raise MRTangentError("Fewer than four points in MR attachment spline")
    return idx, left, right


def _attachment_values(time, dtime, h, dh, tstar, dtstar, stencil=None):
    """Return A, A-dot, phi, omega and total parameter tangents."""
    if stencil is None:
        idx, left, right = _nearest_stencil(time, tstar)
    else:
        idx, left, right = stencil
    sl = slice(left, right)
    # Production (compute_hlms.py) reads only [left:right] around t_attach.
    amp, damp_nodes, phase, dphase_nodes = _amp_phase_tangent(h, dh, window=sl)
    sa = NotAKnotSplineTangent(time[sl], dtime[:, sl], amp[sl], damp_nodes[:, sl])
    sp = NotAKnotSplineTangent(time[sl], dtime[:, sl], phase[sl], dphase_nodes[:, sl])
    av, dav = sa.derivatives(tstar, dtstar)
    pv, dpv = sp.derivatives(tstar, dtstar)
    return {
        "amp": av[0], "damp": av[1], "phi": pv[0], "omega": pv[1],
        "damp2": av[2], "omegadot": pv[2],
    }, {
        "amp": dav[:,0], "damp": dav[:,1], "phi": dpv[:,0], "omega": dpv[:,1],
        "damp2": dav[:,2], "omegadot": dpv[:,2],
    }, (idx,left,right)


def _complex_from_amp_phase(A, dA, phi, dphi):
    e = np.exp(1j*phi)
    z = A*e
    dz = e*(dA + 1j*A*dphi)
    return z, dz


def _complex_time_derivative(A, dA, Adot, dAdot, phi, dphi, omega, domega):
    e = np.exp(1j*phi)
    inner = Adot + 1j*A*omega
    zt = e*inner
    dzt = e*(dAdot + 1j*(dA*omega + A*domega) + 1j*inner*dphi)
    return zt, dzt


# Exact Berti2014 coefficients used by pySEOBNR v0.3.6.
_MU = {
    (2,2,2): ((-7.39789e-03,2.88933,-6.61369e-03,17.1287),(1.53046e-02,1.21928,-9.34293e-03,24.9915),1.0,1.0),
    (2,3,2): ((-1.03512e-01,1.22285,-5.74989e-02,8.70536),(-1.60040e-02,0.953385,1.00344e-02,14.7550),0.0,-1.0),
    (2,3,3): ((-2.51626e-02,2.43323,-1.30029e-02,10.9648),(-3.23812e-02,0.921248,1.88165e-02,10.6988),1.0,1.0),
    (3,3,3): ((-1.20858e-02,2.94266,-1.12402e-02,17.2866),(-1.72988e-02,0.851080,1.43925e-02,5.98677),1.0,1.0),
    (3,4,3): ((-1.32724e-01,1.24145,-7.34932e-02,8.51670),(-1.15656e-02,0.901101,7.32291e-03,11.7007),0.0,-1.0),
    (3,4,4): ((-3.42425e-02,2.59986,-2.12509e-02,12.5368),(-4.54823e-02,0.925823,2.84355e-02,11.4204),1.0,1.0),
}


def _mu_fit(v, coeff):
    p1,p2,p3,p4 = coeff
    a = abs(v)
    val = p1*a**p2 + p3*a**p4
    if a == 0:
        # all uses in EHM have non-zero remnant spin in the calibrated region;
        # expose the non-smooth/singular boundary rather than invent a slope.
        return val, np.nan
    slope = np.sign(v)*(p1*p2*a**(p2-1) + p3*p4*a**(p4-1))
    return val, slope


def mu_tangent(m, ell, lp, spin, dspin):
    from pyseobnr.auxiliary.mode_mixing.auxiliary_functions_modemixing import mu
    key=(m,ell,lp)
    if key not in _MU:
        raise NotImplementedError(f"Mixing coefficient {key} not implemented")
    cr,ci,base,sgn=_MU[key]
    rv,rs=_mu_fit(spin,cr); iv,is_=_mu_fit(spin,ci)
    ours = base + sgn*(rv + 1j*iv)
    prod = complex(mu(m,ell,lp,spin))
    if abs(ours-prod) > 2e-12*(1+abs(prod)):
        raise MRTangentError(f"mu primal mismatch for {key}: {ours} vs {prod}")
    slope = sgn*(rs + 1j*is_)
    return prod, slope*np.asarray(dspin)


def _abs_arg_complex(z: complex, dz: np.ndarray):
    a = abs(z)
    if a == 0:
        raise MRTangentError("Zero mode-mixing coefficient")
    da = np.real(np.conj(z) * dz) / a
    arg = np.angle(z)
    darg = np.imag(dz / z)
    return a, da, arg, darg


def _spheroidal_attachment(ell, m, spin, dspin, lm, dlm, mm, dmm):
    """Exact tangent of v0.3.6 h_ellm0/phi/hdot/omega helper algebra.

    This intentionally follows the source helper formulae rather than replacing
    them by an algebraically cleaner complex mixing solve: v0.3.6's rho_dot
    convention is part of the production map and must be differentiated as-is.
    """
    muc, dmuc = mu_tangent(m, ell, m, spin, dspin)
    mumm, dmumm = mu_tangent(m, m, m, spin, dspin)
    mus, dmus = mu_tangent(m, ell, ell, spin, dspin)
    ac, dac, argc, dargc = _abs_arg_complex(muc, dmuc)
    amm, damm, argmm, dargmm = _abs_arg_complex(mumm, dmumm)
    ass, dass, args, dargs = _abs_arg_complex(mus, dmus)

    hl, dhl = lm["amp"], dlm["amp"]
    hm, dhm = mm["amp"], dmm["amp"]
    hdl, dhdl = lm["damp"], dlm["damp"]
    hdm, dhdm = mm["damp"], dmm["damp"]
    oml, doml = lm["omega"], dlm["omega"]
    omm, domm = mm["omega"], dmm["omega"]
    phil, dphil = lm["phi"], dlm["phi"]
    phim, dphim = mm["phi"], dmm["phi"]

    rho = ac * hm / (hl * amm)
    drho = (
        dac * hm / (hl * amm)
        + ac * dhm / (hl * amm)
        - ac * hm * dhl / (hl**2 * amm)
        - ac * hm * damm / (hl * amm**2)
    )
    dphi = phim - phil - argc + argmm
    ddphi = dphim - dphil - dargc + dargmm
    sd, cd = np.sin(dphi), np.cos(dphi)
    dsd, dcd = cd * ddphi, -sd * ddphi
    X = 1.0 - rho * cd
    dX = -drho * cd - rho * dcd
    Y = rho * sd
    dY = drho * sd + rho * dsd
    F = np.sqrt(X*X + Y*Y)
    if F == 0:
        raise MRTangentError("Degenerate mixed-mode F=0")
    dF = (X*dX + Y*dY) / F
    alpha = np.arctan2(-Y, X)
    # atan2(y,x), with y=-Y
    dalpha = (X * (-dY) - (-Y) * dX) / (X*X + Y*Y)

    # Exact source Eq.77 implementation (note: no /|mu_mm| factor here).
    bracket = hdm/hl - hm*hdl/hl**2
    dbracket = (
        dhdm/hl - hdm*dhl/hl**2
        - dhm*hdl/hl**2 - hm*dhdl/hl**2
        + 2*hm*hdl*dhl/hl**3
    )
    rhodot = ac * bracket
    drhodot = dac * bracket + ac * dbracket
    dphidot = omm - oml
    ddphidot = domm - doml

    Nf = rho*rhodot + rho*sd*dphidot - rhodot*cd
    dNf = (
        drho*rhodot + rho*drhodot
        + drho*sd*dphidot + rho*dsd*dphidot + rho*sd*ddphidot
        - drhodot*cd - rhodot*dcd
    )
    Fdot = Nf / F
    dFdot = dNf/F - Nf*dF/F**2

    Na = rho**2*dphidot - rho*cd*dphidot - rhodot*sd
    dNa = (
        2*rho*drho*dphidot + rho**2*ddphidot
        - drho*cd*dphidot - rho*dcd*dphidot - rho*cd*ddphidot
        - drhodot*sd - rhodot*dsd
    )
    alphadot = Na / F**2
    dalphadot = dNa/F**2 - 2*Na*dF/F**3

    A = hl * F / ass
    dA = dhl*F/ass + hl*dF/ass - hl*F*dass/ass**2
    phi = phil + args + alpha
    dphi_out = dphil + dargs + dalpha
    Adot = (hdl*F + hl*Fdot) / ass
    dAdot = (
        (dhdl*F + hdl*dF + dhl*Fdot + hl*dFdot)/ass
        - (hdl*F + hl*Fdot)*dass/ass**2
    )
    omega = oml + alphadot
    domega = doml + dalphadot
    return {"amp":A,"damp":Adot,"phi":phi,"omega":omega}, {"amp":dA,"damp":dAdot,"phi":dphi_out,"omega":domega}

def _mr_mode_derivative(
    t, dtan, m1,m2,dm1,dm2, attach, dattach, ell,m, fits,dfits,
    final_mass,dfinal_mass,final_spin,dfinal_spin, phi_match,dphi_match,
    f_nyquist,lmax_nyquist,qnm_rotation=0.0,dqnm_rotation=None,domega=0.0,dtau=0.0,
    diagnostics: MRDiagnostics|None=None,
):
    """Analytic tangent of compute_MR_mode_free on a fixed branch."""
    npar=len(dm1)
    if dqnm_rotation is None: dqnm_rotation=np.zeros(npar)
    eta,deta=_eta_tangent(m1,m2,dm1,dm2)
    qnm,dqnm=qnm_tangent(ell,m,final_spin,dfinal_spin,final_mass,dfinal_mass,conjugate=True)
    omegalm0=np.real(qnm)*(1+domega)
    domegalm0=np.real(dqnm)*(1+domega)
    # Keep the source algebra explicit: tau=(1+dtau)/Im(qnm), so Im(new qnm)=1/tau.
    im=np.imag(qnm); dim=np.imag(dqnm)
    tau=(1.0+dtau)/im
    dtau_par=-(1.0+dtau)*dim/im**2
    omega_mod=omegalm0+1j/tau
    domega_mod=domegalm0+1j*(-dtau_par/tau**2)
    omega_p=omega_mod-m*qnm_rotation
    domega_p=domega_mod-m*np.asarray(dqnm_rotation)
    if np.real(omega_p)>2*np.pi*f_nyquist and lmax_nyquist>=ell:
        raise ValueError(f"Ringdown frequency of ({ell},{m}) exceeds Nyquist")
    sigmaR=-np.imag(omega_p); dsigmaR=-np.imag(domega_p)
    sigmaI=-np.real(omega_p); dsigmaI=-np.real(domega_p)
    c1f,dc1f=fits["c1f"][(ell,m)],dfits["c1f"][(ell,m)]
    c2f,dc2f=fits["c2f"][(ell,m)],dfits["c2f"][(ell,m)]
    branch=False
    rhs22=2*c1f*np.tanh(c2f)
    if ell==2 and m==2 and sigmaR>rhs22:
        branch=True
        th=np.tanh(c2f); dth=(1-th**2)*dc2f
        old=c1f
        c1f=sigmaR/(2*th)
        dc1f=dsigmaR/(2*th)-sigmaR*dth/(2*th**2)
        if diagnostics is not None: diagnostics.constrained_22_branch=True
    d1f,dd1f=fits["d1f"][(ell,m)],dfits["d1f"][(ell,m)]
    d2f,dd2f=fits["d2f"][(ell,m)],dfits["d2f"][(ell,m)]
    A0,dA0=attach["amp"],dattach["amp"]
    Ad0,dAd0=attach["damp"],dattach["damp"]
    om0,dom0=attach["omega"],dattach["omega"]
    B=Ad0-sigmaR*A0
    dB=dAd0-dsigmaR*A0-sigmaR*dA0
    ch=np.cosh(c2f); sh=np.sinh(c2f)
    dch=sh*dc2f; dsh=ch*dc2f
    den=c1f*eta; dden=dc1f*eta+c1f*deta
    c1c=B*ch**2/den
    dc1c=(dB*ch**2+B*2*ch*dch)/den-B*ch**2*dden/den**2
    c2c=A0/eta-B*ch*sh/den
    dc2c=dA0/eta-A0*deta/eta**2-(dB*ch*sh+B*(dch*sh+ch*dsh))/den+B*ch*sh*dden/den**2
    num=(om0-sigmaI)*(1+d2f); dnum=(dom0-dsigmaI)*(1+d2f)+(om0-sigmaI)*dd2f
    denp=d1f*d2f; ddenp=dd1f*d2f+d1f*dd2f
    d1c=num/denp; dd1c=dnum/denp-num*ddenp/denp**2
    x=c1f*t+c2f
    dx=dc1f[:,None]*t[None,:]+c1f*dtan+dc2f[:,None]
    thx=np.tanh(x); dthx=(1-thx**2)[None,:]*dx
    Alm=c1c*thx+c2c
    dAlm=dc1c[:,None]*thx[None,:]+c1c*dthx+dc2c[:,None]
    E=np.exp(-d1f*t)
    dE=E[None,:]*(-dd1f[:,None]*t[None,:]-d1f*dtan)
    R=(1+d2f*E)/(1+d2f)
    dR=((dd2f[:,None]*E[None,:]+d2f*dE)*(1+d2f)-(1+d2f*E)[None,:]*dd2f[:,None])/(1+d2f)**2
    logR=np.log(R); dlogR=dR/R[None,:]
    ph=phi_match-d1c*logR
    dph=dphi_match[:,None]-dd1c[:,None]*logR[None,:]-d1c*dlogR
    test=-np.real(omega_p)+1j*np.imag(omega_p)
    dtest=-np.real(domega_p)+1j*np.imag(domega_p)
    e1=np.exp(1j*ph); de1=1j*e1[None,:]*dph
    e2=np.exp(1j*test*t)
    de2=e2[None,:]*(1j*(dtest[:,None]*t[None,:]+test*dtan))
    h=eta*Alm*e1*e2
    dh=(deta[:,None]*Alm[None,:]+eta*dAlm)*e1[None,:]*e2[None,:]+eta*Alm[None,:]*de1*e2[None,:]+eta*Alm[None,:]*e1[None,:]*de2
    return h,dh


def concatenate_modes_tangent(modes1, dmodes1, modes2, dmodes2):
    out,dout={},{}
    for k in modes1:
        out[k]=np.concatenate((modes1[k],modes2[k]))
        dout[k]=np.concatenate((dmodes1[k],dmodes2[k]),axis=1)
    return out,dout


def interpolate_modes_fast_tangent(t_old,dtime_old,t_new,dtime_new,modes,dmodes,phi_orb,dphi_orb,m_max=5):
    """Tangent of v0.3.6 interpolate_modes_fast (GSL natural cubic carrier interpolation)."""
    from pyseobnr.eob.waveform.compute_hlms import interpolate_modes_fast
    from .qc_alignment_tangent import MovingSpline
    t_old=np.asarray(t_old,float); t_new=np.asarray(t_new,float)
    dtime_old=np.asarray(dtime_old,float); dtime_new=np.asarray(dtime_new,float)
    npar=dtime_old.shape[0]
    if dtime_old.shape!=(npar,len(t_old)) or dtime_new.shape!=(npar,len(t_new)):
        raise ValueError("Bad moving-time tangent shapes")
    phi_orb,dphi_orb=_check_array_tangent("phi_orb",phi_orb,dphi_orb,npar,float)
    prod=interpolate_modes_fast(t_old,t_new,modes,phi_orb,m_max=m_max)
    sp_phi=MovingSpline(t_old,phi_orb,dtime_old.T,dphi_orb.T,bc="natural")
    phi_i,dphi_i=sp_phi.evaluate(t_new,dtime_new.T)
    phi_i=phi_i[:,0]; dphi_i=dphi_i[:,0,:].T
    dout={}
    for mode,h in modes.items():
        m=mode[1]; h=np.asarray(h,complex); dh=np.asarray(dmodes[mode],complex)
        rot=np.exp(1j*m*phi_orb)
        carrier=h*rot
        dcarrier=dh*rot[None,:]+h[None,:]*rot[None,:]*(1j*m*dphi_orb)
        sr=MovingSpline(t_old,carrier.real,dtime_old.T,dcarrier.real.T,bc="natural")
        si=MovingSpline(t_old,carrier.imag,dtime_old.T,dcarrier.imag.T,bc="natural")
        vr,dvr=sr.evaluate(t_new,dtime_new.T); vi,dvi=si.evaluate(t_new,dtime_new.T)
        g=vr[:,0]+1j*vi[:,0]; dg=(dvr[:,0,:]+1j*dvi[:,0,:]).T
        un=np.exp(-1j*m*phi_i)
        dout[mode]=dg*un[None,:]+g[None,:]*un[None,:]*(-1j*m*dphi_i)
    return prod,dout


def compute_imr_modes_tangent(
    source_root,
    t, dtime, hlms, dhlms,
    t_for_compute, dtime_for_compute, hlms_for_compute, dhlms_for_compute,
    m1,dm1,m2,dm2,chi1,dchi1,chi2,dchi2,t_attach,dt_attach,
    f_nyquist,lmax_nyquist,mixed_modes=None,final_state=None,dfinal_state=None,
    qnm_rotation=0.0,dqnm_rotation=None,align=False,dw_dict=None,domega_dict=None,dtau_dict=None,
    attachment_responses=None,
):
    """Production-equivalent ``compute_IMR_modes`` primal plus analytic JVP.

    The primal is delegated to pySEOBNR itself.  This function differentiates
    the exact local branch selected by that primal.  This keeps the tangent
    implementation focused on sensitivities rather than duplicating waveform
    values.
    """
    from pyseobnr.eob.waveform.compute_hlms import compute_IMR_modes, compute_mixed_mode
    t=np.asarray(t,float); dtime=np.asarray(dtime,float); npar=dtime.shape[0]
    if dtime.shape!=(npar,len(t)): raise ValueError("dtime shape")
    t_for_compute=np.asarray(t_for_compute,float); dtime_for_compute=np.asarray(dtime_for_compute,float)
    if dtime_for_compute.shape!=(npar,len(t_for_compute)): raise ValueError("dtime_for_compute shape")
    dm1=_check_scalar_tangent("dm1",dm1,npar); dm2=_check_scalar_tangent("dm2",dm2,npar)
    dchi1=_check_scalar_tangent("dchi1",dchi1,npar); dchi2=_check_scalar_tangent("dchi2",dchi2,npar)
    dt_attach=_check_scalar_tangent("dt_attach",dt_attach,npar)
    if dqnm_rotation is None: dqnm_rotation=np.zeros(npar)
    if mixed_modes is None: mixed_modes=[(3,2),(4,3)]
    default={f"{l},{m}":0.0 for l,m in hlms_for_compute}
    dw_dict=default|({} if dw_dict is None else dict(dw_dict))
    domega_dict=default|({} if domega_dict is None else dict(domega_dict))
    dtau_dict=default|({} if dtau_dict is None else dict(dtau_dict))
    diag=MRDiagnostics()

    t_prod,h_prod=compute_IMR_modes(
        t,hlms,t_for_compute,hlms_for_compute,m1,m2,chi1,chi2,t_attach,
        f_nyquist,lmax_nyquist,mixed_modes=mixed_modes,final_state=final_state,
        qnm_rotation=qnm_rotation,align=align,dw_dict=dw_dict,domega_dict=domega_dict,dtau_dict=dtau_dict,
    )

    # Fixed local discrete grid choices.
    idx=int(np.argmin(np.abs(t-t_attach)))
    if t[idx]>t_attach: idx-=1
    idx55=int(np.argmin(np.abs(t-(t_attach-10))))
    if t[idx55]>t_attach-10: idx55-=1
    diag.idx_attach,diag.idx_attach_55=idx,idx55
    dt=t[1]-t[0]; ddt=dtime[:,1]-dtime[:,0]
    tmatch=t[idx]; dtmatch=dtime[:,idx]
    tmatch55=t[idx55]; dtmatch55=dtime[:,idx55]

    if final_state is None:
        fs=FinalStateTangent(source_root)
        fm,dfm,fsn,dfsn=fs.evaluate(m1,m2,chi1,chi2,dm1,dm2,dchi1,dchi2)
    else:
        fm,fsn=map(float,final_state)
        if dfinal_state is None: dfm=np.zeros(npar); dfsn=np.zeros(npar)
        else: dfm=np.asarray(dfinal_state[0],float); dfsn=np.asarray(dfinal_state[1],float)
    diag.final_mass,diag.final_spin=fm,fsn

    q22,dq22=qnm_tangent(2,2,fsn,dfsn,fm,dfm,conjugate=True)
    damping=1/np.imag(q22)*(1+dtau_dict.get("2,2",0.0))
    ring_time=int(30*damping); diag.ringdown_time=ring_time
    frac=30*damping
    if abs(frac-round(frac))<2e-4:
        diag.nonsmooth.append("ringdown_time integer truncation is near a boundary")
    base=np.arange(0,ring_time,dt)
    k=np.arange(len(base),dtype=float)
    tr=base+(tmatch+dt-t_attach)
    dtr=k[None,:]*ddt[:,None]+dtmatch[:,None]+ddt[:,None]-dt_attach[:,None]
    base55=np.arange(0,ring_time,dt); k55=np.arange(len(base55),dtype=float)
    tr55=base55+(tmatch55+dt-(t_attach-10))
    dtr55=k55[None,:]*ddt[:,None]+dtmatch55[:,None]+ddt[:,None]-dt_attach[:,None]

    fits,dfits=mr_fits_tangent(m1,m2,chi1,chi2,dm1,dm2,dchi1,dchi2)
    iv,div=input_value_fits_tangent(m1,m2,chi1,chi2,dm1,dm2,dchi1,dchi2)
    idx_interp22=int(np.argmin(np.abs(t_for_compute-t_attach)))

    dhout={k:np.zeros((npar,len(v)),complex) for k,v in h_prod.items()}
    # First all unmixed ringdowns, exactly as production does before overwriting mixed modes.
    ring_derivs={}
    for mode,hfine in hlms_for_compute.items():
        ell,m=mode
        if mode==(5,5):
            ta=t_attach-10; dta=dt_attach; iend=idx55; trm,dtrm=tr55,dtr55
            ii=int(np.argmin(np.abs(t_for_compute-ta)))
        else:
            ta=t_attach; dta=dt_attach; iend=idx; trm,dtrm=tr,dtr
            ii=idx_interp22
        left,right=max(0,ii-5),min(ii+5,len(t_for_compute)); st=(ii,left,right); diag.stencils[mode]=st
        vals,dvals,_=_attachment_values(t_for_compute,dtime_for_compute,np.asarray(hfine),np.asarray(dhlms_for_compute[mode]),ta,dta,st)
        if attachment_responses is not None:
            dvals = attachment_responses[mode]
        if m%2==1:
            vals["omega"]=iv["omega"][mode]*(1+dw_dict.get(f"{ell},{m}",0.0))
            dvals["omega"]=div["omega"][mode]*(1+dw_dict.get(f"{ell},{m}",0.0))
        attach={"amp":vals["amp"],"damp":vals["damp"],"omega":vals["omega"]}
        datt={"amp":dvals["amp"],"damp":dvals["damp"],"omega":dvals["omega"]}
        _,dring=_mr_mode_derivative(trm,dtrm,m1,m2,dm1,dm2,attach,datt,ell,m,fits,dfits,fm,dfm,fsn,dfsn,vals["phi"],dvals["phi"],f_nyquist,lmax_nyquist,qnm_rotation,dqnm_rotation,domega_dict.get(f"{ell},{m}",0.0),dtau_dict.get(f"{ell},{m}",0.0),diag)
        ring_derivs[mode]=dring
        dhout[mode][:,:iend+1]=np.asarray(dhlms[mode])[:,:iend+1]
        start=iend+1; dhout[mode][:,start:start+dring.shape[1]]=dring

    # Mixed modes overwrite the corresponding unmixed ringdown.
    for ell,m in mixed_modes:
        mode=(ell,m); lm=np.asarray(hlms_for_compute[mode]); dlm=np.asarray(dhlms_for_compute[mode])
        if np.max(np.abs(lm))<1e-8:
            diag.mixed_zero_branch.append(mode)
            dring=np.zeros((npar,len(tr)),complex)
        else:
            mmode=(m,m); mm=np.asarray(hlms_for_compute[mmode]); dmm=np.asarray(dhlms_for_compute[mmode])
            ii=int(np.argmin(np.abs(t_for_compute-t_attach))); left,right=max(0,ii-5),min(ii+5,len(t_for_compute)); st=(ii,left,right); diag.stencils[mode]=st
            vl,dvl,_=_attachment_values(t_for_compute,dtime_for_compute,lm,dlm,t_attach,dt_attach,st)
            vm,dvm,_=_attachment_values(t_for_compute,dtime_for_compute,mm,dmm,t_attach,dt_attach,st)
            if attachment_responses is not None:
                dvl, dvm = attachment_responses[mode], attachment_responses[mmode]
            if m%2==1:
                vl["omega"]=iv["omega"][mode]*(1+dw_dict.get(f"{ell},{m}",0.0)); dvl["omega"]=div["omega"][mode]*(1+dw_dict.get(f"{ell},{m}",0.0))
                vm["omega"]=iv["omega"][mmode]*(1+dw_dict.get(f"{m},{m}",0.0)); dvm["omega"]=div["omega"][mmode]*(1+dw_dict.get(f"{m},{m}",0.0))
            attmm={"amp":vm["amp"],"damp":vm["damp"],"omega":vm["omega"]}; dattmm={"amp":dvm["amp"],"damp":dvm["damp"],"omega":dvm["omega"]}
            hmm,dhmm=_mr_mode_derivative(tr,dtr,m1,m2,dm1,dm2,attmm,dattmm,m,m,fits,dfits,fm,dfm,fsn,dfsn,vm["phi"],dvm["phi"],f_nyquist,lmax_nyquist,qnm_rotation,dqnm_rotation,domega_dict.get(f"{m},{m}",0.0),dtau_dict.get(f"{m},{m}",0.0),diag)
            mu_mm,dmu_mm=mu_tangent(m,m,m,fsn,dfsn); mu_mm,dmu_mm=np.conj(mu_mm),np.conj(dmu_mm)
            sphmm=hmm/mu_mm; dsphmm=dhmm/mu_mm-hmm[None,:]*dmu_mm[:,None]/mu_mm**2
            atts,d_atts=_spheroidal_attachment(ell,m,fsn,dfsn,vl,dvl,vm,dvm)
            atts0={"amp":atts["amp"],"damp":atts["damp"],"omega":atts["omega"]}; datts0={"amp":d_atts["amp"],"damp":d_atts["damp"],"omega":d_atts["omega"]}
            hsph,dhsph=_mr_mode_derivative(tr,dtr,m1,m2,dm1,dm2,atts0,datts0,ell,m,fits,dfits,fm,dfm,fsn,dfsn,atts["phi"],d_atts["phi"],f_nyquist,lmax_nyquist,qnm_rotation,dqnm_rotation,domega_dict.get(f"{ell},{m}",0.0),dtau_dict.get(f"{ell},{m}",0.0),diag)
            muc,dmuc=mu_tangent(m,ell,m,fsn,dfsn); muc,dmuc=np.conj(muc),np.conj(dmuc)
            mus,dmus=mu_tangent(m,ell,ell,fsn,dfsn); mus,dmus=np.conj(mus),np.conj(dmus)
            dring=sphmm*muc+hsph*mus
            ddring=dsphmm*muc+ sphmm[None,:]*dmuc[:,None] + dhsph*mus + hsph[None,:]*dmus[:,None]
            dring=ddring
        dhout[mode][:,:idx+1]=np.asarray(dhlms[mode])[:,:idx+1]
        start=idx+1; dhout[mode][:,start:start+dring.shape[1]]=dring

    # Output time grid: compute_IMR_modes uses np.arange(N)*dt and EHM calls align=False.
    kfull=np.arange(len(t_prod),dtype=float)
    dt_prod=kfull[None,:]*ddt[:,None]
    if align:
        peak=int(np.argmax(np.abs(h_prod[(2,2)])))
        dt_prod-=dt_prod[:,peak][:,None]
    return t_prod,dt_prod,h_prod,dhout,diag


__all__=[
    "PINNED_COMMIT","PINNED_VERSION","MRTangentError","MRDiagnostics",
    "FinalStateTangent","mr_fits_tangent","qnm_tangent","mu_tangent",
    "concatenate_modes_tangent","interpolate_modes_fast_tangent","compute_imr_modes_tangent",
]
