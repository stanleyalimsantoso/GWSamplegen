"""Complete complex eccentric inspiral modes, including special calibration.

The orbital input is the production ten-column dynamics. Tangents are total
derivatives at those moving nodes, in (ln_M,ln_q,spin1z,spin2z,e) order.
The complex tail uses d log Gamma(z) = digamma(z) dz, preserving its phase.
"""
import math
from pathlib import Path

import numpy as np
from scipy.special import digamma, loggamma

from .adaptive_tangent import NonsmoothBranchError
from .flux_tangent import Jet, ModeFluxTangent, PN_LIMIT, WAVEFORM_PATH, YLMS, _cython_namespace, _empty_coefficients, _exp, _fabs, _log, _prefix_abs, _rholm, _sqrt, _translate_cython_lines
from .nqc_tangent import Dual
from .qc_alignment_tangent import MovingSpline


def _loggamma(value):
    return Jet(loggamma(value.value), digamma(value.value) * value.derivative)


def _absolute(value):
    magnitude = abs(value.value)
    if magnitude == 0:
        raise NonsmoothBranchError("Complex-mode calibration has a zero absolute value")
    return Jet(magnitude, np.real(value.value.conjugate() * value.derivative) / magnitude)


def _compile_delta(root):
    source = (Path(root) / WAVEFORM_PATH).read_text().splitlines()
    start = next(i for i, line in enumerate(source) if line.startswith("cdef public void compute_delta_coeffs("))
    start = next(i for i in range(start, len(source)) if source[i] == "):") + 1
    end = next(i for i in range(start, len(source)) if source[i].startswith("@cython."))
    body = _translate_cython_lines(["    " + line for line in source[start:end]])
    code = "def coefficients(nu,dm,a,chiS,chiA,delta_coeffs,delta_coeffs_vh):\n" + "\n".join("    " + line for line in body)
    namespace = _cython_namespace()
    exec(compile(code, "<pinned_compute_delta_coeffs>", "exec"), namespace)
    return namespace["coefficients"]


class InspiralModeSensitivity:
    """Forward AD of compute_hlms_ecc and compute_special_coeffs_ecc.

    Calibration is stored as prefix*delta_rho, which has a regular equal-mass
    limit. This avoids differentiating an artificial 1/(m1-m2) coefficient.
    """

    def __init__(self, source_root):
        self.base = ModeFluxTangent(source_root)
        self.delta = _compile_delta(source_root)

    def _parameters(self, theta):
        kappa, chi1, chi2 = [Jet(theta[i], np.eye(5)[i]) for i in range(1, 4)]
        _, _, nu, dm, chiS, chiA, a = self.base._physical(kappa, chi1, chi2)
        self.physical = nu, dm, chiS, chiA, a
        self.rho = self.base._normal_coeffs(nu, dm, a, chiS, chiA)
        self.extra = self.base._extra_coeffs(nu)
        self.phases = _empty_coefficients()[:2]
        self.delta(nu, dm, a, chiS, chiA, *self.phases)
        self.calibration = {}

    @staticmethod
    def _prefix_phase(ell, emm):
        epsilon = (ell + emm) % 2
        return (1j**ell) * (-1j if epsilon else 1) * (-1 if emm % 2 else 1)

    def _prefix_residual(self, v, vh, ell, emm):
        nu, dm, chiS, chiA, a = self.physical
        if abs(dm.value) < 1e-15 and emm % 2:
            product = self.base._equal_odd_prefix_rholm(v, vh, nu, chiS, chiA, a, ell, emm, 5, 1)
        else:
            product = _prefix_abs(nu, dm, ell, emm) * _rholm(v, vh, nu, ell, emm, *self.rho, *self.extra)
        return self._prefix_phase(ell, emm) * product

    def _mode(self, row, ell, emm, eccentric=True, corrections=None):
        nu = self.physical[0]
        phi, pphi, e, zeta, x, H = row[1], row[3], row[4], row[5], row[6], nu * row[7]
        v, vh = _sqrt(x), H**(1 / 3) * _sqrt(x)
        k, khat = emm * v**3, emm * vh**3
        epsilon = (ell + emm) % 2
        # Y_l^{-m}(pi/2,0) alternates in l-m; only the allowed parity is used.
        harmonic = (-1)**((ell - epsilon - emm) // 2) * YLMS[emm, ell - epsilon]
        newton = harmonic * v**(ell + epsilon) * _exp(-1j * emm * phi)
        source = (H * H - 1) / (2 * nu) + 1 if epsilon == 0 else v * pphi
        phase = sum(self.phases[0][ell, emm, j] * v**j + self.phases[1][ell, emm, j] * vh**j for j in range(PN_LIMIT))
        tail = _exp(np.pi * khat + 2j * khat * _log(4 * k / np.sqrt(np.e)) + _loggamma(ell + 1 - 2j * khat)) / math.factorial(ell)
        common = newton * source * tail * _exp(1j * phase)
        residual = self._prefix_residual(v, vh, ell, emm)
        if (ell, emm) in self.calibration:
            correction, v_attach = self.calibration[ell, emm]
            residual += correction * (v / v_attach)**7
        if eccentric:
            if corrections is None:
                corrections = self.base.ecc_modes.evaluate_jets(e, x, zeta, nu)
            factor = corrections[ell, emm]
        else:
            factor = 1
        return common * residual * factor, common, residual

    def _calibrate(self, theta, dynamics, tangent, t_attach, dt_attach):
        from pyseobnr.eob.fits.IV_fits import InputValueFits
        nu, dm, chiS, chiA, a = self.physical
        if abs(nu.value - 0.25) < 1e-14 and abs(chiA.value) < 1e-14:
            return dict(skipped_equal_mass_equal_spin=True)
        spline = MovingSpline(dynamics[:, 0], dynamics[:, 1:], tangent[:, 0], tangent[:, 1:])
        values, derivatives = spline.evaluate([t_attach], np.asarray(dt_attach)[None, :])
        row = [Jet(v, d) for v, d in zip(values[0], derivatives[0])]
        q = np.exp(theta[1])
        m1, m2 = q / (1 + q), 1 / (1 + q)
        dm1, dm2 = np.eye(5)[1] * m1 * m2, -np.eye(5)[1] * m1 * m2
        fits = InputValueFits(Dual(m1, dm1), Dual(m2, dm2), [0, 0, Dual(theta[2], np.eye(5)[2])], [0, 0, Dual(theta[3], np.eye(5)[3])]).hsign()
        amplitudes = {mode: Jet(value.val, value.der) if isinstance(value, Dual) else Jet.constant(value, 5) for mode, value in fits.items()}
        thresholds = {(2, 1): Jet.constant(300, 5), (4, 3): 200 * nu * (1 - 0.8 * chiA)}
        records = {}
        for mode, threshold in thresholds.items():
            ell, emm = mode
            _, common, product = self._mode(row, ell, emm, eccentric=False)
            amp, amp22 = amplitudes[mode], amplitudes[2, 2]
            small = abs(amp.value) < 1e-4
            if abs(abs(amp.value) - 1e-4) < 1e-12:
                raise NonsmoothBranchError("Special-mode calibration is at its amplitude sign threshold")
            if small:
                amp = _fabs(amp)
            clipped = abs(amp.value) < (amp22 / threshold).value.real
            if abs(abs(amp.value) - (amp22 / threshold).value.real) < 1e-12:
                raise NonsmoothBranchError("Special-mode calibration is at its amplitude clipping threshold")
            if clipped:
                if amp.value == 0:
                    raise NonsmoothBranchError("Special-mode calibration sign is undefined")
                amp = np.sign(amp.value.real) * amp22 / threshold
            target = self._prefix_phase(ell, emm) * amp * nu / _absolute(common)
            self.calibration[mode] = (target - product, _sqrt(row[6]))
            records[str(mode)] = dict(small_amplitude=small, clipped=clipped)
        return records

    def evaluate(self, theta, dynamics, tangent, modes, *, t_attach=None, dt_attach=None, model=None):
        """Return mode dictionaries h[n], dh[5,n] and calibration branch log."""
        dynamics, tangent = np.asarray(dynamics), np.asarray(tangent)
        if dynamics.ndim != 2 or dynamics.shape[1] != 10 or tangent.shape != dynamics.shape + (5,):
            raise ValueError("Expected production dynamics (n,10), total tangents (n,10,5)")
        self._parameters(np.asarray(theta))
        info = {}
        if t_attach is not None:
            if dt_attach is None:
                raise ValueError("A moving calibration time needs its derivative")
            info = self._calibrate(theta, dynamics, tangent, t_attach, dt_attach)
        values, derivatives = {mode: [] for mode in modes}, {mode: [] for mode in modes}
        for sample, d_sample in zip(dynamics[:, 1:], tangent[:, 1:]):
            row = [Jet(v, d) for v, d in zip(sample, d_sample)]
            corrections = self.base.ecc_modes.evaluate_jets(row[4], row[6], row[5], self.physical[0])
            for mode in modes:
                h, _, _ = self._mode(row, *mode, corrections=corrections)
                values[mode].append(h.value)
                derivatives[mode].append(h.derivative)
        values = {mode: np.asarray(v) for mode, v in values.items()}
        if model is not None:
            from pyseobnr.eob.fits.IV_fits import InputValueFits
            from pyseobnr.eob.waveform.waveform_ecc import compute_hlms_ecc, compute_special_coeffs_ecc
            # Execute the authoritative primal kernels on these same trajectories.
            # The AD calculation above differentiates their mode and calibration formulas.
            if t_attach is not None and not (abs(model.nu - 0.25) < 1e-14 and abs(model.chi_A) < 1e-14):
                amplitudes = InputValueFits(model.m_1, model.m_2, [0., 0., model.chi_1], [0., 0., model.chi_2]).hsign()
                thresholds = {(2, 1): 300, (4, 3): 200 * model.nu * (1 - 0.8 * model.chi_A), (5, 5): 2000}
                compute_special_coeffs_ecc(dynamics, t_attach, model.eob_pars, amplitudes, thresholds)
            values = compute_hlms_ecc(dynamics[:, 1:], model.RR.instance_hlm, model.eob_pars)
        return values, {mode: np.asarray(v).T for mode, v in derivatives.items()}, info
