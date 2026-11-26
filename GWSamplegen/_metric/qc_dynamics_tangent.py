"""QC radiation reaction, implicit initial data and fast PA sensitivities.

Geometric input order is (r,phi,prstar,pphi,ln_q,spin1z,spin2z).
Trajectory tangents use the five physical coordinates of forward_sensitivity.
The PA spatial difference and quadrature operators are differentiated as
linear operators; no parameter differences are taken.
"""
import ast
import math
from types import SimpleNamespace

import numpy as np

from .adaptive_tangent import NonsmoothBranchError, RK8PDSensitivity
from .flux_tangent import Jet, ModeFluxTangent, YLMS, _abs2, _prefix_abs, _real_jet, _rholm, _sqrt, _tail, _translate_cython_lines
from .ic_tangent import HamiltonianSecondOrder
from .keplerian_tangent import Dual, MATH
from .next_tangents import H_PATH, HamiltonianTangent, _ScalarComparisons, _value, checked_source
from .qc_alignment_tangent import AlignmentFits, MovingSpline


class HamiltonianAuxiliarySensitivity:
    """First AD derivatives of the pinned Hamiltonian _call and auxderivs."""

    def __init__(self, source_root):
        self.base = HamiltonianTangent(source_root)
        source = checked_source(source_root, H_PATH).splitlines()
        self.functions = []
        for name in ("_call", "auxderivs"):
            start = next(i for i, line in enumerate(source) if line.startswith("    cpdef ") and f" {name}(" in line)
            start = next(i for i in range(start, len(source)) if source[i].rstrip().endswith("):")) + 1
            end = next((i for i in range(start, len(source)) if source[i].startswith("    cpdef ")), len(source))
            body = _translate_cython_lines(source[start:end])
            code = "def evaluate(self,q,p,chi_1,chi_2,m_1,m_2):\n" + "\n".join("    " + line for line in body)
            tree = ast.fix_missing_locations(_ScalarComparisons().visit(ast.parse(code)))
            namespace = dict(log=MATH.log, sqrt=MATH.sqrt, _value=_value, ValueError=ValueError)
            exec(compile(tree, f"<pinned_H_{name}>", "exec"), namespace)
            self.functions.append(namespace["evaluate"])

    def evaluate(self, point):
        r, phi, pr, pphi, kappa, chi1, chi2 = [Dual(v, np.eye(7)[i]) for i, v in enumerate(point)]
        q = Dual(math.exp(kappa.value), math.exp(kappa.value) * kappa.derivative)
        m1, m2 = q / (1 + q), 1 / (1 + q)
        total, nu = m1 + m2, m1 * m2 / (m1 + m2)**2
        calibration = SimpleNamespace(a6=self.base.a6(q / (1 + q)**2), dSO=self.base.dSO(q / (1 + q)**2, m1 * chi1 + m2 * chi2, m1 * chi1 - m2 * chi2))
        state = SimpleNamespace(EOBpars=SimpleNamespace(c_coeffs=calibration, p_params=SimpleNamespace(M=total, nu=nu, X_1=m1 / total, X_2=m2 / total)))
        outputs = [function(state, (r, phi), (pr, pphi), chi1, chi2, m1, m2) for function in self.functions]
        return [([value.value for value in out], np.array([value.derivative for value in out])) for out in outputs]


class QCRHSSensitivity:
    """Full QC flux/RR derivatives; eccentric corrections are not used here."""

    def __init__(self, source_root):
        self.H = HamiltonianTangent(source_root)
        self.second = HamiltonianSecondOrder(source_root)
        self.auxiliary = HamiltonianAuxiliarySensitivity(source_root)
        self.base = ModeFluxTangent(source_root)
        self.fits = AlignmentFits(source_root)

    def quantities(self, point):
        h, hj = self.H.evaluate(point)
        circular_point = np.asarray(point).copy()
        circular_point[2] = 0.0
        hc, hcj = self.H.evaluate(circular_point)
        hcj[:, 2] = 0.0
        hd = [Jet(v, d) for v, d in zip(h, hj)]
        omega_circ = Jet(hc[3], hcj[3])
        pr, pphi, kappa, chi1, chi2 = [Jet(point[i], np.eye(7)[i]) for i in (2, 3, 4, 5, 6)]
        _, _, nu, dm, chiS, chiA, a = self.base._physical(kappa, chi1, chi2)
        omega, H = hd[3], nu * hd[4]
        v, vh = omega**(1 / 3), (H * omega)**(1 / 3)
        vphi = omega / omega_circ**(2 / 3)
        rho = self.base._normal_coeffs(nu, dm, a, chiS, chiA)
        extra = self.base._extra_coeffs(nu)
        source1, source2 = (H * H - 1) / (2 * nu) + 1, v * pphi
        flux = Jet.constant(0, 7)
        for ell in range(2, 9):
            for emm in range(1, ell + 1):
                epsilon = (ell + emm) % 2
                if abs(dm.value) < 1e-15 and emm % 2:
                    product = self.base._equal_odd_prefix_rholm(v, vh, nu, chiS, chiA, a, ell, emm, 7, 4)
                else:
                    product = _prefix_abs(nu, dm, ell, emm) * _rholm(v, vh, nu, ell, emm, *rho, *extra)
                newton = vphi**(ell + epsilon) * YLMS[emm, ell - epsilon]
                source = source1 if epsilon == 0 else source2
                hlm = newton * source * _tail(omega, H, ell, emm) * product
                flux += emm**2 * omega**2 * _abs2(hlm)
        flux = _real_jet(flux / (8 * np.pi))
        Fphi = -flux / (nu * omega)
        Fr = pr / pphi * Fphi
        return hd, omega_circ, Fr, Fphi

    def evaluate(self, point):
        hd, _, Fr, Fphi = self.quantities(point)
        result = [hd[5] * hd[2], hd[3], -hd[5] * hd[0] + Fr, -hd[1] + Fphi]
        return np.array([v.value.real for v in result]), np.array([v.derivative.real for v in result])

    def endpoint_tangent(self, theta, row, tangent, info, d_radius, radius=None):
        """Physical stopping-event tangent at the native final QC sample."""
        if info["stopping_condition"] == "r <= r_stop" and radius is not None:
            return self.radius_time_tangent(theta, radius, d_radius), np.asarray(d_radius).copy()
        point = np.r_[row[1:5], theta[1:4]]
        rate, jacobian = self.evaluate(point)
        total = np.vstack([tangent[1:5], np.eye(5)[1:4]])
        stop = info["stopping_condition"]
        if stop == "r <= r_stop":
            correction = (np.asarray(d_radius) - tangent[1])/rate[0]
        else:
            if stop in ("prdot became positive", "rdot became positive"):
                gradient = jacobian[2 if stop == "prdot became positive" else 0]
            elif stop == "omega decreased":
                _, h_jacobian, hessian = self.second.evaluate(point)
                gradient = hessian[3] @ np.r_[rate, np.zeros(3)] + jacobian.T @ h_jacobian[3, :4]
            else:
                raise NonsmoothBranchError("Unsupported QC stopping-event tangent: " + str(stop))
            denominator = gradient[:4] @ rate
            if abs(denominator) < 1e-12:
                raise NonsmoothBranchError("QC stopping event is tangential")
            correction = -(gradient @ total)/denominator
        return tangent[0] + correction, tangent[1] + rate[0]*correction

    def radius_time_tangent(self, theta, radius, d_radius):
        from .attachment_tangent import radius_time_tangent
        def partials(state):
            rate, jacobian = self.evaluate(np.r_[state, theta[1:4]])
            explicit = np.zeros((4, 5))
            explicit[:, 1:4] = jacobian[:, 4:]
            return rate, jacobian[:, :4], explicit
        return radius_time_tangent(partials, self.raw, self.d_raw, radius, d_radius)

    def initial_conditions(self, omega, d_omega, theta, model, RR):
        from pyseobnr.eob.dynamics.initial_conditions_aligned_opt import computeIC_opt
        r, pphi, pr = computeIC_opt(omega, model.H, RR, theta[2], theta[3], model.m_1, model.m_2, params=model.eob_pars)
        point = np.r_[r, 0.0, 0.0, pphi, theta[1:4]]
        _, J = self.H.evaluate(point)
        explicit = np.zeros((7, 5))
        explicit[4:, 1:4] = np.eye(3)
        residual = J[[3, 0]] @ explicit
        residual[0] -= d_omega
        solution = np.linalg.solve(J[np.ix_([3, 0], [0, 3])], -residual)
        point[2] = pr
        h, hj, hess = self.second.evaluate(point)
        dLdr = -Jet(hj[0, 0], hess[0, 0]) / Jet(hj[0, 3], hess[0, 3])
        _, _, _, torque = self.quantities(point)
        residual_pr = torque / (Jet(h[5], hj[5]) * dLdr) - Jet(h[2], hj[2])
        transform = explicit.copy()
        transform[[0, 3]] = solution
        if abs(residual_pr.derivative[2]) < 1e-12:
            raise NonsmoothBranchError("QC dissipative IC root is singular")
        transform[2] = -(residual_pr.derivative.real @ transform) / residual_pr.derivative[2].real
        return np.array([r, 0.0, pr, pphi]), transform[:4]

    def pa_update(self, theta, state, d_state, spatial, d_spatial, odd):
        """Differentiate the explicit fast-PA Eq. C7/C8 update at one radius."""
        point = np.r_[state, theta[1:4]]
        transform = np.vstack([d_state, np.eye(5)[1:4]])
        (ret, d_ret), (aux, d_aux) = self.auxiliary.evaluate(point)
        ret = [Jet(v, j @ transform) for v, j in zip(ret, d_ret)]
        aux = [Jet(v, j @ transform) for v, j in zip(aux, d_aux)]
        _, _, _, torque = self.quantities(point)
        torque = Jet(torque.value, torque.derivative @ transform)
        r, phi, pr, pphi = [Jet(v, d) for v, d in zip(state, d_state)]
        slope = Jet(spatial, d_spatial)
        q = Jet(np.exp(theta[1]), np.exp(theta[1]) * np.eye(5)[1])
        m1, m2 = q / (1 + q), 1 / (1 + q)
        nu = m1 * m2
        ap = m1 * Jet(theta[2], np.eye(5)[2]) + m2 * Jet(theta[3], np.eye(5)[3])
        H, xi, A, Bnp, Bnpa, Q, Heven, Hodd = ret
        dAdr, dBnpdr, dBnpadr, dxidr, dQdr, dQdpr, dHodddr = aux
        if odd:
            result = xi / (2 * (1 + Bnp)) * (torque / slope * 2 * nu * H * Heven / A - xi * dQdpr)
        else:
            drdt = A / (2 * nu * H * Heven) * (2 * pr / xi * (1 + Bnp) + xi * dQdpr)
            C2 = dAdr * (1 / r**2 + ap**2 / r**2 * Bnpa) + A * (-2 / r**3 - 2 * ap**2 / r**3 * Bnpa + ap**2 / r**2 * dBnpadr)
            C1 = dHodddr / pphi * 2 * Heven
            C0 = dAdr * (1 + pr**2 / xi**2 * Bnp + pr**2 / xi**2 + Q) + A * (-2 * pr**2 / xi**3 * Bnp * dxidr + pr**2 / xi**2 * dBnpdr - 2 * pr**2 / xi**3 * dxidr + dQdr)
            factor = 2 * Heven * nu * H / xi
            C0 += slope * drdt * factor - pr / pphi * factor * torque
            discriminant = C1**2 - 4 * C2 * C0
            if discriminant.value.real <= 1e-14:
                raise NonsmoothBranchError("Fast-PA quadratic discriminant is negative, clamped or unresolved")
            result = (-C1 - _sqrt(discriminant)) / (2 * C2)
        return result.value.real, result.derivative.real

    def postadiabatic(self, theta, omega, d_omega, model, RR, order=8):
        from pyseobnr.eob.dynamics.postadiabatic_C import compute_adiabatic_solution, cumulative_integral, fin_diff_derivative, Kerr_ISCO
        from pyseobnr.eob.dynamics.postadiabatic_C_fast import compute_pr, compute_pphi
        initial, d_initial = self.initial_conditions(omega, d_omega, theta, model, RR)
        r0, d_r0 = initial[0], d_initial[0]
        fits, J = self.fits.evaluate(theta[1:4], q_value=model.q)
        q = Jet(np.exp(theta[1]), np.exp(theta[1]) * np.eye(5)[1])
        m1, m2 = q / (1 + q), 1 / (1 + q)
        nu = m1 * m2
        chi_eff = m1 * Jet(theta[2], np.eye(5)[2]) + m2 * Jet(theta[3], np.eye(5)[3])
        r_isco = Kerr_ISCO(theta[2], theta[3], model.m_1, model.m_2)[0]
        end = (2.7 + chi_eff * (1 - 4 * nu)) * Jet(r_isco, np.r_[0, J[0], 0])
        native_nu = model.m_1 * model.m_2 / (model.m_1 + model.m_2)**2
        native_chi_eff = model.m_1 * theta[2] + model.m_2 * theta[3]
        end.value = complex((2.7 + native_chi_eff * (1 - 4. * native_nu)) * r_isco)
        if abs(end.value.real - 10) < 1e-9:
            raise NonsmoothBranchError("PA final radius is at its max(10,r_fit) boundary")
        if end.value.real < 10:
            end = Jet.constant(10, 5)
        count = int(np.ceil((r0 - end.value.real) / 0.2))
        if count <= 4 or r0 <= 11.5:
            return None, None, dict(pa_success=False, reason="short PA radial interval")
        count = max(10, count)
        fraction = np.linspace(0, 1, count)
        r = np.linspace(r0, end.value.real, count)
        dr = (1 - fraction[:, None]) * d_r0 + fraction[:, None] * end.derivative.real
        pphi = np.asarray(compute_adiabatic_solution(r, model.H, theta[2], theta[3], model.m_1, model.m_2, (0., 0.), (0., 0.), tol=1e-11))
        dpphi = []
        for radius, d_radius, momentum in zip(r, dr, pphi):
            _, J = self.H.evaluate(np.r_[radius, 0., 0., momentum, theta[1:4]])
            dpphi.append(-(J[0, 0] * d_radius + J[0, 4:] @ np.eye(5)[1:4]) / J[0, 3])
        dpphi = np.asarray(dpphi)
        pr, dpr = np.zeros(count), np.zeros((count, 5))
        spacing, d_spacing = r[1] - r[0], dr[1] - dr[0]
        for iteration in range(1, order + 1):
            odd = iteration % 2
            value, derivative = (pphi, dpphi) if odd else (pr, dpr)
            slope = -fin_diff_derivative(r, value)
            d_slope = -np.column_stack([fin_diff_derivative(r, derivative[:, j]) for j in range(5)]) - slope[:, None] * d_spacing / spacing
            compiled = compute_pr if odd else compute_pphi
            updated = np.asarray(compiled(r, pr.copy(), pphi.copy(), model.H, RR, theta[2], theta[3], model.m_1, model.m_2, (0., 0.), (0., 0.), params=model.eob_pars))
            d_updated = []
            for i in range(count):
                state = np.array([r[i], 0., pr[i], pphi[i]])
                d_state = np.vstack([dr[i], np.zeros(5), dpr[i], dpphi[i]])
                primal, tangent = self.pa_update(theta, state, d_state, slope[i], d_slope[i], odd)
                if not np.isclose(primal, updated[i], rtol=2e-8, atol=2e-10):
                    raise RuntimeError(f"Fast-PA primal disagreement at order {iteration}, radial node {i}")
                d_updated.append(tangent)
            if odd:
                pr, dpr = updated, np.asarray(d_updated)
            else:
                pphi, dpphi = updated, np.asarray(d_updated)
        integrands, d_integrands = [], []
        for i in range(count):
            h, J = self.H.evaluate(np.r_[r[i], 0., pr[i], pphi[i], theta[1:4]])
            transform = np.vstack([dr[i], np.zeros(5), dpr[i], dpphi[i], np.eye(5)[1:4]])
            h = model.H.dynamics((r[i], 0.), (pr[i], pphi[i]), theta[2], theta[3], model.m_1, model.m_2)
            hd = [Jet(v, j @ transform) for v, j in zip(h, J)]
            quantities = [1 / (hd[5] * hd[2]), hd[3] / (hd[5] * hd[2])]
            integrands.append([v.value.real for v in quantities])
            d_integrands.append([v.derivative.real for v in quantities])
        integrands, d_integrands = np.asarray(integrands), np.asarray(d_integrands)
        integrated, d_integrated = [], []
        for k in range(2):
            value = cumulative_integral(r, integrands[:, k])
            derivative = np.column_stack([cumulative_integral(r, d_integrands[:, k, j]) for j in range(5)]) + value[:, None] * d_spacing / spacing
            integrated.append(value)
            d_integrated.append(derivative)
        return np.column_stack([integrated[0], r, integrated[1], pr, pphi]), np.stack([d_integrated[0], dr, d_integrated[1], dpr, dpphi], axis=1), dict(pa_success=True, radial_nodes=count, order=order)

    def augment(self, theta, dynamics, tangent):
        """Append H, omega and omega_circ to moving-node QC (t,r,phi,pr,L)."""
        values, derivatives = [], []
        for row, d_row in zip(dynamics, tangent):
            point = np.r_[row[1:], theta[1:4]]
            h, J = self.H.evaluate(point)
            transform = np.vstack([d_row[1:], np.eye(5)[1:4]])
            circular = point.copy()
            circular[2] = 0
            hc, Jc = self.H.evaluate(circular)
            Jc[:, 2] = 0
            values.append(np.r_[row, h[4], h[3], hc[3]])
            derivatives.append(np.vstack([d_row, J[4] @ transform, J[3] @ transform, Jc[3] @ transform]))
        if hasattr(self, "model"):
            from pyseobnr.eob.dynamics.rhs_aligned import augment_dynamics
            model = self.model
            values = augment_dynamics(dynamics, theta[2], theta[3], model.m_1, model.m_2, model.H)
        return np.asarray(values), np.asarray(derivatives)

    @staticmethod
    def _peak_time(dynamics, tangent, column, radial_momentum):
        """Selected branches of production iterative_refinement, including clips.

        Its result is a sampled minimum of |spline'|, not a spline root.
        The integer minimizer stays fixed locally; the search-grid origin moves.
        """
        from scipy.interpolate import CubicSpline
        from scipy.signal import argrelmin
        spline = CubicSpline(dynamics[:, 0], dynamics[:, column]).derivative()
        right, d_right = dynamics[-1, 0], tangent[-1, 0]
        left = right - 10 if radial_momentum else dynamics[0, 0]
        d_left = d_right.copy() if radial_momentum else tangent[0, 0].copy()
        original_left, d_original_left = left, d_left.copy()
        original_right, d_original_right = right, d_right.copy()
        choices = []
        for level in (1, 2):
            spacing = 0.1 / 10**level
            grid = np.arange(left, right, spacing)
            indices = argrelmin(abs(spline(grid)), order=3)[0]
            if len(indices) == 0:
                if radial_momentum:
                    return right, d_right, choices + ["right fallback"]
                return (left + right) / 2, (d_left + d_right) / 2, choices + ["midpoint fallback"]
            index = int(indices[0])
            result, d_result = grid[index], d_left.copy()
            choices.append(index)
            left, d_left = result - 10 * spacing, d_result.copy()
            if left < original_left:
                left, d_left = original_left, d_original_left.copy()
            right, d_right = result + 10 * spacing, d_result.copy()
            if right > original_right:
                right, d_right = original_right, d_original_right.copy()
        return result, d_result, choices

    def trajectory(self, theta, omega, d_omega, r_stop, d_r_stop, model, *, rtol=1e-11, atol=1e-12, step_back=250.0):
        """Actual QC PA+ODE provider for build_background.

        Return low,fine,d_low,d_fine,diagnostics. Sensitivities include the PA
        end-state and epoch and physical variational evolution on native steps.
        Native sampled stopping, refinement and cubic values are retained;
        sensitivity interpolation uses a transported variational Hermite curve.
        The four arrays have 8 columns.
        """
        from pyseobnr.eob.dynamics.rhs_aligned import get_rhs
        from pyseobnr.eob.waveform.waveform import SEOBNRv5RRForce
        self.model = model
        RR = SEOBNRv5RRForce()
        pa, d_pa, info = self.postadiabatic(theta, omega, d_omega, model, RR)
        if pa is None:
            initial, d_initial = self.initial_conditions(omega, d_omega, theta, model, RR)
            h0, d_h0 = 2 * np.pi / omega / 5, -2 * np.pi / (5 * omega**2) * d_omega
        else:
            initial, d_initial = pa[-1, 1:], d_pa[-1, 1:]
            h0, d_h0 = 0.5, np.zeros(5)

        def partials(state):
            F, J = self.evaluate(np.r_[state, theta[1:4]])
            B = np.zeros((4, 5))
            B[:, 1:4] = J[:, 4:]
            return F, J[:, :4], B

        def primal(state):
            return np.asarray(get_rhs(0.0, np.ascontiguousarray(state), model.H, RR, theta[2], theta[3], model.m_1, model.m_2, model.eob_pars))

        integrator = RK8PDSensitivity(partials, initial, d_initial, primal_rhs=primal, rtol=rtol, atol=atol, h0=h0, differentiate_mesh=False)
        integrator.dh = np.asarray(d_h0).copy()
        rows, derivatives = [np.r_[0., initial]], [np.vstack([np.zeros(5), d_initial])]
        peak_omega = peak_pr = False
        previous_omega = omega
        radius = 1.4 if r_stop < 0 else r_stop
        stop = None
        try:
            while integrator.t < 2e9:
                time, state, dt, total = integrator.advance()
                rows.append(np.r_[time, state])
                derivatives.append(np.vstack([dt, total]))
                if state[0] <= 6:
                    rate = primal(state)
                    if rate[1] < previous_omega:
                        peak_omega, stop = True, "omega decreased"
                        break
                    if rate[0] > 0:
                        stop = "rdot became positive"
                        break
                    if rate[2] > 0:
                        peak_pr, stop = True, "prdot became positive"
                        break
                    if state[0] <= radius:
                        stop = "r <= r_stop"
                        break
                    if state[0] < 3:
                        omega_circ = model.H.omega(state[:2], (0., state[-1]), theta[2], theta[3], model.m_1, model.m_2)
                        if omega_circ > 1:
                            stop = "omega_circ > 1"
                            break
                    previous_omega = rate[1]
            else:
                raise RuntimeError("QC background exceeded its maximum integration time")
        finally:
            integrator.close()
        raw, d_raw = np.asarray(rows), np.asarray(derivatives)
        desired = raw[-1, 0] - step_back - (50 if peak_omega else 0)
        index = int(np.argmin(abs(raw[:, 0] - desired)))
        if raw[index, 0] > desired:
            index -= 1
        d_step_back = np.zeros(5)
        if desired < raw[1, 0]:
            index = 1
            step_back = raw[-1, 0] - raw[index, 0]
            d_step_back = d_raw[-1, 0] - d_raw[index, 0]
        coarse, d_coarse = raw[:index], d_raw[:index]
        tail, d_tail = raw[index:], d_raw[index:]
        peak, d_peak, refinements = None, np.zeros(5), []
        if peak_omega:
            augmented, d_augmented = self.augment(theta, tail, d_tail)
            peak, d_peak, refinements = self._peak_time(augmented, d_augmented, 6, False)
        if peak_pr:
            peak, d_peak, refinements = self._peak_time(tail, d_tail, 3, True)
        start, d_start, end = tail[0, 0], d_tail[0, 0], tail[-1, 0]
        if peak is not None:
            end = peak
            if peak - step_back > start:
                start, d_start = peak - step_back, d_peak - d_step_back
        times = np.arange(start, end, 0.1)
        d_times = np.broadcast_to(d_start, (len(times), 5)).copy()
        spline = MovingSpline(tail[:, 0], tail[:, 1:], d_tail[:, 0], d_tail[:, 1:])
        fine, d_fine = spline.evaluate(times, d_times)
        # Interpolate the variational solution in a fixed-separation clock.
        # Keep the native cubic states, but transport sensitivities before
        # interpolation so numerical knot motion cannot enter NQC curvature.
        from scipy.interpolate import CubicHermiteSpline
        rates = np.array([primal(state) for state in raw[:, 1:]])
        fixed = d_raw[:, 1:] - rates[:, :, None]*d_raw[:, :1]
        pivot = int(np.argmin(abs(raw[:, 1] - 6.)))
        if abs(rates[pivot, 0]) < 1e-12:
            raise NonsmoothBranchError("QC transport clock has a tangential separation crossing")
        clock = -fixed[pivot, 0]/rates[pivot, 0]
        transported = fixed + rates[:, :, None]*clock
        slopes = []
        for state, tangent in zip(raw[:, 1:], transported):
            _, jacobian, explicit = partials(state)
            slopes.append(jacobian @ tangent + explicit)
        variational = CubicHermiteSpline(raw[:, 0], transported, np.asarray(slopes))
        d_fine = variational(times) + np.array([primal(state) for state in fine])[:, :, None]*(d_times[:, None] - clock)
        fine, d_fine = np.c_[times, fine], np.concatenate([d_times[:, None], d_fine], axis=1)
        low, d_low = self.augment(theta, coarse, d_coarse)
        fine, d_fine = self.augment(theta, fine, d_fine)
        if pa is not None:
            augmented_pa, d_augmented_pa = self.augment(theta, pa, d_pa)
            low[:, 0] += pa[-1, 0]
            fine[:, 0] += pa[-1, 0]
            d_low[:, 0] += d_pa[-1, 0]
            d_fine[:, 0] += d_pa[-1, 0]
            low, d_low = np.vstack([augmented_pa[:-1], low]), np.concatenate([d_augmented_pa[:-1], d_low])
        info.update(stopping_condition=stop, peak_omega=peak_omega, peak_pr=peak_pr, refinement_indices=refinements, accepted=integrator.accepted, rejected=integrator.rejected, split_index=index, rtol=rtol, atol=atol, derivative_convention="total derivatives at production moving nodes")
        self.raw, self.d_raw = raw.copy(), d_raw.copy()
        if pa is not None:
            self.raw[:, 0] += pa[-1, 0]
            self.d_raw[:, 0] += d_pa[-1, 0]
        return low, fine, d_low, d_fine, info
