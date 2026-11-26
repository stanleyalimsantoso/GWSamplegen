"""Five-coordinate forward sensitivities through the pinned SEOBNRv5EHM path.

Includes moving production trajectories, QC alignment, complex modes, NQC,
merger/ringdown and the current conditioned Fourier waveform. No complete
waveform parameter differences are used as derivatives or as a fallback.
"""

from functools import cache
import hashlib
from . import source_digest
import os
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess

import lal
import numpy as np

from .flux_tangent import (
    EccentricRHSTangent, EXPECTED_SOURCE_HASHES as FLUX_HASHES, KEPLERIAN_PATH,
)
from .ic_tangent import (
    EXPECTED_COMMIT, EXPECTED_SOURCE_HASHES as IC_HASHES, RetryBranchICTangent,
)
from .keplerian_tangent import SOURCE_SHA256
from .next_tangents import HASHES as HAMILTONIAN_HASHES
from .tangent_metric import event_sensitivity
from .adaptive_tangent import NonsmoothBranchError, RK8PDSensitivity
from .flux_tangent import Jet
from .qc_alignment_tangent import AlignmentFits, MovingSpline


PARAMETERS = ("ln_M", "ln_q", "spin1z", "spin2z", "eccentricity")
STATE = ("r", "phi", "prstar", "pphi", "e", "zeta")
@cache
def verify_source(source_root=None):
    """Check the installed version, pinned checkout, and audited source hashes.

    Python runtime files are also compared with the checked source when present.
    Compiled kernels retain their local modules' audited-source checks.
    """
    root = (Path(source_root) if source_root is not None else
            Path(os.environ.get("PYSEOBNR_SOURCE_ROOT", Path(__file__).with_name("pyseobnr-source-v0.3.6")))).resolve()
    installed = version("pyseobnr")
    if installed != "0.3.6":
        raise RuntimeError(f"Sensitivity kernels require pyseobnr 0.3.6, found {installed}")
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                     text=True).strip()
    if commit != EXPECTED_COMMIT:
        raise RuntimeError(f"Unexpected pyseobnr source commit: {commit}")
    hashes = {**HAMILTONIAN_HASHES, **FLUX_HASHES, **IC_HASHES,
              KEPLERIAN_PATH: SOURCE_SHA256}
    manifest = json.loads(Path(__file__).with_name("source_manifest.json").read_text())
    for relative, expected in manifest.items():
        if relative in hashes and hashes[relative] != expected:
            raise RuntimeError("Sensitivity source hash mismatch between manifests: " + relative)
    hashes.update(manifest)
    # These downstream files are not covered by the earlier kernel manifests.
    paths = ["pyseobnr/generate_waveform.py", "pyseobnr/eob/waveform/waveform_ecc.pyx",
             "pyseobnr/eob/dynamics/postadiabatic_C_fast.pyx",
             "pyseobnr/eob/dynamics/integrate_ode.py", "pyseobnr/eob/dynamics/initial_conditions_aligned_opt.py",
             "pyseobnr/eob/dynamics/rhs_aligned.pyx", "pyseobnr/eob/utils/utils.py"]
    for relative in paths:
        original = subprocess.check_output(["git", "-C", str(root), "show",
                                             EXPECTED_COMMIT + ":" + relative])
        hashes[relative] = hashlib.sha256(original).hexdigest()
    import pyseobnr
    runtime = Path(pyseobnr.__file__).resolve().parent.parent
    for relative, expected in hashes.items():
        actual = source_digest(root / relative)
        if actual != expected:
            raise RuntimeError("Sensitivity source hash mismatch: " + relative)
        runtime_file = runtime / relative
        if relative.endswith(".py") and runtime_file.is_file():
            if source_digest(runtime_file) != expected:
                raise RuntimeError("Installed Python source differs: " + relative)
    return dict(source_root=str(root), pyseobnr=installed, source_commit=commit,
                source_hashes=hashes, qnm_spin_slope="scalar five-point difference remains in mr_tangent.py")


def initial_input_map(theta, f_lower, physical_masses=None):
    """Map the five coordinates into IC_INPUTS, returning values and a 6x5 J.

    IC_INPUTS = (omega_avg, e, zeta, ln_q, chi1z, chi2z). Initial anomaly is
    fixed, so its input row is zero. d omega_start / d ln_M = omega_start.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (5,) or not np.isfinite(theta).all():
        raise ValueError("Expected five finite coordinates in PARAMETERS order")
    if theta[1] < 0 or np.any(np.abs(theta[2:4]) > 0.99) or not 0 <= theta[4] <= 0.5:
        raise ValueError("Unphysical ordered mass ratio, spins or eccentricity")
    if not np.isfinite(f_lower) or f_lower <= 0:
        raise ValueError("f_lower must be finite and positive")
    mass = np.exp(theta[0]) if physical_masses is None else sum(physical_masses)
    omega = np.pi * f_lower * mass * lal.MTSUN_SI
    if not np.isfinite(omega) or omega <= 0:
        raise ValueError("Invalid total mass or starting frequency")
    inputs = np.array([omega, theta[4], 0.0, theta[1], theta[2], theta[3]])
    jacobian = np.zeros((6, 5))
    jacobian[0, 0] = omega
    jacobian[1, 4] = 1.0
    jacobian[3, 1] = 1.0
    jacobian[4, 2] = 1.0
    jacobian[5, 3] = 1.0
    return inputs, jacobian


class EccentricSensitivity:
    """Continuous six-state orbit with five forward sensitivity columns.

    Times are dimensionless geometric times measured from the selected restart.
    Fixed-time S is kept separate from total derivatives at moving nodes. This
    trajectory() retains the production GSL mesh and sampled stop, while
    integrating fixed-time physical variational sensitivities on that mesh.
    """

    def __init__(self, source_root=None, physical_masses=None):
        self.physical_masses = physical_masses
        self.source = verify_source(source_root)
        root = self.source["source_root"]
        self.ic = RetryBranchICTangent(root)
        self.rhs = EccentricRHSTangent(root)
        self.fits = AlignmentFits(root)

    def _production_model(self, theta, f_lower, rtol, atol, r_start_min, secular_bwd_int):
        from pyseobnr.models.SEOBNRv5EHM import SEOBNRv5EHM_opt
        from pyseobnr.eob.hamiltonian.Ham_align_a6_apm_AP15_DP23_gaugeL_Tay_C import Ham_align_a6_apm_AP15_DP23_gaugeL_Tay_C
        from pyseobnr.eob.waveform.waveform_ecc import SEOBNRv5RRForceEcc
        from pyseobnr.eob.fits.GSF_fits import GSF_amplitude_fits
        inputs, _ = initial_input_map(theta, f_lower, self.physical_masses)
        mass = np.exp(theta[0]) if self.physical_masses is None else sum(self.physical_masses)
        ratio = np.exp(theta[1]) if self.physical_masses is None else self.physical_masses[0] / self.physical_masses[1]
        settings = dict(M=mass, rtol=rtol, atol=atol, r_start_min=r_start_min, secular_bwd_int=secular_bwd_int)
        model = SEOBNRv5EHM_opt(q=ratio, chi_1=theta[2], chi_2=theta[3], omega_start=inputs[0], eccentricity=theta[4], rel_anomaly=0.0, H=Ham_align_a6_apm_AP15_DP23_gaugeL_Tay_C, RR=SEOBNRv5RRForceEcc("Ecc"), settings=settings)
        model._compute_starting_values()
        model._set_H_coeffs()
        for key, value in GSF_amplitude_fits(model.nu).items():
            match = re.fullmatch(r"h(\d)(\d)_v(log)?(\d+)", key)
            if match is None:
                raise RuntimeError("Unrecognized production GSF coefficient: " + key)
            ell, emm, logarithm, power = match.groups()
            target = model.eob_pars.flux_params.extra_coeffs_log if logarithm else model.eob_pars.flux_params.extra_coeffs
            target[int(ell), int(emm), int(power)] = value
        _ = model.RR
        self.model = model
        return model

    def _secular_restart(self, theta, inputs, input_jac, model, radius, rtol, atol):
        """Production backward mesh, spline root and wrapping, with total JVPs."""
        from pyseobnr.eob.dynamics.rhs_aligned_ecc import get_rhs_ecc_secular
        from pyseobnr.eob.utils.utils_eccentric import compute_starting_values
        model.RR.initialize_secular_evolution_equations(model.eob_pars)
        initial = np.array([inputs[1], inputs[2], inputs[0]**(2 / 3)])
        sensitivity = np.vstack([input_jac[1], input_jac[2], (2 / 3) * inputs[0]**(-1 / 3) * input_jac[0]])

        def partials(state):
            F, J = self.ic.secular.kernel.evaluate(np.r_[state, theta[1:4]])
            B = np.zeros((3, 5))
            B[:, 1:4] = J[:, 3:]
            return F, J[:, :3], B

        def primal(state):
            return np.asarray(get_rhs_ecc_secular(0.0, np.ascontiguousarray(state), model.RR))

        def residual(state, derivative):
            values = [Jet(v, d) for v, d in zip(state, derivative)]
            parameters = [Jet(theta[i], np.eye(5)[i]) for i in range(1, 4)]
            return self.ic.secular._event_jet(*values, *parameters, radius)

        integrator = RK8PDSensitivity(partials, initial, sensitivity, primal_rhs=primal, rtol=rtol, atol=atol, h0=-1.0, differentiate_mesh=False)
        rows, derivatives = [np.r_[0.0, initial]], [np.vstack([np.zeros(5), sensitivity])]
        threshold = False
        try:
            while abs(integrator.t) < model.t_max:
                time, state, dt, total = integrator.advance()
                rows.append(np.r_[time, state])
                derivatives.append(np.vstack([dt, total]))
                separation = float(residual(state, total).value.real)
                if abs(separation) < 0.2:
                    integrator.h, integrator.dh = -1.0, np.zeros(5)
                if separation >= 0:
                    break
                if abs(separation) <= 0.0001:
                    threshold = True
                    break
            else:
                raise RuntimeError("Secular restart did not reach its separation bound")
        finally:
            integrator.close()
        raw, d_raw = np.asarray(rows)[::-1], np.asarray(derivatives)[::-1]
        restart = np.asarray(compute_starting_values(radius, raw, threshold, model.eob_pars))
        from scipy.interpolate import CubicHermiteSpline, CubicSpline
        rates = np.array([primal(state) for state in raw[:, 1:]])
        fixed = d_raw[:, 1:] - rates[:, :, None]*d_raw[:, :1]
        slopes = []
        for state, tangent in zip(raw[:, 1:], fixed):
            _, jacobian, explicit = partials(state)
            slopes.append(jacobian @ tangent + explicit)
        variational = CubicHermiteSpline(raw[:, 0], fixed, np.asarray(slopes))
        state = raw[0, 1:] if threshold else CubicSpline(raw[:, 0], raw[:, 1:])(restart[0])
        fixed = variational(restart[0])
        event = residual(state, fixed)
        state_gradient = self.ic.secular._event_jet(*[Jet(v, np.eye(3)[i]) for i, v in enumerate(state)], *theta[1:4], radius).derivative.real
        rate = primal(state)
        denominator = state_gradient @ rate
        if abs(denominator) < 1e-12:
            raise NonsmoothBranchError("Secular restart has a tangential separation crossing")
        dt = -event.derivative.real / denominator
        total = fixed + rate[:, None]*dt
        if min(restart[2], 2 * np.pi - restart[2]) < 1e-8:
            raise NonsmoothBranchError("Secular anomaly is at its wrapping boundary")
        jacobian = np.vstack([dt, total[0], total[1], 1.5 * restart[3]**(1 / 3) * total[2]])
        return restart, jacobian, dict(threshold=threshold, rows=len(raw), accepted=integrator.accepted, rejected=integrator.rejected, derivative_convention="variational transverse event; native restart values")

    def production_initial_conditions(self, theta, f_lower=20.0, r_start_min=10.0, secular_bwd_int=True, rtol=1e-11, atol=1e-12):
        """Compiled primal ICs, implicit IC derivatives and production restart.

        Returns the initialized production model for the subsequent native GSL
        steps. The restart time is reset to zero, with phase restored later.
        """
        from pyseobnr.eob.dynamics.initial_conditions_aligned_ecc_opt import compute_IC_ecc_opt
        from pyseobnr.eob.utils.utils_eccentric import dot_phi_omega_avg_e_z
        theta = np.asarray(theta)
        inputs, input_jac = initial_input_map(theta, f_lower, self.physical_masses)
        model = self._production_model(theta, f_lower, rtol, atol, r_start_min, secular_bwd_int)
        separation, _ = self.ic.starting_separation(inputs)
        if abs(separation - r_start_min) < 1e-8:
            raise NonsmoothBranchError("Initial separation is at the secular restart boundary")
        used_secular = secular_bwd_int and separation < r_start_min
        info = dict(parameters=list(PARAMETERS), state_order=list(STATE), used_secular=used_secular, r_start_min=r_start_min)
        if used_secular:
            restart, d_restart, branch = self._secular_restart(theta, inputs, input_jac, model, r_start_min, rtol, atol)
            inputs[:3] = restart[[3, 1, 2]]
            input_jac[:3] = d_restart[[3, 1, 2]]
            model.eob_pars.ecc_params.validate_separation = False
            info.update(secular=branch, secular_start_time=restart[0], secular_start_time_derivative=d_restart[0].tolist())
        elif not secular_bwd_int:
            model.eob_pars.ecc_params.r_min = r_start_min
        omega, eccentricity, anomaly = inputs[:3]
        model.eob_pars.ecc_params.omega_avg = omega
        model.eob_pars.ecc_params.x_avg = omega**(2 / 3)
        flags = dict(model.flags_ecc, flagPA=0)
        model.eob_pars.ecc_params.omega_inst = dot_phi_omega_avg_e_z(omega, eccentricity, anomaly, model.nu, model.m_1 - model.m_2, model.chi_A, model.chi_S, flags)
        analytic, J, _ = self.ic.direct.evaluate(inputs)
        r, pphi, pr = compute_IC_ecc_opt(m_1=model.m_1, m_2=model.m_2, chi_1=theta[2], chi_2=theta[3], eccentricity=eccentricity, rel_anomaly=anomaly, H=model.H, RR=model.RR, params=model.eob_pars)
        if not np.allclose(analytic, [r, pphi, pr], rtol=2e-8, atol=1e-9):
            raise RuntimeError("Differentiated IC primal disagrees with the production IC root")
        S = np.zeros((6, 5))
        S[[0, 2, 3]] = (J @ input_jac)[[0, 2, 1]]
        S[4:] = input_jac[1:3]
        info.update(direct_input=inputs.tolist(), initial_time=0.0, initial_time_derivative=np.zeros(5).tolist())
        return np.array([r, 0.0, pr, pphi, eccentricity, anomaly]), S, model, info

    def initial_conditions(self, theta, f_lower=20.0, r_start_min=10.0,
                           secular_bwd_int=True):
        """Differentiate the selected direct or secular/retry initial-state map.

        Returns X0, S0 and branch metadata. The IC map's (r, pphi, prstar)
        output is reordered into STATE. Its event-total derivative is the
        initial derivative at fixed restart time zero, not at the old epoch.
        """
        inputs, input_jac = initial_input_map(theta, f_lower, self.physical_masses)
        ic, ic_jac, branch = self.ic.evaluate(
            inputs, r_start_min=r_start_min, secular_bwd_int=secular_bwd_int)
        updated = np.asarray(branch["direct_input"])
        update_jac = np.eye(6)
        time_derivative = np.zeros(5)
        if branch["used_secular"]:
            secular_jac = np.asarray(branch["secular_jacobian"])
            update_jac[:3] = secular_jac[[3, 1, 2]]
            time_derivative = secular_jac[0] @ input_jac
        direct_jac = ic_jac @ input_jac
        updated_jac = update_jac @ input_jac
        state = np.array([ic[0], 0.0, ic[2], ic[1], updated[1], updated[2]])
        sensitivity = np.zeros((6, 5))
        sensitivity[[0, 2, 3]] = direct_jac[[0, 2, 1]]
        sensitivity[4:] = updated_jac[1:3]
        info = dict(branch, parameters=list(PARAMETERS), state_order=list(STATE),
                    initial_time=0.0, initial_time_derivative=np.zeros(5).tolist(),
                    secular_start_time_derivative=time_derivative.tolist(),
                    phase_convention="zero at restart; reference phase restoration is downstream")
        return state, sensitivity, info

    def partials(self, time, state, theta):
        """Map the RHS explicit columns (ln_q, chi1z, chi2z) into PARAMETERS."""
        theta = np.asarray(theta)
        value, state_jac, parameter_jac = self.rhs.partials(time, state, theta[1:4])
        explicit = np.zeros((6, 5))
        explicit[:, 1:4] = parameter_jac
        return value, state_jac, explicit


    def dynamics(self, theta, times, states, sensitivities, d_times=None, *, total_sensitivities=False):
        """Create production ten-column eccentric arrays and moving-node tangents.

        Returns dynamics (n,10), d_dynamics (n,10,5), ordered as production:
        (t,r,phi,prstar,pphi,e,zeta,xavg,H,omega). xavg, H and omega are chained
        through the orbit and explicit mass-ratio/spin derivatives.
        total_sensitivities=True accepts node-total S without adding F*dt again.
        """
        theta = np.asarray(theta)
        times = np.asarray(times)
        states, sensitivities = np.asarray(states), np.asarray(sensitivities)
        if states.shape != (len(times), 6) or sensitivities.shape != (len(times), 6, 5):
            raise ValueError("Expected states (n,6) and fixed-time sensitivities (n,6,5)")
        dt = np.zeros((len(times), 5)) if d_times is None else np.asarray(d_times)
        if dt.shape != (len(times), 5):
            raise ValueError("Expected moving-node time derivatives (n,5)")
        parameter_jac = np.zeros((3, 5))
        parameter_jac[:, 1:4] = np.eye(3)
        q = np.exp(theta[1])
        nu, delta = q / (1 + q)**2, (q - 1) / (q + 1)
        physical = np.array([nu, delta, (theta[2] + theta[3]) / 2,
                             (theta[2] - theta[3]) / 2])
        physical_jac = np.zeros((4, 5))
        physical_jac[0, 1] = -nu * delta
        physical_jac[1, 1] = 2 * nu
        physical_jac[2, 2:4] = 0.5
        physical_jac[3, 2:4] = [0.5, -0.5]
        values, derivatives = [], []
        for time, state, fixed_s, dtime in zip(times, states, sensitivities, dt):
            if total_sensitivities:
                total_s = fixed_s
            else:
                F, _, _ = self.partials(time, state, theta)
                total_s = fixed_s + F[:, None] * dtime
            h, h_jac = self.rhs.H.evaluate(np.r_[state[:4], theta[1:4]])
            h_total = h_jac @ np.vstack([total_s[:4], parameter_jac])
            k, k_jac = self.rhs.K.evaluate(np.r_[state[4:6], h[3], physical],
                                           flags=self.rhs.kep_flags)
            k_total = k_jac @ np.vstack([total_s[4:6], h_total[3], physical_jac])
            values.append(np.r_[time, state, k[2], h[4], h[3]])
            derivatives.append(np.vstack([dtime, total_s, k_total[2], h_total[4], h_total[3]]))
        values = np.asarray(values)
        # Use production's compiled numerical kernels for primal quantities.
        # The analytical Jacobians above propagate through those same formulas.
        from pyseobnr.eob.dynamics.rhs_aligned import compute_H_and_omega
        from pyseobnr.eob.dynamics.rhs_aligned_ecc import compute_x
        if hasattr(self, "model"):
            model = self.model
            values[:, 8:] = compute_H_and_omega(values, theta[2], theta[3], model.m_1, model.m_2, model.H)
            values[:, 7] = compute_x(values[:, 5], values[:, 6], values[:, 9], model.RR)
        return values, np.asarray(derivatives)

    def trajectory(self, theta, *, f_lower=20.0, r_start_min=10.0, secular_bwd_int=True, rtol=1e-11, atol=1e-12, step_back=250.0):
        """Production low/fine trajectories and total moving-node derivatives.

        Columns are (t,r,phi,prstar,pphi,e,zeta,xavg,H,omega), with five
        sensitivity columns in PARAMETERS order. The terminal time follows
        the selected accepted-step crossing, not a substituted root event.
        Integer row counts and the low/fine split are held on their selected
        branches. Solver-failure stops and branch boundaries are rejected.
        """
        from pyseobnr.eob.dynamics.rhs_aligned_ecc import get_rhs_ecc
        theta = np.asarray(theta, dtype=float)
        initial, S0, model, info = self.production_initial_conditions(theta, f_lower, r_start_min, secular_bwd_int, rtol, atol)
        fits, fit_jac = self.fits.evaluate(theta[1:4], q_value=model.q)
        if abs(fits[1]) < 1e-9:
            raise NonsmoothBranchError("NR_deltaT is at the eccentric stopping-policy boundary")
        radius = 0.98 * fits[0] if fits[1] > 0 else 2.5
        d_radius = np.zeros(5)
        if fits[1] > 0:
            d_radius[1:4] = 0.98 * fit_jac[0]

        def primal(state):
            return np.asarray(get_rhs_ecc(0.0, np.ascontiguousarray(state), model.H, model.RR, theta[2], theta[3], model.m_1, model.m_2, model.eob_pars))

        primal(initial)
        x0 = model.eob_pars.ecc_params.x_avg
        expected_x = info["direct_input"][0]**(2 / 3)
        if abs(1 - x0 / expected_x) > 0.1:
            raise ValueError("Production initial average-frequency validation failed")
        max_radius = 5 * (1 + initial[4]) / x0
        integrator = RK8PDSensitivity(lambda state: self.partials(0.0, state, theta), initial, S0, primal_rhs=primal, rtol=rtol, atol=atol, differentiate_mesh=False)
        rows, derivatives, xvalues = [np.r_[0.0, initial]], [np.vstack([np.zeros(5), S0])], [x0]
        stopping_condition = "r <= r_stop"
        try:
            while integrator.t < model.t_max:
                try:
                    time, state, dt, total = integrator.advance()
                except NonsmoothBranchError:
                    raise
                except Exception:
                    integrator.h, integrator.dh = 0.1, np.zeros(5)
                    try:
                        time, state, dt, total = integrator.advance()
                    except NonsmoothBranchError:
                        raise
                    except Exception as error:
                        # Production (integrate_ode_ecc.py): below 3.5 M it drops the
                        # last accepted sample and stops ("ODE_stopped"); otherwise it raises.
                        if integrator.y[0] >= 3.5 or len(rows) < 3:
                            raise RuntimeError(f"Production ODE-failure stop at t={integrator.t}, r={integrator.y[0]} is outside the r < 3.5 M ODE_stopped branch") from error
                        rows.pop(); derivatives.pop(); xvalues.pop()
                        stopping_condition = "ODE_stopped"
                        # Convention: the stop is treated as a transverse crossing of
                        # the production final radius, held fixed (d radius = 0).
                        radius, d_radius = float(rows[-1][1]), np.zeros(5)
                        break
                rows.append(np.r_[time, state])
                derivatives.append(np.vstack([dt, total]))
                xvalues.append(model.eob_pars.ecc_params.x_avg)
                if state[0] > max_radius:
                    raise ValueError("Production eccentric orbit became unbound")
                if abs(state[0] - radius) < 1e-9:
                    raise NonsmoothBranchError("Accepted eccentric sample is at the stopping threshold")
                if state[0] <= radius:
                    break
            else:
                raise ValueError("Production eccentric maximum duration exceeded")
        finally:
            integrator.close()
        raw, d_raw = np.asarray(rows), np.asarray(derivatives)
        if raw[-1, 0] < 200 or raw[-1, 1] > 10 or raw[-1, 5] > 0.25:
            raise ValueError("Production eccentric duration/separation/circularization check failed")
        desired = raw[-1, 0] - step_back
        index = int(np.argmin(abs(raw[:, 0] - desired)))
        if raw[index, 0] > desired:
            index -= 1
        total_step_back = desired < raw[1, 0]
        if total_step_back:
            index = 1
        if np.min(abs(raw[:, 0] - desired)) < 1e-9 or abs(desired - raw[1, 0]) < 1e-9:
            raise NonsmoothBranchError("Eccentric low/fine split is at a branch boundary")
        fine_times = np.arange(raw[index, 0], raw[-1, 0], 0.1)
        d_fine_times = np.broadcast_to(d_raw[index, 0], (len(fine_times), 5)).copy()
        if abs((raw[-1, 0] - raw[index, 0]) / 0.1 - len(fine_times)) < 1e-8:
            raise NonsmoothBranchError("Eccentric fine-grid length is at an arange boundary")
        spline = MovingSpline(raw[index:, 0], raw[index:, 1:], d_raw[index:, 0], d_raw[index:, 1:])
        fine_states, fine_total = spline.evaluate(fine_times, d_fine_times)
        low, d_low = self.dynamics(theta, raw[:index, 0], raw[:index, 1:], d_raw[:index, 1:], d_raw[:index, 0], total_sensitivities=True)
        # Production reuses the cached x values on the coarse mesh.
        low[:, 7] = np.asarray(xvalues)[:index]
        fine, d_fine = self.dynamics(theta, fine_times, fine_states, fine_total, d_fine_times, total_sensitivities=True)
        full, d_full = np.vstack([low, fine]), np.concatenate([d_low, d_fine])
        phase_shift, d_phase_shift = 0.0, np.zeros(5)
        if info["used_secular"]:
            if theta[4] == 0:
                coordinate, d_coordinate = full[:, -1], d_full[:, -1]
                reference = initial_input_map(theta, f_lower, self.physical_masses)[0][0]
                d_reference = initial_input_map(theta, f_lower, self.physical_masses)[1][0]
            else:
                coordinate, d_coordinate = full[::-1, 5], d_full[::-1, 5]
                reference, d_reference = theta[4], np.eye(5)[4]
            phase = full[:, 2] if theta[4] == 0 else full[::-1, 2]
            d_phase = d_full[:, 2] if theta[4] == 0 else d_full[::-1, 2]
            if reference > coordinate[-1] or reference < coordinate[0] or np.any(np.diff(coordinate) <= 0):
                raise NonsmoothBranchError("Production reference-phase coordinate is out of range or not monotone")
            phase_spline = MovingSpline(coordinate, phase, d_coordinate, d_phase)
            value, derivative = phase_spline.evaluate([reference], d_reference[None, :])
            phase_shift, d_phase_shift = value[0, 0], derivative[0, 0]
            for dynamics, tangent in ((low, d_low), (fine, d_fine), (full, d_full)):
                dynamics[:, 2] -= phase_shift
                tangent[:, 2] -= d_phase_shift
        info.update(rtol=rtol, atol=atol, gsl_version=integrator.gsl_version, accepted=integrator.accepted, rejected=integrator.rejected, split_index=index, step_back_total=total_step_back, stopping_condition=stopping_condition, stopping_radius=float(radius), d_stopping_radius=d_radius.tolist(), terminal_time=float(raw[-1, 0]), d_terminal_time=d_raw[-1, 0].tolist(), phase_shift=float(phase_shift), d_phase_shift=d_phase_shift.tolist(), derivative_convention="physical variational sensitivities on the native accepted mesh; total derivatives at interpolation nodes")
        return dict(low=low, fine=fine, full=full, d_low=d_low, d_fine=d_fine, d_full=d_full, raw=np.c_[raw, xvalues], d_raw=d_raw, diagnostics=info)

    def separation_event(self, theta, state, sensitivity, d_radius=None):
        """Convert a fixed-time S at a transverse r=r_stop event to total S.

        The caller must locate the event; this does not replace production GSL
        failure stops or pretend that their discrete branches are differentiable.
        """
        radius_derivative = np.zeros(5) if d_radius is None else np.asarray(d_radius)
        F, _, _ = self.partials(0.0, state, theta)
        dt = event_sensitivity([1, 0, 0, 0, 0, 0], -radius_derivative, F, sensitivity)
        return dt, sensitivity + F[:, None] * dt


def _attachment_frame_tangents(backend, theta, eccentric, full, d_full, d_attach):
    """Interpolate the integrated variational solution in attachment time.

    Remove accepted-knot motion with the native RHS before interpolation.
    Transporting to attachment first keeps arrival-time cancellations out of
    downstream spline curvature. The production states and mesh are retained.
    """
    from scipy.interpolate import CubicHermiteSpline
    from pyseobnr.eob.dynamics.rhs_aligned_ecc import get_rhs_ecc
    model = backend.model
    raw, derivative = eccentric["raw"], eccentric["d_raw"]
    def rates(states):
        return np.array([get_rhs_ecc(0., np.ascontiguousarray(state), model.H, model.RR, theta[2], theta[3], model.m_1, model.m_2, model.eob_pars) for state in states])
    raw_rates = rates(raw[:, 1:7])
    transported = derivative[:, 1:] + raw_rates[:, :, None] * (np.asarray(d_attach)[None, None, :] - derivative[:, :1])
    phase_derivative = derivative[0, 2] - eccentric["d_low"][0, 2]
    transported[:, 1] -= phase_derivative
    slopes = []
    for time, state, tangent in zip(raw[:, 0], raw[:, 1:7], transported):
        _, state_jacobian, explicit = backend.partials(time, state, theta)
        slopes.append(state_jacobian @ tangent + explicit)
    spline = CubicHermiteSpline(raw[:, 0], transported, np.asarray(slopes))
    total = spline(full[:, 0]) + rates(full[:, 1:7])[:, :, None] * (d_full[:, :1] - np.asarray(d_attach)[None, None, :])
    _, result = backend.dynamics(theta, full[:, 0], full[:, 1:7], total, d_full[:, 0], total_sensitivities=True)
    return result


def _stopping_time_tangent(backend, theta, eccentric, radius, d_radius):
    """Derivative of the transverse stop, retaining the native sampled stop."""
    from .attachment_tangent import radius_time_tangent
    return radius_time_tangent(lambda state:backend.partials(0., state, theta), eccentric["raw"][:, :7], eccentric["d_raw"], radius, d_radius)


def _time_domain_tangents(backend, theta, eccentric, delta_t, f_lower, rtol, atol):
    """Compose actual eccentric/QC trajectories through physical polarizations."""
    from dataclasses import asdict
    from .inspiral_tangent import InspiralModeSensitivity
    from .mr_tangent import compute_imr_modes_tangent, interpolate_modes_fast_tangent
    from .nqc_tangent import apply_nqc_corrections_tangent, compute_nqc_coefficients_tangent
    from .qc_alignment_tangent import align_background, build_background
    from .qc_dynamics_tangent import QCRHSSensitivity
    from .waveform_fd_tangent import physicalize_modes_tangent, polarizations_tangent, production_ehm_time_shift
    theta = np.asarray(theta)
    root = backend.source["source_root"]
    model = backend.model
    fits, J = backend.fits.evaluate(theta[1:4], q_value=model.q)
    r_isco, delta, _ = fits
    dr_isco, d_delta = np.r_[0, J[0], 0], np.r_[0, J[1], 0]
    m1, m2 = model.m_1, model.m_2
    dm1, dm2 = m1 * m2 * np.eye(5)[1], -m1 * m2 * np.eye(5)[1]
    nu, d_nu = model.eob_pars.p_params.nu, -m1 * m2 * (m1 - m2) * np.eye(5)[1]
    qc = QCRHSSensitivity(root)
    qc_calls = []

    def provider(omega, d_omega, radius, d_radius):
        low, fine, d_low, d_fine, info = qc.trajectory(theta, omega, d_omega, radius, d_radius, model, rtol=1e-11, atol=1e-12)
        qc_calls.append(info)
        return low, fine, d_low, d_fine

    low, fine = eccentric["low"], eccentric["fine"]
    d_low, d_fine = eccentric["d_low"], eccentric["d_fine"]
    # The stop radius comes from trajectory(): the r_stop threshold, or for an
    # ODE_stopped run the production final radius held fixed.
    stop_radius = eccentric["diagnostics"]["stopping_radius"]
    d_stop_radius = np.asarray(eccentric["diagnostics"]["d_stopping_radius"])
    duration_tangent = _stopping_time_tangent(backend, theta, eccentric, stop_radius, d_stop_radius)
    background = build_background(fine[-1, 0], nu, duration_tangent, d_nu, r_isco, delta, dr_isco, provider, mtsun=lal.MTSUN_SI)
    if qc_calls:
        background["qc_stop_info"] = qc_calls[-1]
    if hasattr(qc, "raw"):
        background["qc_raw"], background["d_qc_raw"] = qc.raw, qc.d_raw
    elif "qc_raw" in background:
        qc.raw, qc.d_raw = background["qc_raw"], background["d_qc_raw"]
    # Production's QC integrator (and qc.trajectory) replace r_stop < 0 with 1.4 M.
    qc_radius = 1.4 if background["r_stop"] < 0 else background["r_stop"]
    qc_endpoint = qc.endpoint_tangent(theta, background["qc"][-1], background["d_qc"][-1], background["qc_stop_info"], background["d_r_stop"], radius=qc_radius)
    qc_reference_radius = qc_radius if background["qc_stop_info"]["stopping_condition"] == "r <= r_stop" else background["qc"][-1, 1]
    qc_endpoint = (*qc_endpoint, qc_reference_radius)
    ecc_endpoint = (duration_tangent, d_stop_radius, stop_radius)
    from .attachment_tangent import radius_time_tangent
    physical_crossings = dict(ecc=lambda radius, derivative, near:radius_time_tangent(lambda state:backend.partials(0., state, theta), eccentric["raw"][:, :7], eccentric["d_raw"], radius, derivative, near), qc=lambda radius, derivative, near:qc.radius_time_tangent(theta, radius, derivative))
    aligned = align_background(low, fine, background["qc"], background["qc_fine"], d_low, d_fine, background["d_qc"], background["d_qc_fine"], r_isco, delta, dr_isco, d_delta, mode="event", ecc_endpoint=ecc_endpoint, qc_endpoint=qc_endpoint, physical_crossings=physical_crossings)
    full, d_full = np.vstack([low, fine]), np.concatenate([d_low, d_fine])
    d_full = _attachment_frame_tangents(backend, theta, eccentric, full, d_full, aligned["d_times"][-1])
    d_low, d_fine = d_full[:len(low)], d_full[len(low):]
    aligned = align_background(low, fine, background["qc"], background["qc_fine"], d_low, d_fine, background["d_qc"], background["d_qc_fine"], r_isco, delta, dr_isco, d_delta, mode="event", ecc_endpoint=ecc_endpoint, qc_endpoint=qc_endpoint, physical_crossings=physical_crossings)
    # Each alignment must see the original endpoint. Reusing its truncated
    # output changes the native reference radius on the next tangent pass.
    fine, d_fine = aligned["ecc_fine"], aligned["d_ecc_fine"]
    full, d_full = np.vstack([low, fine]), np.concatenate([d_low, d_fine])
    attach, d_attach = aligned["times"][-1], aligned["d_times"][-1]
    isco_time, d_isco_time = aligned["times"][-2], aligned["d_times"][-2]
    modes = model.computed_modes
    inspiral = InspiralModeSensitivity(root)
    joined, d_joined, calibration = inspiral.evaluate(theta, full, d_full, modes, t_attach=attach, dt_attach=d_attach, model=model)
    low_modes = {mode: h[:len(low)] for mode, h in joined.items()}
    fine_modes = {mode: h[len(low):] for mode, h in joined.items()}
    d_low_modes = {mode: h[:, :len(low)] for mode, h in d_joined.items()}
    d_fine_modes = {mode: h[:, len(low):] for mode, h in d_joined.items()}
    Q, dQ = aligned["qc_fine"], aligned["d_qc_fine"]
    from .attachment_tangent import attachment_responses, corrected_attachment_responses
    response, response_samples = attachment_responses(backend, qc, inspiral, theta, full, d_full, background, aligned, modes, eccentric=eccentric)
    coeffs, d_coeffs, nqc_info = compute_nqc_coefficients_tangent(fine_modes, d_fine_modes, fine[:, 0], d_fine[:, 0].T, Q[:, 1], dQ[:, 1].T, Q[:, 2], dQ[:, 2].T, Q[:, 3], dQ[:, 3].T, isco_time, d_isco_time, delta, d_delta, m1, dm1, m2, dm2, theta[2], np.eye(5)[2], theta[3], np.eye(5)[3], attachment_response=response)
    if nqc_info.nonsmooth:
        raise NonsmoothBranchError("NQC: " + "; ".join(nqc_info.nonsmooth))
    mr_response = corrected_attachment_responses(response_samples, coeffs, d_coeffs)
    fine_modes, d_fine_modes, _, _ = apply_nqc_corrections_tangent(fine_modes, d_fine_modes, coeffs, d_coeffs, Q[:, 1], dQ[:, 1].T, Q[:, 2], dQ[:, 2].T, Q[:, 3], dQ[:, 3].T)
    Q, dQ = aligned["qc_low"], aligned["d_qc_low"]
    low_modes, d_low_modes, _, _ = apply_nqc_corrections_tangent(low_modes, d_low_modes, coeffs, d_coeffs, Q[:, 1], dQ[:, 1].T, Q[:, 2], dQ[:, 2].T, Q[:, 3], dQ[:, 3].T)
    joined = {mode: np.r_[low_modes[mode], fine_modes[mode]] for mode in modes}
    d_joined = {mode: np.concatenate([d_low_modes[mode], d_fine_modes[mode]], axis=1) for mode in modes}
    mass = model.M
    spacing = delta_t / (mass * lal.MTSUN_SI)
    times = np.arange(full[0, 0], full[-1, 0], spacing)
    d_times = np.broadcast_to(d_full[0, 0], (len(times), 5)).T.copy()
    d_times[0] -= times - full[0, 0]
    uniform, d_uniform = interpolate_modes_fast_tangent(full[:, 0], d_full[:, 0].T, times, d_times, joined, d_joined, full[:, 2], d_full[:, 2].T)
    t, dt, imr, d_imr, mr_info = compute_imr_modes_tangent(root, times, d_times, uniform, d_uniform, fine[:, 0], d_fine[:, 0].T, fine_modes, d_fine_modes, m1, dm1, m2,dm2,theta[2],np.eye(5)[2],theta[3],np.eye(5)[3],attach,d_attach,0.5/spacing,model.lmax_nyquist,mixed_modes=model.mixed_modes,align=False,attachment_responses=mr_response)
    if mr_info.nonsmooth:
        raise NonsmoothBranchError("Merger/ringdown: " + "; ".join(mr_info.nonsmooth))
    # The final peak translation changes the epoch only. LAL's FFT transforms
    # the stored samples; no parameter-dependent Fourier rephasing is applied.
    shift = production_ehm_time_shift(t, imr, spacing)
    physical_t, physical_dt, physical, d_physical = physicalize_modes_tangent(t - shift, dt, imr, d_imr, mass, mass * np.eye(5)[0], 100.0)
    hp, hc, dhp, dhc = polarizations_tangent(physical, d_physical, 0.0, 0.0)
    from .attachment_tangent import TIME_STEP
    diagnostics = dict(derivative_convention="physical variational flow and transverse events; native sampled primal waveform", nqc_response="local physical time jets of analytical parameter sensitivities", nqc_time_step=TIME_STEP, waveform_parameter_differences=False, eccentric=eccentric["diagnostics"], background=background["branches"], qc_calls=qc_calls, alignment=aligned["branches"], calibration=calibration, nqc=asdict(nqc_info), merger_ringdown=asdict(mr_info), samples=len(hp), delta_t=delta_t, epoch=float(physical_t[0]))
    return hp, dhp, hc, dhc, diagnostics


RETRY_R_START_MIN = (10.0, 15.0, 20.0)
# The metric's own x_avg check, plus the messages waveform_utils retries on.
_INITIALIZATION_ERRORS = (
    "production initial average-frequency validation failed",
    "x_avg_computed", "starting orbit-averaged frequency", "initial condition",
    "initial separation", "starting separation",
)


def _is_initialization_error(error):
    message = str(error).lower()
    return any(text in message for text in _INITIALIZATION_ERRORS)


def frequency_domain_tangents(theta, *, source_root=None, **settings):
    """Actual conditioned SEOBNRv5EHM h[n], dh[5,n] by forward sensitivity.

    Fixed physical frequency and time grids; PARAMETERS is the derivative
    order. Complete-waveform finite differences are never a derivative source.
    Primal values use the production numerical kernels throughout. Tangents
    integrate the physical variational equations and transverse event response
    on native accepted steps. NQC time jets avoid differentiating sparse-spline
    curvature. This is a physical derivative convention, rather than the exact
    derivative of integer minimizers and sampled stopping indices.
    physical_masses preserves original component inputs while derivatives remain
    in PARAMETERS coordinates. Unsupported nonsmooth branches raise.
    """
    from .conditioning_tangent import conditioned_frequency_tangents
    theta = np.asarray(theta)
    physical_masses = settings.pop("physical_masses", None)
    if physical_masses is not None:
        physical_masses = tuple(float(x) for x in physical_masses)
        if len(physical_masses) != 2 or not np.isfinite(physical_masses).all() or not physical_masses[0] >= physical_masses[1] > 0:
            raise ValueError("physical_masses must contain two positive ordered masses")
        coordinates = [np.log(sum(physical_masses)), np.log(physical_masses[0] / physical_masses[1])]
        if not np.array_equal(theta[:2], coordinates):
            raise ValueError("physical_masses do not correspond to theta")
    allowed = dict(rel_anomaly=0.0, conditioning=1, inclination=0.0, phi_ref=0.0, distance=100.0)
    unknown = set(settings) - set(allowed) - {"f_lower", "f_ref", "f_upper", "f_final", "delta_f", "rtol", "atol"}
    if unknown:
        raise ValueError("Unsupported sensitivity waveform settings: " + ", ".join(sorted(unknown)))
    for name, expected in allowed.items():
        if settings.get(name, expected) != expected:
            raise ValueError(f"Unsupported sensitivity waveform setting {name}={settings[name]}")
    f_lower = settings.get("f_lower", 20.0)
    if settings.get("f_ref", f_lower) != f_lower:
        raise ValueError("The sensitivity path requires f_ref=f_lower")
    delta_f, f_upper, f_final = settings["delta_f"], settings.get("f_upper", 1024.0), settings.get("f_final", 2048.0)
    rtol, atol = settings.get("rtol", 1e-11), settings.get("atol", 1e-13)
    if not np.isfinite([delta_f, f_lower, f_upper, f_final, rtol, atol]).all() or min(delta_f, rtol, atol) <= 0 or not 0 < f_lower < f_upper <= f_final:
        raise ValueError("Invalid sensitivity waveform frequency grid or tolerances")
    q = np.exp(theta[1]) if physical_masses is None else physical_masses[0]/physical_masses[1]
    equal_masses = abs(q/(1+q)-1/(1+q)) < 1e-4
    if equal_masses and (abs(theta[2]-theta[3]) < 1e-4 or max(abs(theta[2]), abs(theta[3])) < 1e-4):
        raise NonsmoothBranchError("Production's odd-m equal-mass skip branch is active; the five-parameter sensitivity is unresolved")
    bins = int(np.round(f_final / delta_f))
    nyquist = np.ldexp(1., np.frexp(bins)[1]) * delta_f if bins & (bins - 1) else f_final
    delta_t = 0.5 / nyquist
    # Follow waveform_utils.generate_modes_with_retry so the metric uses the
    # same initialization branch as the production template: retry recognized
    # initialization failures with r_start_min = 15 M, then 20 M.
    for r_start_min in RETRY_R_START_MIN:
        backend = EccentricSensitivity(source_root, physical_masses)
        try:
            eccentric = backend.trajectory(theta, f_lower=f_lower, r_start_min=r_start_min, rtol=rtol, atol=atol)
            break
        except (ValueError, RuntimeError) as error:
            if not _is_initialization_error(error) or r_start_min == RETRY_R_START_MIN[-1]:
                raise
    hp, dhp, _, _, diagnostics = _time_domain_tangents(backend, theta, eccentric, delta_t, f_lower, rtol, atol)
    h, dh, fft_info = conditioned_frequency_tangents(hp, dhp, delta_t, delta_f, diagnostics["epoch"])
    data = np.zeros(int(np.ceil(f_upper / delta_f)) + 1, dtype=complex)
    derivative = np.zeros((5, len(data)), dtype=complex)
    low, high = int(np.ceil(f_lower / delta_f)), min(len(data) - 1, len(h))
    data[low:high], derivative[:, low:high] = h[low:high], dh[:, low:high]
    diagnostics.update(backend.source, parameters=list(PARAMETERS), derivative_method="sensitivity", complete=True, theta=theta.tolist(), conditioning=fft_info, delta_f=delta_f, r_start_min=r_start_min)
    return data, derivative, diagnostics
