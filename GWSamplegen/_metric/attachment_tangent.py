"""Local time jets of the variational equations at production attachment.

No waveform parameter differences are used. The short auxiliary integrations
start on the production trajectories and evaluate their physical time and
parameter response; production waveform values remain in the native pipeline.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from .flux_tangent import Jet
from .nqc_tangent import _amp_phase_tangent, _nqc_basis


TIME_STEP = .05


def radius_time_tangent(partials, raw, derivative, radius, d_radius, near=None):
    """Implicit transverse radius response on a native accepted-step bracket."""
    candidates = np.flatnonzero((raw[:-1, 1] >= radius) & (raw[1:, 1] <= radius))
    if not len(candidates):
        raise RuntimeError("No native accepted-step bracket for the radius response")
    index = candidates[-1] if near is None else candidates[np.argmin(abs(raw[candidates, 0]-near))]
    state = raw[index, 1:]
    rate, _, _ = partials(state)
    fixed = derivative[index, 1:]-rate[:, None]*derivative[index, 0]
    n, p = fixed.shape
    def rhs(time, augmented):
        rate, jacobian, explicit = partials(augmented[:n])
        return np.r_[rate, (jacobian@augmented[n:].reshape(n, p)+explicit).ravel()]
    def event(time, augmented):
        return augmented[0]-radius
    duration = raw[index+1, 0]-raw[index, 0]
    result = solve_ivp(rhs, (0., duration*1.001), np.r_[state, fixed.ravel()], events=event, method="DOP853", rtol=1e-12, atol=1e-14, max_step=min(.25, duration))
    if not result.success or len(result.y_events[0]) != 1:
        raise RuntimeError("No unique transverse radius response in the native terminal step")
    root = result.y_events[0][0]
    rate, _, _ = partials(root[:n])
    if abs(rate[0]) < 1e-12:
        raise RuntimeError("Tangential radius response")
    return (np.asarray(d_radius)-root[n:].reshape(n, p)[0])/rate[0]


def local_flow(partials, state, tangent, step):
    n, p = tangent.shape
    initial = np.r_[state, tangent.ravel()]
    def rhs(time, augmented):
        rate, jacobian, explicit = partials(augmented[:n])
        return np.r_[rate, (jacobian @ augmented[n:].reshape(n, p) + explicit).ravel()]
    samples = np.empty((5, len(initial)))
    samples[2] = initial
    for sign, indices in ((-1., (1, 0)), (1., (3, 4))):
        result = solve_ivp(rhs, (0., sign*2*step), initial, t_eval=sign*np.array([step, 2*step]), method="DOP853", rtol=1e-12, atol=1e-14, max_step=step)
        if not result.success:
            raise RuntimeError("Attachment variational integration failed: " + result.message)
        samples[list(indices)] = result.y.T
    return samples[:, :n], samples[:, n:].reshape(5, n, p)


def flow_to(partials, state, tangent, duration):
    if duration == 0:
        return state, tangent
    n, p = tangent.shape
    def rhs(time, augmented):
        rate, jacobian, explicit = partials(augmented[:n])
        return np.r_[rate, (jacobian @ augmented[n:].reshape(n, p)+explicit).ravel()]
    result = solve_ivp(rhs, (0., duration), np.r_[state, tangent.ravel()], method="DOP853", rtol=1e-12, atol=1e-14, max_step=min(.5, abs(duration)))
    if not result.success:
        raise RuntimeError("Production-step attachment replay failed: " + result.message)
    return result.y[:n, -1], result.y[n:, -1].reshape(n, p)


def _center(times, states, tangents, dtime, target, clock, partials):
    index = int(np.argmin(abs(times-target)))
    sl = slice(max(0, index-5), min(len(times), index+5))
    x, y, dy = times[sl], states[sl], tangents[sl]
    rates = np.array([partials(row)[0] for row in y])
    transported = dy + rates[:, :, None]*(np.asarray(clock)[None, None, :] - dtime[sl, None, :])
    return CubicSpline(x, y)(target), CubicSpline(x, transported)(target)


def time_jet(value, derivative, step):
    weights = np.array([[0., 0., 1., 0., 0.], [1., -8., 0., 8., -1.], [-1., 16., -30., 16., -1.]])
    weights[1] /= 12*step
    weights[2] /= 12*step**2
    return weights @ value, derivative @ weights.T


def attachment_responses(backend, qc, inspiral, theta, full, d_full, background, aligned, modes, step=None, eccentric=None):
    step = TIME_STEP if step is None else step
    attach, d_attach = aligned["times"][-1], aligned["d_times"][-1]
    def ecc_partials(state):
        return backend.partials(0., state, theta)
    def qc_partials(state):
        value, jacobian = qc.evaluate(np.r_[state, theta[1:4]])
        explicit = np.zeros((4, 5))
        explicit[:, 1:4] = jacobian[:, 4:]
        return value, jacobian[:, :4], explicit
    responses, samples = {}, {}
    for shift in sorted({-10. if mode == (5, 5) else 0. for mode in modes}):
        center = min(max(attach+shift, full[0, 0]), full[-1, 0])
        if eccentric is None:
            state, tangent = _center(full[:, 0], full[:, 1:7], d_full[:, 1:7], d_full[:, 0], center, d_attach, ecc_partials)
        else:
            raw, derivative = eccentric["raw"], eccentric["d_raw"]
            index = max(0, int(np.searchsorted(raw[:, 0], center)-1))
            state = raw[index, 1:7].copy()
            tangent = derivative[index, 1:] + ecc_partials(state)[0][:, None]*(d_attach-derivative[index, 0])
            state[1] -= raw[0, 2]-full[0, 2]
            tangent[1] -= derivative[0, 2]-eccentric["d_low"][0, 2]
            state, tangent = flow_to(ecc_partials, state, tangent, center-raw[index, 0])
        states, tangents = local_flow(ecc_partials, state, tangent, step)
        times = center + np.arange(-2, 3)*step
        dynamic, d_dynamic = backend.dynamics(theta, times, states, tangents, np.broadcast_to(d_attach, (5, 5)), total_sensitivities=True)
        qt = center-aligned["times"][0]+aligned["times"][2]
        dqt = d_attach-aligned["d_times"][0]+aligned["d_times"][2]
        Q, dQ = background["qc"], background["d_qc"]
        if "qc_raw" in background:
            raw, derivative = background["qc_raw"], background["d_qc_raw"]
            index = max(0, int(np.searchsorted(raw[:, 0], qt)-1))
            state = raw[index, 1:5].copy()
            tangent = derivative[index, 1:5]+qc_partials(state)[0][:, None]*(dqt-derivative[index, 0])
            state, tangent = flow_to(qc_partials, state, tangent, qt-raw[index, 0])
        else:
            state, tangent = _center(Q[:, 0], Q[:, 1:5], dQ[:, 1:5], dQ[:, 0], qt, dqt, qc_partials)
        qstates, qtangents = local_flow(qc_partials, state, tangent, step)
        omega, domega = [], []
        for state, tangent in zip(qstates, qtangents):
            values, jacobian = qc.H.evaluate(np.r_[state, theta[1:4]])
            omega.append(values[3])
            domega.append(jacobian[3] @ np.vstack([tangent, np.eye(5)[1:4]]))
        omega, domega = np.array(omega), np.array(domega)
        basis, dbasis = _nqc_basis(qstates[:, 0], qstates[:, 2], omega, qtangents[:, 0].T, qtangents[:, 2].T, domega.T)
        pjets = [time_jet(basis[j], dbasis[j], step) for j in (3, 4)]
        P = -np.stack([v[0][1:3] for v in pjets], axis=1)
        dP = -np.stack([v[1][:, 1:3] for v in pjets], axis=2)
        for mode in modes:
            if (-10. if mode == (5, 5) else 0.) != shift:
                continue
            h, dh = [], []
            for row, tangent in zip(dynamic[:, 1:], d_dynamic[:, 1:]):
                value, _, _ = inspiral._mode([Jet(v, d) for v, d in zip(row, tangent)], *mode)
                h.append(value.value)
                dh.append(value.derivative)
            h, dh = np.array(h), np.array(dh).T
            amp, damp, phase, dphase = _amp_phase_tangent(h, dh)
            ampjet, dampjet = time_jet(amp, damp, step)
            phasejet, dphasejet = time_jet(phase, dphase, step)
            qjets = [time_jet(basis[j]*amp, dbasis[j]*amp[None, :]+basis[j][None, :]*damp, step) for j in range(3)]
            responses[mode] = dict(Q=np.stack([v[0] for v in qjets], axis=1), dQ=np.stack([v[1] for v in qjets], axis=2), amp=ampjet, damp=dampjet, phase=phasejet, dphase=dphasejet, P=P, dP=dP)
            samples[mode] = dict(h=h, dh=dh, r=qstates[:, 0], dr=qtangents[:, 0].T, pr=qstates[:, 2], dpr=qtangents[:, 2].T, omega=omega, domega=domega.T, step=step)
    return responses, samples


def corrected_attachment_responses(samples, coefficients, derivatives):
    from .nqc_tangent import apply_nqc_corrections_tangent
    result = {}
    for mode, values in samples.items():
        h, dh, _, _ = apply_nqc_corrections_tangent({mode:values["h"]}, {mode:values["dh"]}, coefficients, derivatives, values["r"], values["dr"], values["pr"], values["dpr"], values["omega"], values["domega"])
        amp, damp, phase, dphase = _amp_phase_tangent(h[mode], dh[mode])
        _, da = time_jet(amp, damp, values["step"])
        _, dp = time_jet(phase, dphase, values["step"])
        result[mode] = dict(amp=da[:, 0], damp=da[:, 1], phi=dp[:, 0], omega=dp[:, 1], damp2=da[:, 2], omegadot=dp[:, 2])
    return result
