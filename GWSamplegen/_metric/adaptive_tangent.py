"""Differentiate GSL rk8pd steps and its production error controller.

Sensitivities here are total derivatives at moving accepted nodes. A trial
step of length h has S' = F_y S + F_theta + F h_theta/h. This is the tangent
of the Runge--Kutta tableau itself, including its embedded error estimate.
Rejected trials are differentiated too; their state is then discarded.
"""
import ctypes as ct

import numpy as np


class NonsmoothBranchError(RuntimeError):
    """The selected numerical branch does not have a resolved local tangent."""


_Vector = ct.POINTER(ct.c_double)
_Callback = ct.CFUNCTYPE(ct.c_int, ct.c_double, _Vector, _Vector, ct.c_void_p)


class _System(ct.Structure):
    _fields_ = [("function", _Callback), ("jacobian", ct.c_void_p), ("dimension", ct.c_size_t), ("params", ct.c_void_p)]


def _gsl():
    # Resolve the very library loaded by pygsl_lite, rather than another GSL.
    # Its step.apply wrapper allocates yerr as float32 for a double* output.
    import pygsl_lite._odeiv2
    lib = ct.CDLL(pygsl_lite._odeiv2.__file__)
    lib.gsl_set_error_handler_off()
    lib.gsl_odeiv2_step_alloc.argtypes = [ct.c_void_p, ct.c_size_t]
    lib.gsl_odeiv2_step_alloc.restype = ct.c_void_p
    lib.gsl_odeiv2_step_free.argtypes = [ct.c_void_p]
    lib.gsl_odeiv2_step_apply.argtypes = [ct.c_void_p, ct.c_double, ct.c_double, _Vector, _Vector, _Vector, _Vector, ct.POINTER(_System)]
    lib.gsl_odeiv2_control_standard_new.argtypes = [ct.c_double] * 4
    lib.gsl_odeiv2_control_standard_new.restype = ct.c_void_p
    lib.gsl_odeiv2_control_free.argtypes = [ct.c_void_p]
    lib.gsl_odeiv2_control_hadjust.argtypes = [ct.c_void_p, ct.c_void_p, _Vector, _Vector, _Vector, _Vector]
    lib.gsl_odeiv2_step_order.argtypes = [ct.c_void_p]
    lib.gsl_odeiv2_step_order.restype = ct.c_uint
    return lib


def _pointer(array):
    return array.ctypes.data_as(_Vector)


class RK8PDSensitivity:
    """Production control_y_new(atol,rtol), with optional controller derivatives.

    The RHS must be autonomous. partials(y) -> F, F_y, F_theta; an optional
    compiled primal_rhs(y) keeps primal roundoff identical to production.
    Parameter order is the column order of the supplied initial sensitivity.
    With differentiate_mesh=False, the native controller still chooses every
    primal step; sensitivities solve the physical variational equations with
    each selected step held fixed. True retains the discrete controller JVP.
    """

    def __init__(self, partials, initial, sensitivity, *, primal_rhs=None, rtol=1e-11, atol=1e-12, h0=1.0, differentiate_mesh=True):
        self.partials, self.primal_rhs = partials, primal_rhs
        self.differentiate_mesh = differentiate_mesh
        self.y = np.asarray(initial, dtype=float).copy()
        self.S = np.asarray(sensitivity, dtype=float).copy()
        self.n, self.p = self.S.shape
        if self.y.shape != (self.n,) or min(rtol, atol) <= 0 or h0 == 0:
            raise ValueError("Invalid adaptive sensitivity initial data")
        self.rtol, self.atol = rtol, atol
        self.t, self.dt = 0.0, np.zeros(self.p)
        self.h, self.dh = h0, np.zeros(self.p)
        self.accepted = self.rejected = 0
        self.lib = _gsl()
        self.gsl_version = ct.c_char_p.in_dll(self.lib, "gsl_version").value.decode()
        if self.gsl_version != "2.7":
            raise RuntimeError("The audited adaptive controller requires GSL 2.7")
        kind = ct.c_void_p.in_dll(self.lib, "gsl_odeiv2_step_rk8pd")
        self.size = self.n * (self.p + 1)
        self.step = self.lib.gsl_odeiv2_step_alloc(kind, self.size)
        self.control_step = self.lib.gsl_odeiv2_step_alloc(kind, self.n)
        self.control = self.lib.gsl_odeiv2_control_standard_new(atol, rtol, 1.0, 1.0)
        self.order = self.lib.gsl_odeiv2_step_order(self.step)
        self.callback_error = None
        self.callback = _Callback(self._callback)
        self.system = _System(self.callback, None, self.size, None)
        self.last_controller = None

    def close(self):
        if getattr(self, "step", None):
            self.lib.gsl_odeiv2_step_free(self.step)
            self.lib.gsl_odeiv2_step_free(self.control_step)
            self.lib.gsl_odeiv2_control_free(self.control)
            self.step = None

    def __del__(self):
        self.close()

    def _evaluate(self, y):
        F, A, B = self.partials(y)
        if self.primal_rhs is not None:
            F = self.primal_rhs(y)
        return np.asarray(F), np.asarray(A), np.asarray(B)

    def _augmented(self, z):
        y, S = z[:self.n], z[self.n:].reshape(self.n, self.p)
        F, A, B = self._evaluate(y)
        dF = A @ S + B + F[:, None] * (self.dh / self.h)
        return np.r_[F, dF.ravel()]

    def _callback(self, time, state, output, context):
        try:
            z = np.ctypeslib.as_array(state, shape=(self.size,))
            np.ctypeslib.as_array(output, shape=(self.size,))[:] = self._augmented(z)
            return 0
        except Exception as error:
            self.callback_error = error
            return 1

    def _controller(self, y, S, error, d_error, F, dF):
        denominator = self.atol + self.rtol * (abs(y) + abs(self.h * F))
        ratios = abs(error) / denominator
        index = int(np.argmax(ratios))
        ratio = ratios[index]
        if not self.differentiate_mesh:
            h = ct.c_double(self.h)
            decision = self.lib.gsl_odeiv2_control_hadjust(self.control, self.control_step, _pointer(y), _pointer(error), _pointer(F), ct.byref(h))
            self.last_controller = dict(component=index, ratio=float(ratio), decision=decision)
            return decision, h.value, np.zeros(self.p)
        if np.count_nonzero(np.isclose(ratios, ratio, rtol=1e-10, atol=0)) > 1:
            raise NonsmoothBranchError("GSL error controller has tied limiting components")
        if min(abs(ratio - 0.5), abs(ratio - 1.1)) < 1e-9:
            raise NonsmoothBranchError("GSL error controller is at an accept/resize boundary")
        d_denominator = self.rtol * (np.sign(y)[:, None] * S + np.sign(self.h * F)[:, None] * (F[:, None] * self.dh + self.h * dF))
        d_ratio = (np.sign(error[index]) * d_error[index] - ratio * d_denominator[index]) / denominator[index]
        factor, d_factor = 1.0, np.zeros(self.p)
        if ratio > 1.1:
            exponent = -1 / self.order
            factor = 0.9 * ratio**exponent
            if factor < 0.2:
                factor = 0.2
            else:
                d_factor = factor * exponent / ratio * d_ratio
        elif ratio < 0.5:
            exponent = -1 / (self.order + 1)
            factor = 5.0 if ratio == 0 else 0.9 * ratio**exponent
            if factor >= 5.0:
                factor = 5.0
            elif factor <= 1.0:
                factor = 1.0
            else:
                d_factor = factor * exponent / ratio * d_ratio
        h = ct.c_double(self.h)
        decision = self.lib.gsl_odeiv2_control_hadjust(self.control, self.control_step, _pointer(y), _pointer(error), _pointer(F), ct.byref(h))
        expected = self.h * factor
        if not np.isclose(h.value, expected, rtol=2e-14, atol=0):
            raise RuntimeError("GSL controller algebra differs from the audited formula")
        self.last_controller = dict(component=index, ratio=float(ratio), decision=decision)
        return decision, h.value, factor * self.dh + self.h * d_factor

    def advance(self):
        """Take one accepted step, propagating all rejected trial controllers."""
        self.callback_error = None
        if not self.differentiate_mesh:
            self.dh[:] = 0.
        while True:
            z = np.r_[self.y, self.S.ravel()]
            error, out = np.empty(self.size), np.empty(self.size)
            initial_rate = self._augmented(z)
            status = self.lib.gsl_odeiv2_step_apply(self.step, self.t, self.h, _pointer(z), _pointer(error), _pointer(initial_rate), _pointer(out), ct.byref(self.system))
            if self.callback_error is not None:
                raise self.callback_error
            if status != 0 or not np.isfinite(z).all():
                raise RuntimeError(f"GSL sensitivity step failed with status {status} at t={self.t}")
            y, S = z[:self.n], z[self.n:].reshape(self.n, self.p)
            F, A, B = self._evaluate(y)
            decision, h_new, dh_new = self._controller(y, S, error[:self.n].copy(), error[self.n:].reshape(self.n, self.p), F, A @ S + B)
            if decision == -1:
                self.h, self.dh = h_new, dh_new
                self.rejected += 1
                if self.rejected > 10000 or abs(self.h) < 1e-12:
                    raise RuntimeError("GSL sensitivity step controller stalled")
                continue
            self.t += self.h
            self.dt += self.dh
            self.y, self.S = y.copy(), S.copy()
            self.h, self.dh = h_new, dh_new
            self.accepted += 1
            return self.t, self.y.copy(), self.dt.copy(), self.S.copy()
