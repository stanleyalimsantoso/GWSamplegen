# cython: language_level=3, boundscheck=False, wraparound=False
"""The real Dual arithmetic in keplerian_tangent, compiled without fast-math."""
import math
import numpy as np
cimport numpy as cnp
cimport cython


@cython.freelist(128)
cdef class Dual:
    cdef public double value
    cdef public object derivative

    def __init__(self, value, derivative):
        self.value = float(value)
        self.derivative = np.asarray(derivative, dtype=float)
        if self.derivative.ndim != 1:
            raise ValueError("Dual derivatives must be a vector")

    def _pair(self, other):
        return other if isinstance(other, Dual) else Dual(other, np.zeros_like(self.derivative))

    def __add__(self, other):
        return binary(self, other, 0)

    def __radd__(self, other):
        return binary(self, other, 0)

    def __neg__(self):
        cdef cnp.ndarray[double, ndim=1] d = self.derivative
        cdef Dual out = empty_dual(-self.value, len(d))
        cdef cnp.ndarray[double, ndim=1] result = out.derivative
        cdef Py_ssize_t i
        for i in range(len(d)):
            result[i] = -d[i]
        return out

    def __sub__(self, other):
        return binary(self, other, 1)

    def __rsub__(self, other):
        return binary(self, other, 2)

    def __mul__(self, other):
        return binary(self, other, 3)

    def __rmul__(self, other):
        return binary(self, other, 3)

    def __truediv__(self, other):
        return binary(self, other, 4)

    def __rtruediv__(self, other):
        return binary(self, other, 5)

    def __pow__(self, exponent, modulo=None):
        if isinstance(exponent, Dual):
            raise TypeError("This pinned kernel only needs constant exponents")
        exponent = float(exponent)
        cdef double slope = 0.0 if exponent == 0 else exponent * math.pow(self.value, exponent - 1)
        cdef cnp.ndarray[double, ndim=1] d = self.derivative
        cdef Dual out = empty_dual(math.pow(self.value, exponent), len(d))
        cdef cnp.ndarray[double, ndim=1] result = out.derivative
        cdef Py_ssize_t i
        for i in range(len(d)):
            result[i] = slope * d[i]
        return out


cdef Dual empty_dual(double value, Py_ssize_t n):
    cdef Dual out = Dual.__new__(Dual)
    out.value = value
    out.derivative = np.empty(n, dtype=float)
    return out


cdef Dual binary(Dual a, object other, int operation):
    cdef cnp.ndarray[double, ndim=1] da = a.derivative
    cdef cnp.ndarray[double, ndim=1] db
    cdef bint variable = isinstance(other, Dual)
    cdef double b = (<Dual>other).value if variable else float(other)
    cdef double av = a.value
    cdef double value, bd
    cdef Py_ssize_t i, n = len(da)
    if variable:
        db = (<Dual>other).derivative
        if len(db) != n:
            raise ValueError("Dual derivative dimensions differ")
    if operation == 0:
        value = av + b
    elif operation == 1:
        value = av + (-b)
    elif operation == 2:
        value = b + (-av)
    elif operation == 3:
        value = av * b
    elif operation == 4:
        value = av / b
    else:
        value = b / av
    cdef Dual out = empty_dual(value, n)
    cdef cnp.ndarray[double, ndim=1] result = out.derivative
    for i in range(n):
        bd = db[i] if variable else 0.0
        if operation == 0:
            result[i] = da[i] + bd
        elif operation == 1:
            result[i] = da[i] + (-bd)
        elif operation == 2:
            result[i] = bd + (-da[i])
        elif operation == 3:
            result[i] = da[i] * b + av * bd
        elif operation == 4:
            result[i] = (da[i] - value * bd) / b
        else:
            result[i] = (bd - value * da[i]) / av
    return out
