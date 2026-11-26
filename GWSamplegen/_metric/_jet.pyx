# cython: language_level=3, boundscheck=False, wraparound=False
"""Compiled Jet arithmetic using NumPy's own complex128 arithmetic loops.

Using the installed NumPy loops preserves its operation order and complex
division convention. Each result allocates one derivative array; intermediate
products use a temporary C buffer rather than temporary Python arrays.
"""
import cmath
import numpy as np
cimport numpy as cnp
cimport cython
from cpython.mem cimport PyMem_Malloc, PyMem_Free


cdef struct Loop:
    cnp.PyUFuncGenericFunction function
    void* context


cdef Loop complex_loop(cnp.ufunc function):
    cdef int i, j
    cdef Loop out
    for i in range(function.ntypes):
        if all(function.types[i * function.nargs + j] == cnp.NPY_CDOUBLE for j in range(function.nargs)):
            out.function = function.functions[i]
            out.context = function.data[i]
            return out
    raise RuntimeError("NumPy has no complex128 arithmetic loop")


cdef Loop add = complex_loop(np.add)
cdef Loop subtract = complex_loop(np.subtract)
cdef Loop multiply = complex_loop(np.multiply)
cdef Loop divide = complex_loop(np.divide)
cdef Loop negative = complex_loop(np.negative)


cdef void apply(Loop operation, char* a, cnp.npy_intp sa, char* b, cnp.npy_intp sb, char* result, Py_ssize_t n):
    cdef char* arguments[3]
    cdef cnp.npy_intp dimensions[1]
    cdef cnp.npy_intp strides[3]
    arguments[0], arguments[1], arguments[2] = a, b, result
    dimensions[0] = n
    strides[0], strides[1], strides[2] = sa, sb, sizeof(cnp.complex128_t)
    operation.function(arguments, dimensions, strides, operation.context)


cdef void negate(char* a, cnp.npy_intp stride, char* result, Py_ssize_t n):
    cdef char* arguments[2]
    cdef cnp.npy_intp dimensions[1]
    cdef cnp.npy_intp strides[2]
    arguments[0], arguments[1] = a, result
    dimensions[0] = n
    strides[0], strides[1] = stride, sizeof(cnp.complex128_t)
    negative.function(arguments, dimensions, strides, negative.context)


@cython.freelist(128)
cdef class Jet:
    __array_priority__ = 1000
    cdef public object value
    cdef public object derivative

    def __init__(self, value, derivative):
        self.value = complex(value)
        self.derivative = np.asarray(derivative, dtype=np.complex128)
        if self.derivative.ndim != 1:
            raise ValueError("Jet derivatives must be a vector")

    @classmethod
    def constant(cls, value, ndim):
        return cls(value, np.zeros(ndim, dtype=np.complex128))

    def _pair(self, other):
        return other if isinstance(other, Jet) else Jet.constant(other, len(self.derivative))

    def __add__(self, other):
        return binary(self, other, 0)

    def __radd__(self, other):
        return binary(self, other, 0)

    def __neg__(self):
        return Jet(-self.value, -self.derivative)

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


cdef Jet binary(Jet a, object other, int operation):
    cdef cnp.ndarray da = a.derivative
    cdef cnp.ndarray db
    cdef bint variable = isinstance(other, Jet)
    cdef object b = (<Jet>other).value if variable else complex(other)
    cdef cnp.complex128_t av = a.value
    cdef cnp.complex128_t bv = b
    cdef cnp.complex128_t zero = 0
    cdef cnp.complex128_t value
    cdef char* bd = <char*>&zero
    cdef cnp.npy_intp bs = 0
    cdef Py_ssize_t n = len(da)
    if variable:
        db = (<Jet>other).derivative
        if len(db) != n:
            raise ValueError("Jet derivative dimensions differ")
        bd, bs = cnp.PyArray_BYTES(db), cnp.PyArray_STRIDE(db, 0)
    cdef Jet out = Jet.__new__(Jet)
    if operation == 0:
        out.value = a.value + b
    elif operation == 1:
        out.value = a.value + (-b)
    elif operation == 2:
        out.value = b + (-a.value)
    elif operation == 3:
        out.value = a.value * b
    elif operation == 4:
        if b == 0:
            raise ZeroDivisionError("Jet division by zero")
        out.value = a.value / b
    else:
        if a.value == 0:
            raise ZeroDivisionError("Jet division by zero")
        out.value = b / a.value
    value = out.value
    out.derivative = np.empty(n, dtype=np.complex128)
    cdef cnp.ndarray result = out.derivative
    cdef char* ad = cnp.PyArray_BYTES(da)
    cdef char* rd = cnp.PyArray_BYTES(result)
    cdef cnp.npy_intp sa = cnp.PyArray_STRIDE(da, 0)
    cdef char* temporary
    if operation == 0:
        apply(add, ad, sa, bd, bs, rd, n)
        return out
    temporary = <char*>PyMem_Malloc(max(n, 1) * sizeof(cnp.complex128_t))
    if temporary == NULL:
        raise MemoryError()
    try:
        if operation == 1:
            negate(bd, bs, temporary, n)
            apply(add, ad, sa, temporary, sizeof(cnp.complex128_t), rd, n)
        elif operation == 2:
            negate(ad, sa, temporary, n)
            apply(add, bd, bs, temporary, sizeof(cnp.complex128_t), rd, n)
        elif operation == 3:
            apply(multiply, ad, sa, <char*>&bv, 0, rd, n)
            apply(multiply, <char*>&av, 0, bd, bs, temporary, n)
            apply(add, rd, sizeof(cnp.complex128_t), temporary, sizeof(cnp.complex128_t), rd, n)
        elif operation == 4:
            apply(multiply, <char*>&value, 0, bd, bs, temporary, n)
            apply(subtract, ad, sa, temporary, sizeof(cnp.complex128_t), rd, n)
            apply(divide, rd, sizeof(cnp.complex128_t), <char*>&bv, 0, rd, n)
        else:
            apply(multiply, <char*>&value, 0, ad, sa, temporary, n)
            apply(subtract, bd, bs, temporary, sizeof(cnp.complex128_t), rd, n)
            apply(divide, rd, sizeof(cnp.complex128_t), <char*>&av, 0, rd, n)
    finally:
        PyMem_Free(temporary)
    return out
