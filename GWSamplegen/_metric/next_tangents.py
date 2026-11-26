"""Next analytic components for pinned pyseobnr v0.3.6.

Requires the unchanged keplerian_tangent.py from the first milestone.
This is NOT a complete radiation-reaction or waveform tangent implementation.
"""
import ast
from functools import cache
from . import checked_text
import math
import re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .keplerian_tangent import Dual, MATH, FLAGS, _extract_assignments

H_PATH = 'pyseobnr/eob/hamiltonian/Ham_align_a6_apm_AP15_DP23_gaugeL_Tay_C.pyx'
FIT_PATH = 'pyseobnr/eob/fits/fits_Hamiltonian.py'
RR_PATH = 'pyseobnr/eob/waveform/RRforce_NS_v5EHM_v1_flags/_implementation.pyx'
HASHES = {H_PATH: 'c3ff0bbdf7f4fc1a7cddb435dbfd85fddbd101aef221e5727ebe9e668fc0569e', FIT_PATH: '0233e5dd1cb74df87e6a5a67598a78985c843a71bf24cedbec5b339946565dc3', RR_PATH: '0f39d35df25ac0923c9843c27740eab52be358086ee785928aac702f7fe62c5f'}
H_INPUTS = ('r', 'phi', 'prstar', 'pphi', 'ln_q', 'chi1z', 'chi2z')
H_OUTPUTS = ('dHdr', 'dHdphi', 'dHdprstar', 'dHdpphi', 'H', 'xi')
RR_INPUTS = ('e', 'z', 'x', 'nu')
RR_OUTPUTS = ('radial', 'azimuthal')


@cache
def checked_source(root, relative):
    return checked_text(Path(root) / relative, HASHES[relative])


def unpack(values, count):
    primal = np.array([x.value if isinstance(x, Dual) else x for x in values], dtype=float)
    jacobian = np.array([x.derivative if isinstance(x, Dual) else np.zeros(count) for x in values], dtype=float)
    if not np.all(np.isfinite(primal)) or not np.all(np.isfinite(jacobian)):
        raise ValueError('Nonfinite analytic result')
    return primal, jacobian


def seeded(values, count):
    values = np.asarray(values, dtype=float)
    if values.shape != (count,) or not np.all(np.isfinite(values)):
        raise ValueError(f'Expected {count} finite inputs')
    return [Dual(value, row) for value, row in zip(values, np.eye(count))]


def extract_body(source, name):
    """Translate the two hash-pinned Cython bodies without altering algebra."""
    lines = source.splitlines()
    if name == 'dynamics':
        start = next(i for i, line in enumerate(lines) if line.startswith('    cpdef Hamiltonian_C_dynamics_return_t dynamics(')) + 1
        end = next(i for i in range(start, len(lines)) if lines[i].startswith('    cpdef '))
        indent = 8
    else:
        signature = next(i for i, line in enumerate(lines) if line.startswith('cpdef (double, double) evaluate_H('))
        start = next(i for i in range(signature, len(lines)) if lines[i] == '):') + 1
        end = next(i for i in range(start, len(lines)) if lines[i].startswith('cdef class '))
        indent = 4
    body = []
    for line in lines[start:end]:
        if line.startswith('@'):
            continue
        if re.match(r'\s*cdef double\s+', line):
            if '=' not in line:
                continue
            line = re.sub(r'cdef double\s+', '', line)
        body.append(line[indent:] if line.startswith(' '*indent) else line)
    return '\n'.join(body)


def _value(x):
    return x.value if isinstance(x, Dual) else x


class _ScalarComparisons(ast.NodeTransformer):
    def visit_Compare(self, node):
        node.left = ast.Call(func=ast.Name(id='_value', ctx=ast.Load()), args=[node.left], keywords=[])
        node.comparators = [ast.Call(func=ast.Name(id='_value', ctx=ast.Load()), args=[part], keywords=[]) for part in node.comparators]
        return node


class HamiltonianTangent:
    def __init__(self, source_root):
        source = checked_source(source_root, H_PATH)
        fit_source = checked_source(source_root, FIT_PATH)
        tree = ast.parse(fit_source)
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('a6_NS', 'dSO')]
        if len(definitions) != 2:
            raise ValueError('Missing calibration definitions')
        for node in definitions:
            node.decorator_list = []
        namespace = {'np': np, '__builtins__': {}}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<pinned_calibration>', 'exec'), namespace)
        self.a6, self.dSO = namespace['a6_NS'], namespace['dSO']
        body = extract_body(source, 'dynamics')
        energy = extract_body(source, 'evaluate_H')
        code = 'def evaluate_H(q,p,chi_1,chi_2,m_1,m_2,M,nu,X_1,X_2,a6,dSO):\n' + '\n'.join('    '+line for line in energy.splitlines())
        code += '\ndef evaluate(self,q,p,chi_1,chi_2,m_1,m_2):\n' + '\n'.join('    '+line for line in body.splitlines())
        tree = ast.fix_missing_locations(_ScalarComparisons().visit(ast.parse(code)))
        namespace = {'log': MATH.log, 'sqrt': MATH.sqrt, '_value': _value, 'ValueError': ValueError, '__builtins__': {}}
        exec(compile(tree, '<pinned_hamiltonian_dynamics>', 'exec'), namespace)
        self.function = namespace['evaluate']

    def evaluate(self, values):
        """Return dynamics(6), derivative(6,7) in H_INPUTS order.

        Includes physical mass-ratio/spin dependence of a6 and dSO. ln_M is
        absent because these are dimensionless, fixed-state dynamics.
        """
        r, phi, pr, pphi, kappa, chi1, chi2 = seeded(values, 7)
        if r.value <= 0 or kappa.value < 0 or max(abs(chi1.value), abs(chi2.value)) > 1:
            raise ValueError('Invalid Hamiltonian coordinates')
        qratio = Dual(math.exp(kappa.value), math.exp(kappa.value)*kappa.derivative)
        m1, m2 = qratio/(1+qratio), 1/(1+qratio)
        M = m1+m2
        nu = m1*m2/M**2
        X1, X2 = m1/M, m2/M
        nu_fit = qratio/(1+qratio)**2
        calibration = SimpleNamespace(a6=self.a6(nu_fit), dSO=self.dSO(nu_fit, m1*chi1+m2*chi2, m1*chi1-m2*chi2))
        parameters = SimpleNamespace(M=M, nu=nu, X_1=X1, X_2=X2)
        state = SimpleNamespace(EOBpars=SimpleNamespace(c_coeffs=calibration, p_params=parameters))
        output = self.function(state, (r, phi), (pr, pphi), chi1, chi2, m1, m2)
        return unpack(output, 7)

    def conservative_rhs(self, values):
        """Four-state Hamiltonian RHS only, excluding radiation reaction."""
        value, jacobian = self.evaluate(values)
        d = [Dual(v, row) for v, row in zip(value, jacobian)]
        return unpack([d[5]*d[2], d[3], -d[5]*d[0], -d[1]], 7)


class RRCorrectionTangent:
    def __init__(self, source_root):
        self.code = _extract_assignments(checked_source(source_root, RR_PATH))

    def evaluate(self, values, flags=None):
        """Return C_r,C_phi and their (2,4) Jacobian, NOT the full RR force."""
        variables = seeded(values, 4)
        e, z, x, nu = variables
        if not 0 <= e.value < 1 or x.value <= 0 or not 0 < nu.value <= 0.25:
            raise ValueError('Invalid RR correction inputs')
        flags = dict.fromkeys(FLAGS, 1) if flags is None else dict(flags)
        if set(flags) != set(FLAGS) or any(v not in (0, 1) for v in flags.values()):
            raise ValueError('Supply all five PN flags as 0 or 1')
        state = SimpleNamespace()
        env = dict(zip(RR_INPUTS, variables))
        env.update(flags, self=state, cmath=MATH, M_EULER_GAMA=0.5772156649015329)
        exec(self.code, {'__builtins__': {}}, env)
        return unpack([state.FrCorrMultParser, state.FphiCorrMultParser], 4)


def rr_force_partials(values):
    """RR algebra only. Inputs (prstar,pphi,flux,nu,omega,C_r,C_phi).

    flux denotes compute_flux_ecc BEFORE its division by nu. Full RR requires
    the upstream derivative of this flux, including its nu*H argument.
    """
    pr, pphi, flux, nu, omega, Cr, Cphi = seeded(values, 7)
    if pphi.value == 0 or nu.value <= 0 or omega.value <= 0:
        raise ValueError('Singular RR algebra inputs')
    Q = flux / (nu*omega)
    return unpack([-pr/pphi*Q*Cr, -Q*Cphi], 7)
