"""Stage 10: physical-units / polarization / fixed-grid / FFT tangent utilities.

Target: pyseobnr v0.3.6, commit bbc6c0b6c1d0377cab3642e575246a51aa9bb36e.

This block begins with the dimensionless IMR modes and their total node
sensitivities returned by the validated Stage-9 merger-ringdown block.  It
implements the exact algebra used by GenerateWaveform.generate_td_modes and
GenerateWaveform.generate_td_polarizations, then linear fixed-grid operations
needed for a metric-ready Fourier waveform.

The EHM model's final frame-invariant-amplitude time-origin choice changes only
the time origin/epoch, not the stored mode samples.  Since Stage 11 explicitly
projects the time direction out of the metric, Stage 10 treats that constant
translation as a gauge.  A caller may still supply a primal time shift for
metadata/alignment; its derivative need not be retained in the intrinsic
metric tangent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping
import numpy as np

PINNED_VERSION = "0.3.6"
PINNED_COMMIT = "bbc6c0b6c1d0377cab3642e575246a51aa9bb36e"


class Stage10Error(RuntimeError):
    pass


@dataclass
class Stage10Diagnostics:
    nonsmooth: list[str] = field(default_factory=list)
    input_length: int | None = None
    output_length: int | None = None
    resampled_length: int | None = None
    delta_f: float | None = None


def _as_tangent(x, npar, name):
    x = np.asarray(x, dtype=float)
    if x.shape != (npar,):
        raise ValueError(f"{name} must have shape ({npar},)")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains non-finite values")
    return x



def production_ehm_time_shift(t_geom, modes, delta_T_geom):
    """Return the exact v0.3.6 EHM final time-origin shift (primal only).

    This calls the installed production helpers used by SEOBNRv5EHM after
    compute_IMR_modes.  Its parameter derivative is an extrinsic time gauge and
    is intentionally left for the Stage-11 time projection.
    """
    from scipy.signal import find_peaks
    from pyseobnr.eob.utils.waveform_ops import frame_inv_amp
    from pyseobnr.eob.utils.utils import estimate_time_max_amplitude
    t = np.asarray(t_geom, dtype=float)
    amp = frame_inv_amp(modes, ell_max=max(k[0] for k in modes))
    return float(estimate_time_max_amplitude(
        time=t, amplitude=amp, delta_t=float(delta_T_geom), precision=0.001,
        peak_time_method=lambda a: int(find_peaks(a, height=np.max(a * 0.1))[0][-1]),
    ))


def shift_time_origin_tangent(t, dtime, shift, dshift=None):
    """Apply a constant time translation and, optionally, its tangent.

    For the metric one may set dshift=0 as a gauge choice because Stage 11
    projects the time-translation nuisance direction exactly.
    """
    t=np.asarray(t,float); dt=np.asarray(dtime,float)
    if dt.ndim!=2 or dt.shape[1]!=len(t): raise ValueError("expected t(n), dtime(p,n)")
    if dshift is None: ds=np.zeros(dt.shape[0])
    else: ds=_as_tangent(dshift,dt.shape[0],"dshift")
    return t-float(shift), dt-ds[:,None]

def physicalize_modes_tangent(
    t_geom,
    dtime_geom,
    modes,
    dmodes,
    total_mass_msun,
    dtotal_mass_msun,
    distance_mpc,
    ddistance_mpc=None,
    *,
    swap_masses=False,
    add_negative_m=True,
):
    """Convert dimensionless EOB modes to physical units and LAL convention.

    This is the tangent of pyseobnr GenerateWaveform.generate_td_modes lines
    ``times *= Mtot*MTSUN_SI`` and
    ``fac = -Mtot*MRSUN_SI/(distance*Mpc)``.

    dtime_geom and each dmodes[mode] are total derivatives of the stored nodes,
    shaped (n_parameter,n_sample).  The mass derivative here is the *explicit*
    physical scaling; any implicit mass dependence of the dimensionless model
    must already be present in dtime_geom/dmodes.
    """
    import lal

    t = np.asarray(t_geom, dtype=float)
    dt = np.asarray(dtime_geom, dtype=float)
    if t.ndim != 1 or dt.ndim != 2 or dt.shape[1] != len(t):
        raise ValueError("expected t(n), dtime(p,n)")
    npar = dt.shape[0]
    dM = _as_tangent(dtotal_mass_msun, npar, "dtotal_mass_msun")
    if ddistance_mpc is None:
        dD = np.zeros(npar)
    else:
        dD = _as_tangent(ddistance_mpc, npar, "ddistance_mpc")
    M = float(total_mass_msun)
    D = float(distance_mpc)
    if not (np.isfinite(M) and M > 0 and np.isfinite(D) and D > 0):
        raise ValueError("positive finite total mass and distance required")

    Mpc_to_meters = lal.PC_SI * 1e6
    time_scale = M * lal.MTSUN_SI
    t_phys = time_scale * t
    dt_phys = time_scale * dt + lal.MTSUN_SI * dM[:, None] * t[None, :]

    fac = -M * lal.MRSUN_SI / (D * Mpc_to_meters)
    dfac = fac * (dM / M - dD / D)

    out = {}
    dout = {}
    for mode, h0 in modes.items():
        h = np.asarray(h0, dtype=complex)
        dh = np.asarray(dmodes[mode], dtype=complex)
        if h.shape != t.shape or dh.shape != (npar, len(t)):
            raise ValueError(f"bad mode/tangent shape for {mode}")
        ell, emm = mode
        hp = fac * h
        dhp = fac * dh + dfac[:, None] * h[None, :]
        if swap_masses and abs(emm) % 2 == 1:
            hp = -hp
            dhp = -dhp
        out[(ell, emm)] = hp
        dout[(ell, emm)] = dhp

        if add_negative_m and emm > 0:
            hn = ((-1) ** ell) * fac * np.conj(h)
            dhn = ((-1) ** ell) * (fac * np.conj(dh) + dfac[:, None] * np.conj(h)[None, :])
            if swap_masses and emm % 2 == 1:
                hn = -hn
                dhn = -dhn
            out[(ell, -emm)] = hn
            dout[(ell, -emm)] = dhn

    return t_phys, dt_phys, out, dout


def polarizations_tangent(modes, dmodes, inclination, phi_ref):
    """Construct h+, hx at fixed inclination and reference phase.

    Production convention:
      ylm = SpinWeightedSphericalHarmonic(iota, pi/2-phi_ref, -2,l,m)
      hpc = sum ylm*h_lm; hplus=Re(hpc); hcross=-Im(hpc).

    Inclination and phi_ref are deliberately treated as fixed extrinsics.
    """
    import lal

    keys = list(modes)
    if not keys:
        raise ValueError("no modes")
    first = np.asarray(modes[keys[0]])
    n = len(first)
    first_d = np.asarray(dmodes[keys[0]])
    if first_d.ndim != 2 or first_d.shape[1] != n:
        raise ValueError("dmodes must be (p,n)")
    npar = first_d.shape[0]
    hpc = np.zeros(n, dtype=complex)
    dhpc = np.zeros((npar, n), dtype=complex)
    for ell, emm in keys:
        h = np.asarray(modes[(ell, emm)], dtype=complex)
        dh = np.asarray(dmodes[(ell, emm)], dtype=complex)
        if h.shape != (n,) or dh.shape != (npar, n):
            raise ValueError(f"inconsistent shape for {(ell, emm)}")
        ylm = lal.SpinWeightedSphericalHarmonic(
            float(inclination), np.pi / 2 - float(phi_ref), -2, int(ell), int(emm)
        )
        hpc += ylm * h
        dhpc += ylm * dh
    hp = hpc.real.copy()
    hc = -hpc.imag.copy()
    dhp = dhpc.real.copy()
    dhc = -dhpc.imag.copy()
    return hp, hc, dhp, dhc


def right_align_fixed_length(h, dh, length):
    """Right-align one real series on a fixed zero-padded array.

    This mirrors the useful local convention for CBC waveforms: preserve the
    late merger/ringdown end while padding/truncating the early inspiral.  The
    integer branch (pad versus crop) is held fixed locally.
    """
    h = np.asarray(h, dtype=float)
    dh = np.asarray(dh, dtype=float)
    if h.ndim != 1 or dh.ndim != 2 or dh.shape[1] != len(h):
        raise ValueError("expected h(n), dh(p,n)")
    N = int(length)
    if N <= 0:
        raise ValueError("length must be positive")
    p = dh.shape[0]
    if len(h) == N:
        return h.copy(), dh.copy(), "same"
    if len(h) < N:
        out = np.zeros(N, dtype=float)
        dout = np.zeros((p, N), dtype=float)
        out[N-len(h):] = h
        dout[:, N-len(h):] = dh
        return out, dout, "pad"
    return h[-N:].copy(), dh[:, -N:].copy(), "crop"


def resample_pycbc_tangent(h, dh, delta_t_in, delta_t_out, *, epoch=0.0):
    """Apply PyCBC's resampling operator to a real signal and all tangents.

    For fixed input/output sample rates resampling is a linear operation, so
    the exact tangent is the same resampling applied to each tangent series.
    """
    from pycbc.types import TimeSeries

    h = np.asarray(h, dtype=float)
    dh = np.asarray(dh, dtype=float)
    if h.ndim != 1 or dh.ndim != 2 or dh.shape[1] != len(h):
        raise ValueError("expected h(n), dh(p,n)")
    if delta_t_in <= 0 or delta_t_out <= 0:
        raise ValueError("positive sample spacing required")
    hp = TimeSeries(h, delta_t=float(delta_t_in), epoch=float(epoch)).resample(float(delta_t_out))
    rows = []
    for row in dh:
        rr = TimeSeries(row, delta_t=float(delta_t_in), epoch=float(epoch)).resample(float(delta_t_out))
        rows.append(np.asarray(rr))
    n = min([len(hp), *[len(x) for x in rows]])
    return np.asarray(hp)[:n].copy(), np.asarray(rows)[:, :n].copy(), float(hp.delta_t)


def fixed_window_tangent(h, dh, window):
    """Multiply by a parameter-independent window."""
    h = np.asarray(h, dtype=float)
    dh = np.asarray(dh, dtype=float)
    w = np.asarray(window, dtype=float)
    if w.shape != h.shape or dh.shape[1] != len(h):
        raise ValueError("window/array shape mismatch")
    return h * w, dh * w[None, :]


def rfft_tangent(h, dh, delta_t, *, nfft=None):
    """One-sided Fourier transform and tangent on a fixed physical grid."""
    h = np.asarray(h, dtype=float)
    dh = np.asarray(dh, dtype=float)
    if h.ndim != 1 or dh.ndim != 2 or dh.shape[1] != len(h):
        raise ValueError("expected h(n), dh(p,n)")
    if nfft is None:
        nfft = len(h)
    nfft = int(nfft)
    if nfft < len(h):
        raise ValueError("nfft must be >= signal length")
    H = np.fft.rfft(h, n=nfft) * float(delta_t)
    dH = np.fft.rfft(dh, n=nfft, axis=1) * float(delta_t)
    df = 1.0 / (nfft * float(delta_t))
    return H, dH, df


def pycbc_frequencyseries_tangent(h, dh, delta_t, *, delta_f=None, epoch=0.0):
    """Use PyCBC's TimeSeries->FrequencySeries path for primal and tangents.

    This is useful when the final metric should follow PyCBC's padding and FFT
    conventions exactly.  With a fixed grid the map is linear, therefore the
    derivative is obtained by applying the identical transform to each row.
    """
    from pycbc.types import TimeSeries

    h = np.asarray(h, dtype=float)
    dh = np.asarray(dh, dtype=float)
    ts = TimeSeries(h, delta_t=float(delta_t), epoch=float(epoch))
    fs = ts.to_frequencyseries(delta_f=delta_f) if delta_f is not None else ts.to_frequencyseries()
    dfs = []
    for row in dh:
        rr = TimeSeries(row, delta_t=float(delta_t), epoch=float(epoch))
        dfs.append(rr.to_frequencyseries(delta_f=fs.delta_f))
    return fs, dfs


def detector_strain_tangent(hp, hc, dhp, dhc, fplus=1.0, fcross=0.0):
    """Linear fixed-antenna detector projection."""
    hp = np.asarray(hp, float); hc = np.asarray(hc, float)
    dhp = np.asarray(dhp, float); dhc = np.asarray(dhc, float)
    return fplus * hp + fcross * hc, fplus * dhp + fcross * dhc


__all__ = [
    "PINNED_VERSION", "PINNED_COMMIT", "Stage10Error", "Stage10Diagnostics",
    "production_ehm_time_shift", "shift_time_origin_tangent", "physicalize_modes_tangent", "polarizations_tangent", "right_align_fixed_length",
    "resample_pycbc_tangent", "fixed_window_tangent", "rfft_tangent",
    "pycbc_frequencyseries_tangent", "detector_strain_tangent",
]
