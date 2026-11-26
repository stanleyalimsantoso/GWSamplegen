"""The current GenerateWaveform conditioning=1, resize and LAL FFT tangent.

The start taper selects integer extrema, then multiplies by a fixed window.
We differentiate that selected branch and verify its primal against LAL on
every call. Source: LALSimInspiralWaveformTaper.c (LALSimulation 5.2.1).
https://lscsoft.docs.ligo.org/lalsuite/dev/lalsimulation/_l_a_l_sim_inspiral_waveform_taper_8c_source.html
"""
import math

import lal
import lalsimulation
import numpy as np

from .adaptive_tangent import NonsmoothBranchError
from .waveform_fd_tangent import right_align_fixed_length


def start_taper(h, dh):
    """Return the actual LAL-tapered primal and its fixed-extrema tangent."""
    if lalsimulation.__version__ != "5.2.1":
        raise RuntimeError("Conditioning sensitivities require LALSimulation 5.2.1")
    h, dh = np.asarray(h), np.asarray(dh)
    nonzero = np.flatnonzero(h)
    if not len(nonzero):
        raise ValueError("Cannot taper an empty waveform")
    start, end = int(nonzero[0]), int(nonzero[-1])
    if np.any(dh[:, :start] != 0) or np.any(dh[:, end + 1:] != 0):
        raise NonsmoothBranchError("Taper support changes at a zero-valued boundary sample")
    window = np.ones(len(h))
    extrema = []
    if end - start > 1:
        middle = (start + end) // 2
        index = start + 1
        width = 0
        while len(extrema) < 2 and index != middle:
            left, center, right = abs(h[index - 1]), abs(h[index]), abs(h[index + 1])
            if center >= left and center >= right:
                if center == right or center == left:
                    raise NonsmoothBranchError("LAL start taper has a tied extremum")
                if index - start > 19:
                    extrema.append(index)
                width = index - start
            index += 1
        if len(extrema) < 2:
            width = middle - start
        window[start] = 0
        for index in range(start + 1, start + width - 1):
            offset = index - start
            exponent = (width - 1) / offset + (width - 1) / (offset - (width - 1))
            window[index] = 1 / (math.exp(exponent) + 1) if exponent < 709 else 0
    primal = lal.CreateREAL8Vector(len(h))
    primal.data[:] = h
    lalsimulation.SimInspiralREAL8WaveTaper(primal, 1)
    expected = h * window
    scale = max(float(np.max(abs(h))), np.finfo(float).tiny)
    if np.max(abs(primal.data - expected)) > 5e-15 * scale:
        raise RuntimeError("LAL start-taper primal differs from the differentiated formula")
    return np.asarray(primal.data).copy(), dh * window, dict(start=start, end=end, extrema=extrema, window_end=start + width if end - start > 1 else start)


def conditioned_frequency_tangents(h, dh, delta_t, delta_f, epoch=0.0):
    """Right-align onto 1/delta_f seconds, then transform h and all dh rows.

    delta_t and delta_f are fixed physical quantities. LAL TimeFreqFFT uses
    the stored samples and carries the epoch as metadata, without rephasing.
    """
    h, dh, taper_info = start_taper(h, dh)
    length = int(1 / (delta_f * delta_t))
    h, dh, resize = right_align_fixed_length(h, dh, length)
    plan = lal.CreateForwardREAL8FFTPlan(length, 0)
    data = []
    for row in [h, *dh]:
        series = lal.CreateREAL8TimeSeries("strain", lal.LIGOTimeGPS(epoch), 0., delta_t, lal.DimensionlessUnit, length)
        series.data.data[:] = row
        spectrum = lal.CreateCOMPLEX16FrequencySeries("strain", series.epoch, 0., delta_f, lal.DimensionlessUnit, length // 2 + 1)
        lal.REAL8TimeFreqFFT(spectrum, series, plan)
        data.append(np.asarray(spectrum.data.data).copy())
    if not np.isfinite(data).all():
        raise ValueError("Conditioned Fourier waveform or sensitivities are nonfinite")
    return data[0], np.asarray(data[1:]), dict(taper=taper_info, resize=resize, fft_length=length, delta_t=delta_t, delta_f=delta_f, lal=lal.__version__, lalsimulation=lalsimulation.__version__)
