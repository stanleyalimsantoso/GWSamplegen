#Five-coordinate eccentric metrics and their template-bank caches.
#Coordinates are (ln M, ln q, spin1z, spin2z, eccentricity) with q >= 1.
#Mismatch is delta.T @ g @ delta, including the factor of 1/2.
import json

import h5py
import numpy as np

PARAMETERS = ("ln_M", "ln_q", "spin1z", "spin2z", "eccentricity")
CACHE_GROUP = "gwsamplegen_metrics"


def metric_coordinates(parameters):
    #physical points (..., 5) to metric coordinates, masses in Msun.
    #each spin stays with its mass; mass cuts belong to the caller.
    points = np.asarray(parameters, dtype=float)
    mass1, mass2, spin1, spin2, eccentricity = np.moveaxis(points, -1, 0)
    swap = mass2 > mass1
    return np.stack([
        np.log(mass1 + mass2),
        np.abs(np.log(mass1 / mass2)),
        np.where(swap, spin2, spin1),
        np.where(swap, spin1, spin2),
        eccentricity,
    ], axis=-1)


def bank_coordinates(templates):
    #bank rows are Mc, m1, m2, s1z, s2z, f_lower, e; row order is kept
    templates = np.asarray(templates, dtype=float)
    return metric_coordinates(templates[:, [1, 2, 3, 4, 6]])


def coordinates_match(stored, templates):
    #np.log differs by a few ULP between Turin and Milan nodes, so allow roundoff
    stored = np.asarray(stored, dtype=float)
    computed = bank_coordinates(templates)
    return stored.shape == computed.shape and np.allclose(stored, computed, rtol=1e-12, atol=1e-12)


def get_point_distance(bank_coords, point, metric):
    #template-centred quadratic mismatch, roundoff clipped at zero
    delta = np.asarray(bank_coords, dtype=float) - metric_coordinates(point)
    distances = np.einsum("...i,...ij,...j->...", delta, np.asarray(metric, dtype=float), delta)
    return np.maximum(distances, 0)


def metric_from_tangents(h, dh, psd, delta_f, f_lower=20.0, f_upper=1024.0):
    #h and its five tangents dh start at 0 Hz; bins in [f_lower, f_upper) are used.
    #the PSD is fixed; amplitude, phase and time are projected out.
    h = np.asarray(h, dtype=complex)
    dh = np.asarray(dh, dtype=complex)
    noise = np.asarray(psd, dtype=float)
    low = int(np.ceil(f_lower / delta_f))
    high = int(np.ceil(f_upper / delta_f))
    h, dh, noise = h[low:high], dh[:, low:high], noise[low:high]

    weight = np.sqrt(4 * delta_f / noise)
    norm = np.linalg.norm(h * weight)
    waveform = h * weight / norm
    derivatives = dh * weight / norm
    derivatives -= np.real(derivatives @ waveform.conj())[:, None] * waveform

    frequencies = np.arange(low, high) * delta_f
    mean = np.sum(np.abs(waveform)**2 * frequencies)
    spread = np.sqrt(np.sum(np.abs(waveform)**2 * (frequencies - mean)**2))
    nuisance = [1j * waveform]
    if spread > 1e-12 * max(float(frequencies[-1]), 1.0):
        nuisance.append(-1j * (frequencies - mean) * waveform / spread)

    #work in a real inner-product space, then remove phase and time by SVD
    nuisance = np.asarray(nuisance)
    nuisance = np.concatenate([nuisance.real, nuisance.imag], axis=1)
    derivatives = np.concatenate([derivatives.real, derivatives.imag], axis=1)
    _, values, basis = np.linalg.svd(nuisance, full_matrices=False)
    rank = int(np.sum(values > 1e-12 * values[0]))
    basis = basis[:rank]
    derivatives -= (derivatives @ basis.T) @ basis
    return 0.5 * derivatives @ derivatives.T


def build_metric(point, psd, delta_f, f_lower=20.0, f_upper=1024.0, f_final=2048.0,
                 rtol=1e-11, atol=1e-13, source_root=None, analysis_lower=None):
    #solve forward sensitivities once, project, and validate the matrix
    from ._metric.forward_sensitivity import frequency_domain_tangents

    point = np.asarray(point, dtype=float)
    theta = metric_coordinates(point)
    lower = f_lower if analysis_lower is None else analysis_lower
    h, dh, _ = frequency_domain_tangents(
        theta, source_root=source_root,
        physical_masses=tuple(sorted(point[:2], reverse=True)),
        delta_f=delta_f, f_lower=f_lower, f_upper=f_upper, f_final=f_final,
        rtol=rtol, atol=atol, rel_anomaly=0.0, conditioning=1,
        inclination=0.0, phi_ref=0.0, distance=100.0, f_ref=f_lower,
    )
    matrix = metric_from_tangents(h, dh, psd, delta_f, lower, f_upper)
    validate_matrix(matrix)
    return matrix


def validate_matrix(matrix):
    #reject nonfinite, nonsymmetric or indefinite metrics
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (5, 5) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite metric (5, 5)')
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError('Metric is not symmetric')
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] < -1e-10 * max(1., float(np.max(abs(eigenvalues)))):
        raise ValueError('Metric is not positive semidefinite')


def waveform_settings_match(recorded, active):
    #compare the fixed conventions and analysis band. Frequency grid and sample rate
    #may differ: the metric only ranks candidates, matches use the runtime settings and PSD.
    fixed = dict(
        approximant="SEOBNRv5EHM", f_lower=20.0, f_ref=20.0,
        eccentricity_ref=20.0, spin1x=0.0, spin1y=0.0, spin2x=0.0,
        spin2y=0.0, rel_anomaly=0.0, inclination=0.0, coa_phase=0.0,
        polarization="plus", mode_selection="default", conditioning=1, distance=100.0,
    )
    for name, value in fixed.items():
        if recorded.get(name, value) != value or active.get(name, value) != value:
            return False
    for name in ("f_upper", "rtol", "atol"):
        if recorded[name] != active[name]:
            return False
    return recorded.get("analysis_lower", recorded["f_lower"]) == active.get("analysis_lower", active["f_lower"])


def create_metric_group(handle, templates, template_ids, waveform=None, psd=None):
    #aligned metric rows; matrices not yet computed stay NaN
    group = handle.create_group(CACHE_GROUP)
    count = len(templates)
    group.attrs.update(
        schema_version=2, mismatch_convention="delta.T @ g(template) @ delta; factor 1/2 included",
        physical_mass_units="Msun", mass_frame="detector", projection="amplitude, global phase, time",
        parameters=json.dumps(PARAMETERS),
    )
    if waveform is not None:
        group.attrs["waveform"] = json.dumps(waveform)
    group.create_dataset("coordinates", data=bank_coordinates(templates))
    group.create_dataset("template_ids", data=np.asarray(template_ids, dtype=np.int64))
    group.create_dataset("matrices", shape=(count, 5, 5), dtype="f8", fillvalue=np.nan)
    group.create_dataset("valid", data=np.zeros(count, bool))
    group.create_dataset("completed", data=np.zeros(count, bool))
    text = h5py.string_dtype("utf-8")
    group.create_dataset("status", data=["pending"] * count, dtype=text)
    group.create_dataset("errors", data=[""] * count, dtype=text)
    group.create_dataset("seconds", data=np.zeros(count))
    if psd is not None:
        group.create_dataset("psd", data=np.asarray(psd, float))
        group.attrs["delta_f"] = waveform["delta_f"]
    return group


def load_metric_cache(handle, templates, indices=None):
    #metric arrays in the bank sort order (indices); runtime settings are checked by activate_metric_cache
    if CACHE_GROUP not in handle:
        return None, "bank has no cached metrics"
    group = handle[CACHE_GROUP]
    rows = slice(None) if indices is None else indices
    cache = dict(
        matrices=group["matrices"][:][rows],
        coordinates=group["coordinates"][:][rows],
        valid=(group["valid"][:] & group["completed"][:])[rows],
        waveform=json.loads(group.attrs["waveform"]),
    )
    if not np.all(templates[:, 5] == cache["waveform"]["f_lower"]):
        return None, "template waveform start frequencies differ"
    return cache, f"{np.count_nonzero(cache['valid'])}/{len(cache['valid'])} template metrics valid"


def activate_metric_cache(cache, templates, settings, td_approximant, fd_approximant):
    #check the runtime settings once after PSD loading; None means legacy selection
    td_names = set(td_approximant.values()) if isinstance(td_approximant, dict) else {td_approximant}
    fd_names = set(fd_approximant.values()) if isinstance(fd_approximant, dict) else {fd_approximant}
    if cache is None:
        reason = "no compatible stored metrics"
    elif td_names != {"SEOBNRv5EHM"} or fd_names != {"SEOBNRv5EHM"}:
        reason = "mixed or unsupported approximants"
    elif not waveform_settings_match(cache["waveform"], settings):
        reason = "unsupported or different waveform/analysis settings"
    elif not coordinates_match(cache["coordinates"], templates):
        reason = "metric coordinates do not match template row order"
    elif not cache["valid"].all():
        reason = f"partially valid cache ({np.count_nonzero(cache['valid'])}/{len(cache['valid'])})"
    else:
        print(f"Cached metric selection: {len(cache['valid'])} template metrics loaded")
        return cache
    print(f"Cached metric selection: legacy fallback: {reason}")
    return None
